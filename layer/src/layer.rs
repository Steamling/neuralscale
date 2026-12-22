//! The functions the layer puts itself in front of. Most pass a call on and take a note of it;
//! the one that does the work is `cmd_update_buffer`, where the bridge DLLs ring the doorbell.

use crate::features::Support;
use crate::gpu::{Commands, Gpu, Timer};
use crate::inputs::{Job, Picture};
use crate::loader;
use crate::proto::{self, Answer, Frame, ImageRef, Mailbox, Ring};
use crate::settings::{self, Backend, Control};
use crate::status::Status;
use crate::upscaler::{Outcome, Upscaler};
use crate::{rdr2, say, spoof};
use ash::vk::{self, Handle};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

struct Instance {
    raw: ash::Instance,
    next: vk::PFN_vkGetInstanceProcAddr,
}

/// What a game said about an image when it made it.
#[derive(Clone, Copy)]
struct Made {
    format: vk::Format,
    w: u32,
    h: u32,
    usage: vk::ImageUsageFlags,
}

#[derive(Default)]
struct Images {
    made: HashMap<vk::Image, Made>,
    /// Destroyed since the last frame.
    gone: Vec<vk::Image>,
}

/// A buffer that has the size of a mailbox.
struct Candidate {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: u64,
    /// Where the CPU sees it.
    at: usize,
}

/// The buffers that could be a bridge DLL's.
#[derive(Default)]
struct Seam {
    mailboxes: Vec<Candidate>,
    markers: Vec<vk::Buffer>,
}

impl Seam {
    /// The mailbox in use, which has its magic number filled in.
    fn mailbox(&self) -> Option<&Mailbox> {
        // They stay mapped until `unmap_memory` or `destroy_buffer` takes them off the list.
        self.mailboxes.iter().rev().filter(|b| b.at != 0).map(|b| unsafe { &*(b.at as *const Mailbox) }).find(|m| m.is_one())
    }
}

/// Everything that's needed to upscale. One command buffer at a time gets it.
struct Work {
    upscaler: Upscaler,
    control: Control,
    status: Status,
    /// Times Intel's own XeSS.
    xess: Timer,
    xess_slot: usize,
    xess_frames: u64,
}

struct Device {
    raw: ash::Device,
    next: vk::PFN_vkGetDeviceProcAddr,
    images: Mutex<Images>,
    seam: Mutex<Seam>,
    work: Mutex<Option<Work>>,
    gpu: Arc<Gpu>,
}

/// By `loader::owner`. There are never more than a few.
type Table<T> = RwLock<Vec<(usize, Arc<T>)>>;
static INSTANCES: Table<Instance> = RwLock::new(Vec::new());
static DEVICES: Table<Device> = RwLock::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> { m.lock().unwrap_or_else(|e| e.into_inner()) }

fn get<T>(table: &Table<T>, owner: usize) -> Option<Arc<T>> { table.read().ok()?.iter().find(|(o, _)| *o == owner).map(|(_, t)| t.clone()) }

fn put<T>(table: &Table<T>, owner: usize, value: T) {
    if let Ok(mut t) = table.write() {
        t.retain(|(o, _)| *o != owner);
        t.push((owner, Arc::new(value)));
    }
}

fn take<T>(table: &Table<T>, owner: usize) -> Option<Arc<T>> {
    let mut t = table.write().ok()?;
    let at = t.iter().position(|(o, _)| *o == owner)?;
    Some(t.swap_remove(at).1)
}

unsafe fn instance_of<T: Handle>(object: T) -> Option<Arc<Instance>> { get(&INSTANCES, loader::owner(object)) }
unsafe fn device_of<T: Handle>(object: T) -> Option<Arc<Device>> { get(&DEVICES, loader::owner(object)) }

const FAILED: vk::Result = vk::Result::ERROR_INITIALIZATION_FAILED;

fn pointer(f: vk::PFN_vkVoidFunction) -> *const c_void { f.map_or(std::ptr::null(), |f| f as *const c_void) }

// ---- instances

unsafe extern "system" fn create_instance(info: *const vk::InstanceCreateInfo, allocator: *const vk::AllocationCallbacks, made: *mut vk::Instance) -> vk::Result {
    let Some(next) = loader::for_instance(&*info) else { return FAILED };
    let Some(create) = next(vk::Instance::null(), c"vkCreateInstance".as_ptr()) else { return FAILED };
    let result = std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateInstance>(create)(info, allocator, made);
    if result != vk::Result::SUCCESS {
        return result;
    }
    let instance = *made;
    let raw = ash::Instance::load_with(|name| pointer(loader::find(name, |n| next(instance, n.as_ptr()))), instance);
    put(&INSTANCES, loader::owner(instance), Instance { raw, next });
    rdr2::unlock();
    result
}

unsafe extern "system" fn destroy_instance(instance: vk::Instance, allocator: *const vk::AllocationCallbacks) {
    if instance == vk::Instance::null() {
        return;
    }
    if let Some(i) = take(&INSTANCES, loader::owner(instance)) {
        (i.raw.fp_v1_0().destroy_instance)(instance, allocator);
    }
}

unsafe extern "system" fn get_physical_device_properties(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_0().get_physical_device_properties)(physical, out);
        spoof::properties(&mut *out);
    }
}

unsafe extern "system" fn get_physical_device_properties2(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_1().get_physical_device_properties2)(physical, out);
        spoof::properties2(&mut *out);
    }
}

unsafe extern "system" fn get_physical_device_memory_properties(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_0().get_physical_device_memory_properties)(physical, out);
        spoof::memory(&mut *out, None);
    }
}

unsafe extern "system" fn get_physical_device_memory_properties2(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties2) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_1().get_physical_device_memory_properties2)(physical, out);
        spoof::memory2(&mut *out);
    }
}

unsafe extern "system" fn enumerate_device_extensions(physical: vk::PhysicalDevice, layer: *const c_char, count: *mut u32, out: *mut vk::ExtensionProperties) -> vk::Result {
    let Some(i) = instance_of(physical) else { return FAILED };
    if !layer.is_null() {
        if CStr::from_ptr(layer) == NAME {
            *count = 0;
            return vk::Result::SUCCESS;
        }
        return (i.raw.fp_v1_0().enumerate_device_extension_properties)(physical, layer, count, out);
    }
    let mut all = match i.raw.enumerate_device_extension_properties(physical) {
        Ok(all) => all,
        Err(e) => return e,
    };
    for name in spoof::EXTENSIONS {
        if !all.iter().any(|e| e.extension_name_as_c_str() == Ok(name)) {
            let mut e = vk::ExtensionProperties { spec_version: 2, ..Default::default() };
            for (to, from) in e.extension_name.iter_mut().zip(name.to_bytes()) {
                *to = *from as c_char;
            }
            all.push(e);
        }
    }
    if out.is_null() {
        *count = all.len() as u32;
        return vk::Result::SUCCESS;
    }
    let fits = all.len().min(*count as usize);
    std::ptr::copy_nonoverlapping(all.as_ptr(), out, fits);
    *count = fits as u32;
    if fits < all.len() { vk::Result::INCOMPLETE } else { vk::Result::SUCCESS }
}

// ---- devices

unsafe extern "system" fn create_device(physical: vk::PhysicalDevice, info: *const vk::DeviceCreateInfo, allocator: *const vk::AllocationCallbacks, made: *mut vk::Device) -> vk::Result {
    let info = &*info;
    let Some((next_instance, next)) = loader::for_device(info) else { return FAILED };
    let Some(instance) = instance_of(physical) else { return FAILED };
    let Some(create) = next_instance(instance.raw.handle(), c"vkCreateDevice".as_ptr()) else { return FAILED };
    let create = std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateDevice>(create);

    let offered = instance.raw.enumerate_device_extension_properties(physical).unwrap_or_default();
    // the driver doesn't know the made-up extensions
    let asked: &[*const c_char] = if info.enabled_extension_count == 0 { &[] } else { std::slice::from_raw_parts(info.pp_enabled_extension_names, info.enabled_extension_count as usize) };
    let made_up = |name: &CStr| spoof::EXTENSIONS.contains(&name) && !offered.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
    let names: Vec<_> = asked.iter().copied().filter(|n| !made_up(CStr::from_ptr(*n))).collect();

    let support = Support::ask(&instance.raw, physical, &offered);
    let (mut result, mut has) = support.create(info, &names, |with| create(physical, with, allocator, made));
    if result != vk::Result::SUCCESS {
        // Better a game without FSR 4 than no game.
        say!(WARN, "the driver won't turn on what FSR 4 needs ({result:?})");
        let plain = vk::DeviceCreateInfo { enabled_extension_count: names.len() as u32, pp_enabled_extension_names: names.as_ptr(), ..*info };
        result = create(physical, &plain, allocator, made);
        has = Default::default();
    }
    if result != vk::Result::SUCCESS {
        return result;
    }

    let device = *made;
    let raw = ash::Device::load_with(|name| pointer(loader::find(name, |n| next(device, n.as_ptr()))), device);
    let properties = instance.raw.get_physical_device_properties(physical);
    let family = if info.queue_create_info_count > 0 { (*info.p_queue_create_infos).queue_family_index as usize } else { 0 };
    let timed = instance.raw.get_physical_device_queue_family_properties(physical).get(family).is_some_and(|q| q.timestamp_valid_bits != 0);
    let gpu = Gpu::new(raw.clone(), has, instance.raw.get_physical_device_memory_properties(physical), timed.then_some(properties.limits.timestamp_period));
    let driver = properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
    say!(INFO, "on {driver}: {has:?}");

    let mut control = Control::new();
    let mut status = Status::new(driver);
    let live = control.now();
    status.write(&live, &Frame::default(), &Outcome { tag: live.backend.tag(), npu_state: "standby", reason: "standby".into(), ..Default::default() });
    let work = Work { upscaler: Upscaler::new(gpu.clone(), settings::fixed().assets.clone()), control, status, xess: Timer::new(&gpu), xess_slot: 0, xess_frames: 0 };
    put(&DEVICES, loader::owner(device), Device { raw, next, images: Default::default(), seam: Default::default(), work: Mutex::new(Some(work)), gpu });
    result
}

unsafe extern "system" fn destroy_device(device: vk::Device, allocator: *const vk::AllocationCallbacks) {
    if device == vk::Device::null() {
        return;
    }
    if let Some(d) = take(&DEVICES, loader::owner(device)) {
        let _ = d.raw.device_wait_idle();
        // everything of ours goes before the device does
        drop(lock(&d.work).take());
        (d.raw.fp_v1_0().destroy_device)(device, allocator);
    }
}

unsafe extern "system" fn create_buffer(device: vk::Device, info: *const vk::BufferCreateInfo, allocator: *const vk::AllocationCallbacks, made: *mut vk::Buffer) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().create_buffer)(device, info, allocator, made);
    if result == vk::Result::SUCCESS {
        let vk::BufferCreateInfo { size, usage, .. } = *info;
        if size == proto::MAILBOX_BYTES && usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
            lock(&d.seam).mailboxes.push(Candidate { buffer: *made, memory: vk::DeviceMemory::null(), offset: 0, at: 0 });
        } else if size == proto::MARKER_BYTES && usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
            lock(&d.seam).markers.push(*made);
        }
    }
    result
}

unsafe extern "system" fn destroy_buffer(device: vk::Device, buffer: vk::Buffer, allocator: *const vk::AllocationCallbacks) {
    let Some(d) = device_of(device) else { return };
    {
        let mut seam = lock(&d.seam);
        seam.mailboxes.retain(|b| b.buffer != buffer);
        seam.markers.retain(|b| *b != buffer);
    }
    (d.raw.fp_v1_0().destroy_buffer)(device, buffer, allocator);
}

unsafe extern "system" fn bind_buffer_memory(device: vk::Device, buffer: vk::Buffer, memory: vk::DeviceMemory, offset: u64) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().bind_buffer_memory)(device, buffer, memory, offset);
    if result == vk::Result::SUCCESS {
        if let Some(b) = lock(&d.seam).mailboxes.iter_mut().find(|b| b.buffer == buffer) {
            (b.memory, b.offset) = (memory, offset);
        }
    }
    result
}

unsafe extern "system" fn map_memory(device: vk::Device, memory: vk::DeviceMemory, offset: u64, size: u64, flags: vk::MemoryMapFlags, at: *mut *mut c_void) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().map_memory)(device, memory, offset, size, flags, at);
    if result == vk::Result::SUCCESS {
        for b in lock(&d.seam).mailboxes.iter_mut().filter(|b| b.memory == memory && b.offset >= offset) {
            let inside = b.offset - offset;
            if size == vk::WHOLE_SIZE || inside + proto::MAILBOX_BYTES <= size {
                b.at = *at as usize + inside as usize;
            }
        }
    }
    result
}

unsafe extern "system" fn unmap_memory(device: vk::Device, memory: vk::DeviceMemory) {
    let Some(d) = device_of(device) else { return };
    for b in lock(&d.seam).mailboxes.iter_mut().filter(|b| b.memory == memory) {
        b.at = 0;
    }
    (d.raw.fp_v1_0().unmap_memory)(device, memory);
}

unsafe extern "system" fn create_image(device: vk::Device, info: *const vk::ImageCreateInfo, allocator: *const vk::AllocationCallbacks, made: *mut vk::Image) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().create_image)(device, info, allocator, made);
    if result == vk::Result::SUCCESS {
        let vk::ImageCreateInfo { format, extent, usage, .. } = *info;
        lock(&d.images).made.insert(*made, Made { format, w: extent.width, h: extent.height, usage });
    }
    result
}

unsafe extern "system" fn destroy_image(device: vk::Device, image: vk::Image, allocator: *const vk::AllocationCallbacks) {
    let Some(d) = device_of(device) else { return };
    {
        let mut images = lock(&d.images);
        if images.made.remove(&image).is_some() {
            images.gone.push(image);
        }
    }
    (d.raw.fp_v1_0().destroy_image)(device, image, allocator);
}

// ---- the doorbell

unsafe extern "system" fn cmd_update_buffer(commands: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, data: *const c_void) {
    let Some(d) = device_of(commands) else { return };
    if offset == 0 && size == 16 && !data.is_null() {
        let ring = Ring::parse(std::slice::from_raw_parts(data.cast(), 16));
        if ring.is_some_and(|(ring, seq)| d.answer(commands, buffer, ring, seq)) {
            // it was only ever meant for us
            return;
        }
    }
    (d.raw.fp_v1_0().cmd_update_buffer)(commands, buffer, offset, size, data);
}

impl Device {
    /// False if it isn't a bridge DLL ringing after all.
    fn answer(&self, commands: vk::CommandBuffer, marker: vk::Buffer, ring: Ring, seq: u64) -> bool {
        let seam = lock(&self.seam);
        let Some(mailbox) = seam.mailbox().filter(|_| seam.markers.contains(&marker)) else { return false };
        let mut work = lock(&self.work);
        let Some(work) = work.as_mut() else { return false };
        let live = work.control.now();
        mailbox.set_live(live.packed());
        let cmd = Commands { gpu: &self.gpu, raw: commands };
        match ring {
            Ring::Hello => {
                say!(INFO, "a bridge DLL is here, and gets {}", live.backend.name());
                mailbox.answer(seq, work.upscaler.ready(), &Answer { drawn: true, upscaled: true, ..Default::default() });
            }
            Ring::XessBegins => work.xess_slot = work.xess.begin(&cmd),
            Ring::XessRan => {
                work.xess.end(&cmd, work.xess_slot);
                work.xess_frames += 1;
                let gpu_us = if work.xess.last_us != 0 { work.xess.last_us } else { mailbox.xess_us() };
                mailbox.answer(seq, work.upscaler.ready(), &Answer { drawn: true, upscaled: true, frames: work.xess_frames, gpu_us, ..Default::default() });
                let done = Outcome { active: true, upscaled: true, tag: "XeSS3-DP4a", reason: "ok_xess3_dp4a".into(), gpu_us, frames: work.xess_frames, ..Default::default() };
                work.status.write(&live, &mailbox.frame(seq), &done);
            }
            Ring::Frame => {
                let mut frame = mailbox.frame(seq);
                let mut with = live;
                let failed = frame.flags & proto::FLAG_XESS_FAILED != 0;
                if failed {
                    with.backend = Backend::Fsr3;
                }
                let mut done = self.upscale(work, commands, &mut frame, &with);
                if failed {
                    done.tag = "FSR3.1-GPU (XeSS fallback)";
                    done.reason = xess_reason(&frame).into();
                }
                let Outcome { active: drawn, upscaled, npu, frames, gpu_us, npu_us, .. } = done;
                mailbox.answer(seq, work.upscaler.ready(), &Answer { drawn, upscaled, npu, frames, gpu_us, npu_us });
                work.status.write(&live, &frame, &done);
            }
        }
        true
    }

    fn upscale(&self, work: &mut Work, commands: vk::CommandBuffer, frame: &mut Frame, live: &settings::Live) -> Outcome {
        let fixed = settings::fixed();
        if fixed.not_hdr {
            frame.flags &= !proto::FLAG_HDR;
        }
        if fixed.auto_exposure {
            frame.flags |= proto::FLAG_AUTO_EXPOSURE;
        }
        if fixed.no_display_mv {
            frame.flags &= !proto::FLAG_DISPLAY_RES_MV;
        }

        let mut images = lock(&self.images);
        work.upscaler.views.forget(&std::mem::take(&mut images.gone));
        let made = |r: &ImageRef| images.made.get(&vk::Image::from_raw(r.image)).copied();
        let picture = |r: &ImageRef| {
            let format = vk::Format::from_raw(r.format);
            let known = || made(r).map_or(format, |m| m.format);
            Picture { image: vk::Image::from_raw(r.image), format: if format == vk::Format::UNDEFINED { known() } else { format } }
        };
        let or = |given: u32, otherwise: Option<u32>| if given != 0 { given } else { otherwise.unwrap_or(0) };
        let (color, output) = (made(&frame.color), made(&frame.output));
        frame.render_w = or(frame.render_w, color.map(|m| m.w));
        frame.render_h = or(frame.render_h, color.map(|m| m.h));
        frame.output_w = or(frame.output_w, output.map(|m| m.w));
        frame.output_h = or(frame.output_h, output.map(|m| m.h));
        // how big the image itself is, whatever the game said
        let whole = |said: u32, drawn: u32, real: Option<u32>| if or(said, Some(drawn)) >= drawn { or(said, Some(drawn)) } else { real.filter(|r| *r >= drawn).unwrap_or(said) };
        let job = Job {
            color: picture(&frame.color),
            color_w: whole(frame.color.width, frame.render_w, color.map(|m| m.w)),
            color_h: whole(frame.color.height, frame.render_h, color.map(|m| m.h)),
            depth: picture(&frame.depth),
            motion: picture(&frame.motion),
            reactive: picture(&frame.reactive),
            exposure: picture(&frame.exposure),
            output: picture(&frame.output),
            output_writable: output.is_some_and(|m| m.usage.contains(vk::ImageUsageFlags::STORAGE)),
            out_w: frame.output_w,
            out_h: frame.output_h,
            sharpness: live.sharpness,
            frame,
        };
        drop(images);
        if job.color.image == vk::Image::null() || job.output.image == vk::Image::null() || [frame.render_w, frame.render_h, frame.output_w, frame.output_h].contains(&0) {
            return Outcome { tag: live.backend.tag(), reason: "empty_frame".into(), ..Default::default() };
        }
        work.upscaler.run(commands, &job, live)
    }
}

/// What the DLL noted about why Intel's XeSS didn't run.
fn xess_reason(frame: &Frame) -> String {
    let code = frame.pad[1] as i32;
    match frame.pad[0] {
        1 => format!("xess3_load_err_{code}"),
        2 => format!("xess3_proc_missing_{code}"),
        3 => format!("xess3_ctx_rc_{code}"),
        4 => format!("xess3_init_rc_{code}"),
        5 => format!("xess3_exec_rc_{code}"),
        6 => format!("xess3_handles_{code}"),
        other => format!("xess3_fallback_{other}_{code}"),
    }
}

// ---- how the loader finds all this

pub const NAME: &CStr = c"VK_LAYER_STEAMLING_neuralscale";

macro_rules! ours {
    ($name:expr, $($vk:literal => $f:ident: $t:ident,)*) => {
        match $name {
            $($vk => Some(std::mem::transmute::<vk::$t, unsafe extern "system" fn()>($f)),)*
            _ => None,
        }
    };
}

unsafe fn device_function(name: &CStr) -> vk::PFN_vkVoidFunction {
    ours!(name.to_bytes(),
        b"vkGetDeviceProcAddr" => get_device_proc_addr: PFN_vkGetDeviceProcAddr,
        b"vkDestroyDevice" => destroy_device: PFN_vkDestroyDevice,
        b"vkCreateBuffer" => create_buffer: PFN_vkCreateBuffer,
        b"vkDestroyBuffer" => destroy_buffer: PFN_vkDestroyBuffer,
        b"vkBindBufferMemory" => bind_buffer_memory: PFN_vkBindBufferMemory,
        b"vkMapMemory" => map_memory: PFN_vkMapMemory,
        b"vkUnmapMemory" => unmap_memory: PFN_vkUnmapMemory,
        b"vkCreateImage" => create_image: PFN_vkCreateImage,
        b"vkDestroyImage" => destroy_image: PFN_vkDestroyImage,
        b"vkCmdUpdateBuffer" => cmd_update_buffer: PFN_vkCmdUpdateBuffer,
    )
    .or_else(|| spoof::function(name))
}

unsafe fn instance_function(name: &CStr) -> vk::PFN_vkVoidFunction {
    ours!(name.to_bytes(),
        b"vkGetInstanceProcAddr" => get_instance_proc_addr: PFN_vkGetInstanceProcAddr,
        b"vkCreateInstance" => create_instance: PFN_vkCreateInstance,
        b"vkDestroyInstance" => destroy_instance: PFN_vkDestroyInstance,
        b"vkCreateDevice" => create_device: PFN_vkCreateDevice,
        b"vkEnumerateDeviceExtensionProperties" => enumerate_device_extensions: PFN_vkEnumerateDeviceExtensionProperties,
        b"vkGetPhysicalDeviceProperties" => get_physical_device_properties: PFN_vkGetPhysicalDeviceProperties,
        b"vkGetPhysicalDeviceProperties2" => get_physical_device_properties2: PFN_vkGetPhysicalDeviceProperties2,
        b"vkGetPhysicalDeviceProperties2KHR" => get_physical_device_properties2: PFN_vkGetPhysicalDeviceProperties2,
        b"vkGetPhysicalDeviceMemoryProperties" => get_physical_device_memory_properties: PFN_vkGetPhysicalDeviceMemoryProperties,
        b"vkGetPhysicalDeviceMemoryProperties2" => get_physical_device_memory_properties2: PFN_vkGetPhysicalDeviceMemoryProperties2,
        b"vkGetPhysicalDeviceMemoryProperties2KHR" => get_physical_device_memory_properties2: PFN_vkGetPhysicalDeviceMemoryProperties2,
    )
}

pub unsafe extern "system" fn get_device_proc_addr(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    device_function(CStr::from_ptr(name)).or_else(|| (device_of(device)?.next)(device, name))
}

pub unsafe extern "system" fn get_instance_proc_addr(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let c = CStr::from_ptr(name);
    let ours = instance_function(c).or_else(|| device_function(c));
    if ours.is_some() || instance == vk::Instance::null() {
        return ours;
    }
    (instance_of(instance)?.next)(instance, name)
}
