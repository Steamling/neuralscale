//! The functions the layer puts itself in front of. Most pass a call on and take a note of it;
//! the one that does the work is `cmd_update_buffer`, where the bridge DLLs ring the doorbell.

use crate::features::Support;
use crate::governor::Governor;
use crate::gpu::Gpu;
use crate::inputs::{Job, Picture};
use crate::loader;
use crate::settings::{self, Textures};
use crate::status::Status;
use crate::upscaler::{Outcome, Upscaler};
use crate::{rdr2, say, spoof};
use ash::vk::{self, Handle};
use neuralscale_proto::{flag, Bell, Frame, ImageRef, Mailbox, Ring};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

struct Instance {
    raw: ash::Instance,
    next: vk::PFN_vkGetInstanceProcAddr,
    caller: spoof::Caller,
}

/// What a game said about an image when it made it.
#[derive(Clone, Copy)]
struct Made {
    format: vk::Format,
    w: u32,
    h: u32,
    usage: vk::ImageUsageFlags,
    /// It has been part of a frame, so there may be a view of it.
    used: bool,
}

/// No image is wider or higher, on any GPU this runs on.
const LARGEST: u32 = 16384;

/// The size of the picture in an image: what the game says, or else all of it, from where it starts.
/// Never more than there is, because the GPU would go on past the end.
fn size(said: [u32; 2], given: &ImageRef, made: Option<Made>) -> (u32, u32) {
    let side = |said: u32, all: u32, start: u16| {
        let most = if all == 0 { LARGEST } else { all }.saturating_sub(start.into());
        if said == 0 && all != 0 { most } else { said.min(most) }
    };
    let (w, h) = made.map_or((given.width, given.height), |m| (m.w, m.h));
    (side(said[0], w, given.x), side(said[1], h, given.y))
}

#[derive(Default)]
struct Images {
    made: HashMap<vk::Image, Made>,
    /// The used ones that were destroyed since the last frame.
    gone: Vec<vk::Image>,
}

impl Images {
    /// What's known about an image of a frame's.
    fn use_one(&mut self, given: &ImageRef) -> Option<Made> {
        let made = self.made.get_mut(&vk::Image::from_raw(given.image))?;
        made.used = true;
        Some(*made)
    }

    /// Games make and destroy images by the thousand, and few of them are ever part of a frame.
    fn destroyed(&mut self, image: vk::Image) {
        if self.made.remove(&image).is_some_and(|m| m.used) {
            self.gone.push(image);
        }
    }
}

/// A buffer that has the size of a mailbox, and may be a bridge DLL's.
struct Candidate {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    offset: u64,
    /// Where the CPU sees it.
    at: usize,
}

impl Candidate {
    /// The mailbox, if it is one: then its magic number is filled in.
    fn mailbox(&self) -> Option<&Mailbox> {
        // It stays mapped until `unmap_memory` or `destroy_buffer` takes it off the list.
        (self.at != 0).then(|| unsafe { &*(self.at as *const Mailbox) }).filter(|m| m.is_one())
    }
}

/// Everything that's needed to upscale. One command buffer at a time gets it.
struct Work {
    upscaler: Upscaler,
    governor: Governor,
    status: Status,
}

impl Work {
    fn show(&mut self, live: &settings::Live, frame: &Frame, done: &Outcome) {
        if let Some(text) = self.status.text(live, frame, done) {
            self.governor.show(text);
        }
    }
}

struct Device {
    raw: ash::Device,
    next: vk::PFN_vkGetDeviceProcAddr,
    /// The newer way to map memory, if the game turned that on.
    map2: Option<vk::PFN_vkMapMemory2KHR>,
    unmap2: Option<vk::PFN_vkUnmapMemory2KHR>,
    images: Mutex<Images>,
    mailboxes: Mutex<Vec<Candidate>>,
    work: Mutex<Option<Work>>,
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
    put(&INSTANCES, loader::owner(instance), Instance { raw, next, caller: spoof::Caller::of(&*info) });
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
        if !settings::fixed().own_card {
            spoof::properties(&mut *out);
        }
    }
}

unsafe extern "system" fn get_physical_device_properties2(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_1().get_physical_device_properties2)(physical, out);
        if !settings::fixed().own_card {
            spoof::properties2(&mut *out, i.caller);
        }
    }
}

unsafe extern "system" fn get_physical_device_memory_properties(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_0().get_physical_device_memory_properties)(physical, out);
        spoof::memory(&mut *out, None, settings::fixed().memory);
    }
}

unsafe extern "system" fn get_physical_device_memory_properties2(physical: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties2) {
    if let Some(i) = instance_of(physical) {
        (i.raw.fp_v1_1().get_physical_device_memory_properties2)(physical, out);
        spoof::memory2(&mut *out, settings::fixed().memory);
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
    if settings::fixed().textures.is_some() {
        // A sampler made in such a heap never goes through vkCreateSampler, where it gets coarser.
        all.retain(|e| e.extension_name_as_c_str() != Ok(c"VK_EXT_descriptor_heap"));
    }
    for name in spoof::EXTENSIONS {
        if !settings::fixed().own_card && !all.iter().any(|e| e.extension_name_as_c_str() == Ok(name)) {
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
    let Some((next_instance, next, chain)) = loader::for_device(info) else { return FAILED };
    let Some(instance) = instance_of(physical) else { return FAILED };
    let Some(create) = next_instance(instance.raw.handle(), c"vkCreateDevice".as_ptr()) else { return FAILED };
    let create = std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkCreateDevice>(create);

    let offered = instance.raw.enumerate_device_extension_properties(physical).unwrap_or_default();
    // the driver doesn't know the made-up extensions
    let asked: &[*const c_char] = if info.enabled_extension_count == 0 { &[] } else { std::slice::from_raw_parts(info.pp_enabled_extension_names, info.enabled_extension_count as usize) };
    let made_up = |name: &CStr| spoof::EXTENSIONS.contains(&name) && !offered.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
    let names: Vec<_> = asked.iter().copied().filter(|n| !made_up(CStr::from_ptr(*n))).collect();

    if !settings::fixed().upscales {
        let result = create(physical, info, allocator, made);
        if result == vk::Result::SUCCESS {
            let device = *made;
            let raw = ash::Device::load_with(|name| pointer(loader::find(name, |n| next(device, n.as_ptr()))), device);
            put(&DEVICES, loader::owner(device), Device { raw, next, map2: None, unmap2: None, images: Default::default(), mailboxes: Default::default(), work: Default::default() });
        }
        return result;
    }

    let support = Support::ask(&instance.raw, physical, &offered);
    let (mut result, mut has) = support.create(info, &names, |with| create(physical, with, allocator, made));
    if result != vk::Result::SUCCESS {
        // Better a game without FSR 4 than no game.
        say!(WARN, "the driver won't turn on what FSR 4 needs ({result:?})");
        chain.rewind();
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
    // The upscaler that draws may be called on any queue that can compute.
    let families = instance.raw.get_physical_device_queue_family_properties(physical);
    let queues = if info.queue_create_info_count == 0 { &[] } else { std::slice::from_raw_parts(info.p_queue_create_infos, info.queue_create_info_count as usize) };
    let kinds = queues.iter().filter_map(|q| families.get(q.queue_family_index as usize)).map(|q| q.queue_flags);
    has.draw &= kinds.into_iter().all(|k| k.contains(vk::QueueFlags::GRAPHICS) || !k.contains(vk::QueueFlags::COMPUTE));
    let family = if info.queue_create_info_count > 0 { (*info.p_queue_create_infos).queue_family_index as usize } else { 0 };
    let timed = families.get(family).is_some_and(|q| q.timestamp_valid_bits != 0);
    let file_types = next(device, c"vkGetMemoryFdPropertiesKHR".as_ptr()).map(|f| std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkGetMemoryFdPropertiesKHR>(f));
    let gpu = Gpu::new(raw.clone(), has, instance.raw.get_physical_device_memory_properties(physical), timed.then_some(properties.limits.timestamp_period), file_types);
    let driver = properties.device_name_as_c_str().unwrap_or(c"?").to_string_lossy().into_owned();
    say!(INFO, "on {driver}: {has:?}");

    let mut work = Work { upscaler: Upscaler::new(gpu, settings::fixed().assets.clone(), settings::fixed().patience), governor: Governor::new(), status: Status::new(driver) };
    let live = work.governor.settings();
    work.show(&live, &Frame::default(), &Outcome { tag: live.backend.tag(), reason: "standby".into(), ..Default::default() });
    let either = |a: &CStr, b: &CStr| next(device, a.as_ptr()).or_else(|| next(device, b.as_ptr()));
    let map2 = either(c"vkMapMemory2KHR", c"vkMapMemory2").map(|f| std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkMapMemory2KHR>(f));
    let unmap2 = either(c"vkUnmapMemory2KHR", c"vkUnmapMemory2").map(|f| std::mem::transmute::<unsafe extern "system" fn(), vk::PFN_vkUnmapMemory2KHR>(f));
    put(&DEVICES, loader::owner(device), Device { raw, next, map2, unmap2, images: Default::default(), mailboxes: Default::default(), work: Mutex::new(Some(work)) });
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
        if size == Mailbox::BYTES && usage == Mailbox::USAGE {
            lock(&d.mailboxes).push(Candidate { buffer: *made, memory: vk::DeviceMemory::null(), offset: 0, at: 0 });
        }
    }
    result
}

unsafe extern "system" fn destroy_buffer(device: vk::Device, buffer: vk::Buffer, allocator: *const vk::AllocationCallbacks) {
    let Some(d) = device_of(device) else { return };
    lock(&d.mailboxes).retain(|b| b.buffer != buffer);
    (d.raw.fp_v1_0().destroy_buffer)(device, buffer, allocator);
}

unsafe extern "system" fn bind_buffer_memory(device: vk::Device, buffer: vk::Buffer, memory: vk::DeviceMemory, offset: u64) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().bind_buffer_memory)(device, buffer, memory, offset);
    if result == vk::Result::SUCCESS {
        if let Some(b) = lock(&d.mailboxes).iter_mut().find(|b| b.buffer == buffer) {
            (b.memory, b.offset) = (memory, offset);
        }
    }
    result
}

unsafe extern "system" fn map_memory(device: vk::Device, memory: vk::DeviceMemory, offset: u64, size: u64, flags: vk::MemoryMapFlags, at: *mut *mut c_void) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().map_memory)(device, memory, offset, size, flags, at);
    if result == vk::Result::SUCCESS {
        d.mapped(memory, offset, size, *at as usize);
    }
    result
}

unsafe extern "system" fn map_memory2(device: vk::Device, info: *const vk::MemoryMapInfoKHR, at: *mut *mut c_void) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let Some(map) = d.map2 else { return FAILED };
    let result = map(device, info, at);
    if result == vk::Result::SUCCESS {
        let vk::MemoryMapInfoKHR { memory, offset, size, .. } = *info;
        d.mapped(memory, offset, size, *at as usize);
    }
    result
}

unsafe extern "system" fn unmap_memory(device: vk::Device, memory: vk::DeviceMemory) {
    let Some(d) = device_of(device) else { return };
    d.unmapped(memory);
    (d.raw.fp_v1_0().unmap_memory)(device, memory);
}

unsafe extern "system" fn unmap_memory2(device: vk::Device, info: *const vk::MemoryUnmapInfoKHR) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let Some(unmap) = d.unmap2 else { return FAILED };
    d.unmapped((*info).memory);
    unmap(device, info)
}

unsafe extern "system" fn create_image(device: vk::Device, info: *const vk::ImageCreateInfo, allocator: *const vk::AllocationCallbacks, made: *mut vk::Image) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let result = (d.raw.fp_v1_0().create_image)(device, info, allocator, made);
    if result == vk::Result::SUCCESS {
        let vk::ImageCreateInfo { format, extent, usage, .. } = *info;
        lock(&d.images).made.insert(*made, Made { format, w: extent.width, h: extent.height, usage, used: false });
    }
    result
}

unsafe extern "system" fn destroy_image(device: vk::Device, image: vk::Image, allocator: *const vk::AllocationCallbacks) {
    let Some(d) = device_of(device) else { return };
    lock(&d.images).destroyed(image);
    (d.raw.fp_v1_0().destroy_image)(device, image, allocator);
}

/// The same sampler, but lighter. That's only for the surfaces of things. A game also samples pictures
/// it made itself, for shadows, reflections or to find out what's hidden, and goes by the exact copy
/// it asks for. Surfaces are looked at from a slant, or their texture repeats.
fn lighter(mut s: vk::SamplerCreateInfo, how: Textures) -> vk::SamplerCreateInfo {
    let smooth = s.min_filter == vk::Filter::LINEAR && s.mag_filter == vk::Filter::LINEAR;
    let repeats = [s.address_mode_u, s.address_mode_v].iter().all(|m| [vk::SamplerAddressMode::REPEAT, vk::SamplerAddressMode::MIRRORED_REPEAT].contains(m));
    if s.compare_enable != 0 || s.unnormalized_coordinates != 0 || !(s.anisotropy_enable != 0 || smooth && repeats) {
        return s;
    }
    // without a range, there are no smaller copies to pick from
    if s.max_lod > s.min_lod {
        // no driver has to go further than 2
        s.mip_lod_bias = if s.mip_lod_bias < 2.0 { (s.mip_lod_bias + how.smaller).min(2.0) } else { s.mip_lod_bias };
    }
    if s.anisotropy_enable != 0 && s.max_anisotropy > how.looks {
        s.max_anisotropy = how.looks;
        s.anisotropy_enable = (how.looks > 1.0).into();
    }
    s
}

unsafe extern "system" fn create_sampler(device: vk::Device, info: *const vk::SamplerCreateInfo, allocator: *const vk::AllocationCallbacks, made: *mut vk::Sampler) -> vk::Result {
    let Some(d) = device_of(device) else { return FAILED };
    let ours = settings::fixed().textures.map_or(*info, |how| lighter(*info, how));
    (d.raw.fp_v1_0().create_sampler)(device, &ours, allocator, made)
}

// ---- the doorbell

unsafe extern "system" fn cmd_update_buffer(commands: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, size: u64, data: *const c_void) {
    let Some(d) = device_of(commands) else { return };
    if offset == Mailbox::BELL_AT && size == size_of::<Bell>() as u64 && !data.is_null() {
        let ring = Ring::parse(data.cast::<Bell>().read_unaligned());
        if ring.is_some_and(|(ring, seq)| d.answer(commands, buffer, ring, seq)) {
            // it was only ever meant for us
            return;
        }
    }
    (d.raw.fp_v1_0().cmd_update_buffer)(commands, buffer, offset, size, data);
}

impl Device {
    /// The CPU sees a piece of memory from now on. There may be a mailbox in it.
    fn mapped(&self, memory: vk::DeviceMemory, offset: u64, size: u64, at: usize) {
        let mut found = false;
        for b in lock(&self.mailboxes).iter_mut().filter(|b| b.memory == memory && b.offset >= offset) {
            let inside = b.offset - offset;
            if size == vk::WHOLE_SIZE || inside + Mailbox::BYTES <= size {
                b.at = at + inside as usize;
                found = true;
            }
        }
        // Nearly always a bridge DLL's, which a game loads some time before the first frame.
        if !found { return }
        if let Some(work) = lock(&self.work).as_mut() {
            let live = work.governor.settings();
            work.upscaler.prepare(&live);
        }
    }

    fn unmapped(&self, memory: vk::DeviceMemory) { lock(&self.mailboxes).iter_mut().filter(|b| b.memory == memory).for_each(|b| b.at = 0) }

    /// The frame in the mailbox behind a buffer, if there's a mailbox. The rest of the game doesn't
    /// have to wait to map its memory while we're at work on it.
    fn letter(&self, buffer: vk::Buffer, seq: u64) -> Option<Option<Frame>> {
        lock(&self.mailboxes).iter().find(|b| b.buffer == buffer).and_then(Candidate::mailbox).map(|m| m.frame(seq))
    }

    fn reply(&self, buffer: vk::Buffer, seq: u64, drawn: bool) {
        if let Some(mailbox) = lock(&self.mailboxes).iter().find(|b| b.buffer == buffer).and_then(Candidate::mailbox) {
            mailbox.answer(seq, drawn);
        }
    }

    /// False if it isn't a bridge DLL ringing after all.
    fn answer(&self, commands: vk::CommandBuffer, buffer: vk::Buffer, ring: Ring, seq: u64) -> bool {
        let Some(letter) = self.letter(buffer, seq) else { return false };
        let mut work = lock(&self.work);
        let Some(work) = work.as_mut() else { return false };
        let live = work.governor.settings();
        let drawn = match (ring, letter) {
            (Ring::Hello, _) => {
                say!(INFO, "a bridge DLL is here, and gets {}", live.backend.name());
                false
            }
            (Ring::Frame, Some(mut frame)) => {
                let done = self.upscale(work, commands, &mut frame, &live);
                work.show(&live, &frame, &done);
                done.active
            }
            (Ring::Frame, None) => return false,
        };
        self.reply(buffer, seq, drawn);
        true
    }

    fn upscale(&self, work: &mut Work, commands: vk::CommandBuffer, frame: &mut Frame, live: &settings::Live) -> Outcome {
        let fixed = settings::fixed();
        if fixed.not_hdr {
            frame.flags &= !flag::HDR;
        }
        if fixed.auto_exposure {
            frame.flags |= flag::AUTO_EXPOSURE;
        }
        if fixed.no_display_mv {
            frame.flags &= !flag::DISPLAY_RES_MV;
        }

        let mut images = lock(&self.images);
        let gone = std::mem::take(&mut images.gone);
        let mut picture = |r: &ImageRef| {
            let made = if r.image == 0 { None } else { images.use_one(r) };
            let format = match vk::Format::from_raw(r.format) {
                vk::Format::UNDEFINED => made.map_or(vk::Format::UNDEFINED, |m| m.format),
                given => given,
            };
            (Picture { image: vk::Image::from_raw(r.image), format }, made)
        };
        let (color, input) = picture(&frame.color);
        let (finished, output) = picture(&frame.output);
        let [depth, motion, reactive, exposure] = [&frame.depth, &frame.motion, &frame.reactive, &frame.exposure].map(|r| picture(r).0);
        drop(images);
        // A view can call back into the driver when dropped. Let the game register
        // and destroy other images in the meantime. Most frames have none to retire.
        if !gone.is_empty() { work.upscaler.views.forget(&gone); }
        (frame.render_w, frame.render_h) = size([frame.render_w, frame.render_h], &frame.color, input);
        (frame.output_w, frame.output_h) = size([frame.output_w, frame.output_h], &frame.output, output);
        let job = Job {
            color,
            depth,
            motion,
            reactive,
            exposure,
            output: finished,
            output_writable: output.is_some_and(|m| m.usage.contains(vk::ImageUsageFlags::STORAGE)),
            output_drawable: output.is_some_and(|m| m.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)),
            render: (frame.render_w, frame.render_h),
            out_w: frame.output_w,
            out_h: frame.output_h,
            sharpness: live.sharpness,
            frame,
        };
        if job.color.image == vk::Image::null() || job.output.image == vk::Image::null() || [frame.render_w, frame.render_h, frame.output_w, frame.output_h].contains(&0) {
            return Outcome { tag: live.backend.tag(), reason: "empty_frame".into(), ..Default::default() };
        }
        work.upscaler.run(commands, &job, live)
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

/// Only what the settings call for, so that the game reaches the driver directly for the rest.
unsafe fn device_function(name: &CStr) -> vk::PFN_vkVoidFunction {
    let fixed = settings::fixed();
    let always = ours!(name.to_bytes(),
        b"vkGetDeviceProcAddr" => get_device_proc_addr: PFN_vkGetDeviceProcAddr,
        b"vkDestroyDevice" => destroy_device: PFN_vkDestroyDevice,
    );
    let textures = || if fixed.textures.is_some() { ours!(name.to_bytes(), b"vkCreateSampler" => create_sampler: PFN_vkCreateSampler,) } else { None };
    always.or_else(textures).or_else(|| if fixed.upscales { upscaling_function(name) } else { None })
}

unsafe fn upscaling_function(name: &CStr) -> vk::PFN_vkVoidFunction {
    ours!(name.to_bytes(),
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

/// Only for a device that has them itself: Wine uses them as soon as they're there.
unsafe fn newer_function(name: &CStr) -> vk::PFN_vkVoidFunction {
    ours!(name.to_bytes(),
        b"vkMapMemory2" => map_memory2: PFN_vkMapMemory2KHR,
        b"vkMapMemory2KHR" => map_memory2: PFN_vkMapMemory2KHR,
        b"vkUnmapMemory2" => unmap_memory2: PFN_vkUnmapMemory2KHR,
        b"vkUnmapMemory2KHR" => unmap_memory2: PFN_vkUnmapMemory2KHR,
    )
}

pub unsafe extern "system" fn get_device_proc_addr(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let c = CStr::from_ptr(name);
    device_function(c).or_else(|| {
        let next = (device_of(device)?.next)(device, name)?;
        if settings::fixed().upscales { newer_function(c).or(Some(next)) } else { Some(next) }
    })
}

pub unsafe extern "system" fn get_instance_proc_addr(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let c = CStr::from_ptr(name);
    let ours = instance_function(c).or_else(|| device_function(c));
    if ours.is_some() || instance == vk::Instance::null() {
        return ours;
    }
    (instance_of(instance)?.next)(instance, name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samplers_get_lighter() {
        let how = Textures { smaller: 1.0, looks: 1.0 };
        let usual = vk::SamplerCreateInfo { max_lod: 1000.0, mip_lod_bias: -0.5, anisotropy_enable: 1, max_anisotropy: 16.0, ..Default::default() };
        let of = |s: vk::SamplerCreateInfo, how| {
            let s = lighter(s, how);
            (s.mip_lod_bias, s.anisotropy_enable, s.max_anisotropy)
        };
        assert_eq!(of(usual, how), (0.5, 0, 1.0));
        assert_eq!(of(usual, Textures { smaller: 0.5, looks: 4.0 }), (0.0, 1, 4.0));
        assert_eq!(of(vk::SamplerCreateInfo { mip_lod_bias: 1.75, ..usual }, how), (2.0, 0, 1.0));
        assert_eq!(of(vk::SamplerCreateInfo { mip_lod_bias: 3.0, ..usual }, how), (3.0, 0, 1.0));
        // one for a texture without smaller copies, one that looks less than that anyway, and one for shadows
        assert_eq!(of(vk::SamplerCreateInfo { max_lod: 0.0, ..usual }, how), (-0.5, 0, 1.0));
        assert_eq!(of(vk::SamplerCreateInfo { max_anisotropy: 2.0, ..usual }, Textures { smaller: 0.5, looks: 4.0 }), (0.0, 1, 2.0));
        assert_eq!(of(vk::SamplerCreateInfo { compare_enable: 1, ..usual }, how), (-0.5, 1, 16.0));
        // without anisotropy it has to be smooth and repeat (which is 0) to be a surface
        let plain = vk::SamplerCreateInfo { anisotropy_enable: 0, max_anisotropy: 1.0, min_filter: vk::Filter::LINEAR, mag_filter: vk::Filter::LINEAR, ..usual };
        assert_eq!(of(plain, how), (0.5, 0, 1.0));
        assert_eq!(of(vk::SamplerCreateInfo { address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE, ..plain }, how), (-0.5, 0, 1.0));
        assert_eq!(of(vk::SamplerCreateInfo { min_filter: vk::Filter::NEAREST, ..plain }, how), (-0.5, 0, 1.0));
    }

    #[test]
    fn only_used_images_are_missed() {
        let mut images = Images::default();
        let plain = Made { format: vk::Format::R8_UNORM, w: 1, h: 1, usage: Default::default(), used: false };
        for i in 1..=1000 {
            images.made.insert(vk::Image::from_raw(i), plain);
        }
        assert!(images.use_one(&ImageRef { image: 7, ..Default::default() }).is_some());
        assert!(images.use_one(&ImageRef::default()).is_none());
        (1..=1000).for_each(|i| images.destroyed(vk::Image::from_raw(i)));
        assert!(images.made.is_empty());
        assert_eq!(images.gone, [vk::Image::from_raw(7)]);
    }
}
