//! The way from a game's graphics device to NeuralScale's layer, whichever API the game uses.

use crate::common::Texture;
use crate::interop::{Dx11, Dx11Texture, Dx12, Handles};
use crate::win;
use ash::vk::{self, Handle};
use neuralscale_proto::{Bell, Frame, ImageRef, Mailbox, Ring};
use std::ffi::c_void;

pub struct Link {
    layer: Layer,
    through: Through,
}

enum Through {
    Vulkan,
    Dx12(Dx12),
    Dx11(Box<Submitter>),
}

// The device it belongs to may be used from any thread, and only `&mut` changes anything.
unsafe impl Send for Link {}

/// The buffer the layer listens to.
struct Layer {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Where the CPU sees it.
    mailbox: *const Mailbox,
    /// The number of the last frame.
    seq: u64,
}

impl Link {
    pub unsafe fn vulkan(handles: Handles) -> Option<Self> { Self::new(handles, Through::Vulkan) }

    /// For a Direct3D 12 device, if it's vkd3d-proton's.
    pub unsafe fn dx12(device: *mut c_void) -> Option<Self> {
        let dx12 = Dx12::of(device)?;
        Self::new(dx12.vulkan()?, Through::Dx12(dx12))
    }

    /// For a Direct3D 11 device, if it's DXVK's.
    pub unsafe fn dx11(device: *mut c_void) -> Option<Self> {
        let dx11 = Dx11::of(device)?;
        let handles = dx11.vulkan()?;
        let submitter = Submitter::new(&functions(handles.device)?, dx11)?;
        Self::new(handles, Through::Dx11(Box::new(submitter)))
    }

    unsafe fn new(handles: Handles, through: Through) -> Option<Self> {
        let types = memory_types(&handles);
        Some(Self { layer: Layer::new(functions(handles.device)?, types.as_deref())?, through })
    }

    pub fn is_vulkan(&self) -> bool { matches!(self.through, Through::Vulkan) }

    /// The Vulkan image behind one of the game's textures.
    pub unsafe fn picture(&mut self, t: Texture) -> ImageRef {
        let (image, format, layout) = match &mut self.through {
            // the layer knows the format of every image there is
            Through::Vulkan => (vk::Image::from_raw(t.object as u64), vk::Format::UNDEFINED, t.state.layout()),
            Through::Dx12(dx12) => match dx12.image(t.object) {
                Some((image, format)) => (image, format, dx12.layout(t.object, t.state.dx12()).unwrap_or(t.state.layout())),
                None => return ImageRef::default(),
            },
            Through::Dx11(submitter) => match submitter.image(t.object) {
                Some((image, format, layout)) => (image, format, layout),
                None => return ImageRef::default(),
            },
        };
        if image == vk::Image::null() {
            return ImageRef::default();
        }
        ImageRef { image: image.as_raw(), view: t.view, format: format.as_raw(), layout: layout.as_raw(), width: t.size[0], height: t.size[1], ..Default::default() }
    }

    /// Hands a frame to the layer. `commands` is where the game wants the work: a Vulkan command
    /// buffer, a Direct3D 12 command list, or nothing for Direct3D 11. False if the game's output
    /// was left as it was.
    pub unsafe fn upscale(&mut self, commands: *mut c_void, frame: &Frame) -> bool {
        let Self { layer, through } = self;
        layer.seq += 1;
        let upscale = |commands| layer.ring(commands, frame) || layer.stretch(commands, frame);
        match through {
            Through::Vulkan => upscale(vk::CommandBuffer::from_raw(commands as u64)),
            Through::Dx12(dx12) => dx12.record(commands, upscale),
            Through::Dx11(submitter) => submitter.run(&layer.device, upscale),
        }
    }
}

impl Layer {
    unsafe fn new(device: ash::Device, types: Option<&[vk::MemoryPropertyFlags]>) -> Option<Self> {
        let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        // FSR 2 on Vulkan doesn't say which GPU it is. Then the first memory that works will do.
        let good = |i: &u32| types.is_none_or(|t| t.get(*i as usize).is_some_and(|t| t.contains(wanted)));
        let (buffer, memory, mailbox) = (0..32).filter(good).find_map(|i| mailbox_in(&device, i))?;
        (*mailbox).open();
        Some(Self { device, buffer, memory, mailbox, seq: 0 })
    }

    fn mailbox(&self) -> &Mailbox { unsafe { &*self.mailbox } }

    /// Rings the layer, which adds its work to `commands` before this returns.
    unsafe fn ring(&self, commands: vk::CommandBuffer, frame: &Frame) -> bool {
        self.mailbox().put(self.seq, frame);
        let bell: Bell = Ring::Frame.bell(self.seq);
        let bytes = std::slice::from_raw_parts(bell.as_ptr().cast::<u8>(), size_of::<Bell>());
        self.device.cmd_update_buffer(commands, self.buffer, Mailbox::BELL_AT, bytes);
        self.mailbox().drawn(self.seq)
    }

    /// Only makes the picture bigger, for when the layer isn't there. The game's output would
    /// otherwise stay empty.
    unsafe fn stretch(&self, commands: vk::CommandBuffer, f: &Frame) -> bool {
        if f.color.image == 0 || f.output.image == 0 || [f.render_w, f.render_h, f.output_w, f.output_h].contains(&0) {
            return false;
        }
        const COLOR: vk::ImageAspectFlags = vk::ImageAspectFlags::COLOR;
        let whole = vk::ImageSubresourceRange { aspect_mask: COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 };
        let any = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let images = [
            (&f.color, vk::AccessFlags::TRANSFER_READ, vk::ImageLayout::TRANSFER_SRC_OPTIMAL),
            (&f.output, vk::AccessFlags::TRANSFER_WRITE, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        ];
        let barrier = |image: u64, (from, old): (vk::AccessFlags, vk::ImageLayout), (to, new): (vk::AccessFlags, vk::ImageLayout)| {
            vk::ImageMemoryBarrier::default()
                .image(vk::Image::from_raw(image))
                .subresource_range(whole)
                .src_access_mask(from)
                .dst_access_mask(to)
                .old_layout(old)
                .new_layout(new)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        };
        let before = images.map(|(i, access, layout)| barrier(i.image, (any, i.layout_or(vk::ImageLayout::GENERAL)), (access, layout)));
        let after = images.map(|(i, access, layout)| barrier(i.image, (access, layout), (any, i.layout_or(vk::ImageLayout::GENERAL))));
        let area = |i: &ImageRef, w: u32, h: u32| {
            let (x, y) = (i32::from(i.x), i32::from(i.y));
            [vk::Offset3D { x, y, z: 0 }, vk::Offset3D { x: x + w as i32, y: y + h as i32, z: 1 }]
        };
        let layer = vk::ImageSubresourceLayers { aspect_mask: COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let blit = vk::ImageBlit {
            src_subresource: layer,
            src_offsets: area(&f.color, f.render_w, f.render_h),
            dst_subresource: layer,
            dst_offsets: area(&f.output, f.output_w, f.output_h),
        };
        let (all, transfer, none) = (vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty());
        self.device.cmd_pipeline_barrier(commands, all, transfer, none, &[], &[], &before);
        self.device.cmd_blit_image(commands, before[0].image, images[0].2, before[1].image, images[1].2, &[blit], vk::Filter::LINEAR);
        self.device.cmd_pipeline_barrier(commands, transfer, all, none, &[], &[], &after);
        true
    }
}

impl Drop for Link {
    fn drop(&mut self) {
        unsafe {
            let Layer { device, buffer, memory, .. } = &self.layer;
            if let Through::Dx11(submitter) = &mut self.through {
                submitter.free(device);
            }
            device.destroy_buffer(*buffer, None);
            device.free_memory(*memory, None);
        }
    }
}

/// A device's Vulkan functions.
unsafe fn functions(device: vk::Device) -> Option<ash::Device> {
    let get = win::function(c"vulkan-1.dll", c"vkGetDeviceProcAddr");
    if get.is_null() || device == vk::Device::null() {
        return None;
    }
    let get: vk::PFN_vkGetDeviceProcAddr = std::mem::transmute(get);
    let look_up = |name: &std::ffi::CStr| get(device, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const c_void);
    Some(ash::Device::load_with(look_up, device))
}

/// The kinds of memory there are, if the game said which GPU it's using.
unsafe fn memory_types(handles: &Handles) -> Option<Vec<vk::MemoryPropertyFlags>> {
    let get = win::function(c"vulkan-1.dll", c"vkGetPhysicalDeviceMemoryProperties");
    if get.is_null() || handles.physical == vk::PhysicalDevice::null() {
        return None;
    }
    let get: vk::PFN_vkGetPhysicalDeviceMemoryProperties = std::mem::transmute(get);
    let mut all = Default::default();
    get(handles.physical, &mut all);
    Some(all.memory_types_as_slice().iter().map(|t| t.property_flags).collect())
}

/// Makes a buffer for the mailbox in one kind of memory, if it can be there.
unsafe fn mailbox_in(device: &ash::Device, memory_type: u32) -> Option<(vk::Buffer, vk::DeviceMemory, *const Mailbox)> {
    let buffer = device.create_buffer(&vk::BufferCreateInfo::default().size(Mailbox::BYTES).usage(Mailbox::USAGE), None).ok()?;
    let needs = device.get_buffer_memory_requirements(buffer);
    let info = vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(memory_type);
    let memory = if needs.memory_type_bits & 1 << memory_type != 0 { device.allocate_memory(&info, None).unwrap_or_default() } else { vk::DeviceMemory::null() };
    if memory != vk::DeviceMemory::null() {
        // the layer expects this order
        if device.bind_buffer_memory(buffer, memory, 0).is_ok() {
            if let Ok(at) = device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) {
                at.cast::<u8>().write_bytes(0, Mailbox::BYTES as usize);
                return Some((buffer, memory, at.cast()));
            }
        }
        device.free_memory(memory, None);
    }
    device.destroy_buffer(buffer, None);
    None
}

/// How many Direct3D 11 frames can be on their way at once, never more than in the layer.
const FRAMES: usize = 4;

/// Direct3D 11 has no command lists to add to, so our work goes to its queue in our own command
/// buffers, right after what the game has drawn so far.
struct Submitter {
    dx11: Dx11,
    queue: vk::Queue,
    pool: vk::CommandPool,
    frames: [InFlight; FRAMES],
    next: usize,
    /// The textures looked up for the next frame.
    textures: Vec<Dx11Texture>,
}

struct InFlight {
    commands: vk::CommandBuffer,
    done: vk::Fence,
    waiting: bool,
    /// The game may let go of its textures whenever it likes, so these stay until the GPU is done.
    textures: Vec<Dx11Texture>,
}

impl InFlight {
    fn finish(&mut self) {
        self.waiting = false;
        self.textures.clear();
    }
}

impl Submitter {
    unsafe fn new(device: &ash::Device, dx11: Dx11) -> Option<Self> {
        let (queue, family) = dx11.queue()?;
        let info = vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER).queue_family_index(family);
        let pool = device.create_command_pool(&info, None).ok()?;
        let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(FRAMES as u32);
        let mut frames = [(); FRAMES].map(|()| InFlight { commands: vk::CommandBuffer::null(), done: vk::Fence::null(), waiting: false, textures: Vec::new() });
        let ready = device.allocate_command_buffers(&info).is_ok_and(|all| {
            frames.iter_mut().zip(all).all(|(frame, commands)| {
                frame.commands = commands;
                frame.done = device.create_fence(&Default::default(), None).unwrap_or_default();
                frame.done != vk::Fence::null()
            })
        });
        let mut submitter = Self { dx11, queue, pool, frames, next: 0, textures: Vec::new() };
        if !ready {
            submitter.free(device);
            return None;
        }
        Some(submitter)
    }

    unsafe fn image(&mut self, texture: *mut c_void) -> Option<(vk::Image, vk::Format, vk::ImageLayout)> {
        let texture = Dx11Texture::of(texture)?;
        let (image, layout, info) = texture.image()?;
        let found = (image, info.format, layout);
        self.textures.push(texture);
        Some(found)
    }

    /// Records one frame and sends it off.
    unsafe fn run(&mut self, device: &ash::Device, record: impl FnOnce(vk::CommandBuffer) -> bool) -> bool {
        let textures = std::mem::take(&mut self.textures);
        for frame in self.frames.iter_mut().filter(|f| f.waiting) {
            if device.get_fence_status(frame.done) == Ok(true) {
                frame.finish();
            }
        }
        self.next = (self.next + 1) % FRAMES;
        let frame = &mut self.frames[self.next];
        const SECOND: u64 = 1_000_000_000;
        if frame.waiting {
            if device.wait_for_fences(&[frame.done], true, SECOND).is_err() {
                return false;
            }
            frame.finish();
        }
        let once = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if device.reset_fences(&[frame.done]).is_err() || device.begin_command_buffer(frame.commands, &once).is_err() {
            return false;
        }
        let recorded = record(frame.commands);
        if device.end_command_buffer(frame.commands).is_err() || !recorded {
            return false;
        }
        let commands = [frame.commands];
        let submit = vk::SubmitInfo::default().command_buffers(&commands);
        frame.waiting = self.dx11.after_drawing(|| device.queue_submit(self.queue, &[submit], frame.done)).is_ok();
        frame.textures = textures;
        frame.waiting
    }

    unsafe fn free(&mut self, device: &ash::Device) {
        for frame in &mut self.frames {
            if frame.waiting {
                let _ = device.wait_for_fences(&[frame.done], true, u64::MAX);
            }
            device.destroy_fence(frame.done, None);
        }
        device.destroy_command_pool(self.pool, None);
    }
}
