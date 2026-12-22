//! The part of Vulkan the upscalers share. Everything created here cleans up after itself, so an
//! upscaler that fails halfway through setting up leaves nothing behind.

use ash::vk;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

/// What FSR 4 needs from the driver.
#[derive(Clone, Copy, Default, Debug)]
pub struct Has {
    /// 16-bit floats, integer dot products and 2x2 quads in compute shaders.
    pub f16: bool,
    pub dot: bool,
    pub quads: bool,
    pub i8: bool,
    /// Bindings that hold any kind of descriptor, and may be left empty.
    pub mutable: bool,
    /// Buffers shaders reach by their address.
    pub address: bool,
    /// Memory that comes from another device as a file.
    pub dma_buf: bool,
}

pub struct Gpu {
    pub dev: ash::Device,
    pub has: Has,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Nanoseconds per timestamp tick, if the queue can take timestamps.
    tick_ns: Option<f32>,
    /// Says which kinds of memory a dma-buf can be.
    file_types: Option<vk::PFN_vkGetMemoryFdPropertiesKHR>,
}

impl Gpu {
    pub fn new(dev: ash::Device, has: Has, memory: vk::PhysicalDeviceMemoryProperties, tick_ns: Option<f32>, file_types: Option<vk::PFN_vkGetMemoryFdPropertiesKHR>) -> Arc<Self> {
        Arc::new(Self { dev, has, memory, tick_ns: tick_ns.filter(|t| *t > 0.0), file_types: file_types.filter(|_| has.dma_buf) })
    }

    /// A memory type with the wanted properties, or any that's allowed.
    fn memory_type(&self, allowed: u32, wanted: vk::MemoryPropertyFlags) -> Option<u32> {
        let types = &self.memory.memory_types[..self.memory.memory_type_count as usize];
        let ok = |i: &usize| allowed & 1 << i != 0;
        (0..types.len())
            .find(|i| ok(i) && types[*i].property_flags.contains(wanted))
            .or_else(|| (0..types.len()).find(ok))
            .map(|i| i as u32)
    }

    fn allocate(self: &Arc<Self>, need: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags, flags: vk::MemoryAllocateFlags) -> Option<Memory> {
        let mut flags_info = vk::MemoryAllocateFlagsInfo::default().flags(flags);
        let mut info = vk::MemoryAllocateInfo::default()
            .allocation_size(need.size)
            .memory_type_index(self.memory_type(need.memory_type_bits, wanted)?);
        if !flags.is_empty() {
            info = info.push_next(&mut flags_info);
        }
        Some(Memory { raw: unsafe { self.dev.allocate_memory(&info, None) }.ok()?, gpu: self.clone() })
    }
}

macro_rules! owned {
    ($($name:ident($raw:ty) $destroy:ident;)*) => {$(
        pub struct $name { pub raw: $raw, gpu: Arc<Gpu> }
        impl Drop for $name {
            fn drop(&mut self) { unsafe { self.gpu.dev.$destroy(self.raw, None) } }
        }
    )*};
}
owned! {
    Memory(vk::DeviceMemory) free_memory;
    RawImage(vk::Image) destroy_image;
    RawBuffer(vk::Buffer) destroy_buffer;
    View(vk::ImageView) destroy_image_view;
    Sampler(vk::Sampler) destroy_sampler;
    Shader(vk::ShaderModule) destroy_shader_module;
    SetLayout(vk::DescriptorSetLayout) destroy_descriptor_set_layout;
    PipelineLayout(vk::PipelineLayout) destroy_pipeline_layout;
    Pipeline(vk::Pipeline) destroy_pipeline;
    DescriptorPool(vk::DescriptorPool) destroy_descriptor_pool;
    QueryPool(vk::QueryPool) destroy_query_pool;
    Event(vk::Event) destroy_event;
}

impl Event {
    pub fn new(gpu: &Arc<Gpu>) -> Option<Self> { Some(Self { raw: unsafe { gpu.dev.create_event(&vk::EventCreateInfo::default(), None) }.ok()?, gpu: gpu.clone() }) }
}

/// Things the GPU may still be using, with the frame they were last used in.
pub struct Old<T>(Vec<(u64, T)>);

impl<T> Default for Old<T> {
    fn default() -> Self { Self(Vec::new()) }
}

impl<T> Old<T> {
    pub fn keep(&mut self, frame: u64, thing: Option<T>) { self.0.extend(thing.map(|t| (frame, t))); }
    /// Lets go of what no frame can be using any more.
    pub fn tidy(&mut self, frame: u64) { self.0.retain(|(last, _)| frame.wrapping_sub(*last) <= SLOTS as u64); }
}

/// Frames that can be on their way at once, each with descriptors and settings of its own: the GPU
/// may still be reading the last ones. Games have three at most. It has to be even, since every
/// second frame uses the other one of two images.
pub const SLOTS: usize = 4;

const COLOR: vk::ImageSubresourceRange = range(vk::ImageAspectFlags::COLOR);

const fn range(aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

fn view(gpu: &Arc<Gpu>, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<View> {
    let info = vk::ImageViewCreateInfo::default()
        .image(image)
        .view_type(vk::ImageViewType::TYPE_2D)
        .format(format)
        .subresource_range(range(aspect));
    Some(View { raw: unsafe { gpu.dev.create_image_view(&info, None) }.ok()?, gpu: gpu.clone() })
}

/// An image of our own. Fields drop in order: the view, then the image, then its memory.
pub struct Image {
    view: View,
    image: RawImage,
    _memory: Memory,
    pub w: u32,
    pub h: u32,
    /// Something has been drawn into it, so its contents and layout mean something.
    pub ready: bool,
}

impl Image {
    pub fn new(gpu: &Arc<Gpu>, w: u32, h: u32, format: vk::Format, usage: vk::ImageUsageFlags) -> Option<Self> {
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        let image = RawImage { raw: unsafe { gpu.dev.create_image(&info, None) }.ok()?, gpu: gpu.clone() };
        let need = unsafe { gpu.dev.get_image_memory_requirements(image.raw) };
        let memory = gpu.allocate(need, vk::MemoryPropertyFlags::DEVICE_LOCAL, Default::default())?;
        unsafe { gpu.dev.bind_image_memory(image.raw, memory.raw, 0) }.ok()?;
        Some(Self { view: view(gpu, image.raw, format, vk::ImageAspectFlags::COLOR)?, image, _memory: memory, w, h, ready: false })
    }

    pub fn raw(&self) -> vk::Image { self.image.raw }
    pub fn view(&self) -> vk::ImageView { self.view.raw }
}

/// A buffer of our own.
pub struct Buffer {
    buffer: RawBuffer,
    memory: Memory,
    /// Where the CPU sees it, if it does.
    at: *mut u8,
    pub size: u64,
}

// The pointer is to GPU memory this struct owns; nothing else has it.
unsafe impl Send for Buffer {}

impl Buffer {
    fn new(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags, wanted: vk::MemoryPropertyFlags) -> Option<Self> {
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        let buffer = RawBuffer { raw: unsafe { gpu.dev.create_buffer(&info, None) }.ok()?, gpu: gpu.clone() };
        let need = unsafe { gpu.dev.get_buffer_memory_requirements(buffer.raw) };
        let by_address = usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let memory = gpu.allocate(need, wanted, if by_address { vk::MemoryAllocateFlags::DEVICE_ADDRESS } else { Default::default() })?;
        unsafe { gpu.dev.bind_buffer_memory(buffer.raw, memory.raw, 0) }.ok()?;
        Some(Self { buffer, memory, at: std::ptr::null_mut(), size })
    }

    /// Only the GPU reaches it.
    pub fn on_gpu(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Option<Self> {
        Self::new(gpu, size, usage, vk::MemoryPropertyFlags::DEVICE_LOCAL)
    }

    /// The CPU can write it at any time.
    pub fn shared(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Option<Self> {
        let mut b = Self::new(gpu, size, usage, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        b.at = unsafe { gpu.dev.map_memory(b.memory.raw, 0, size, vk::MemoryMapFlags::empty()) }.ok()?.cast();
        Some(b)
    }

    /// The CPU reads it as well, and a lot of it.
    pub fn read_back(gpu: &Arc<Gpu>, size: u64, usage: vk::BufferUsageFlags) -> Option<Self> {
        type M = vk::MemoryPropertyFlags;
        let mut b = Self::new(gpu, size, usage, M::HOST_VISIBLE | M::HOST_COHERENT | M::HOST_CACHED)?;
        b.at = unsafe { gpu.dev.map_memory(b.memory.raw, 0, size, vk::MemoryMapFlags::empty()) }.ok()?.cast();
        Some(b)
    }

    /// Memory another device made, as a dma-buf.
    pub fn from_file(gpu: &Arc<Gpu>, file: i32, size: u64, usage: vk::BufferUsageFlags) -> Option<Self> {
        const DMA_BUF: vk::ExternalMemoryHandleTypeFlags = vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT;
        let mut from = vk::ExternalMemoryBufferCreateInfo::default().handle_types(DMA_BUF);
        let info = vk::BufferCreateInfo::default().size(size).usage(usage).push_next(&mut from);
        let buffer = RawBuffer { raw: unsafe { gpu.dev.create_buffer(&info, None) }.ok()?, gpu: gpu.clone() };
        let need = unsafe { gpu.dev.get_buffer_memory_requirements(buffer.raw) };
        let mut types = vk::MemoryFdPropertiesKHR::default();
        let asked = unsafe { gpu.file_types?(gpu.dev.handle(), DMA_BUF, file, &mut types) };
        let allowed = need.memory_type_bits & types.memory_type_bits;
        if asked != vk::Result::SUCCESS || allowed == 0 || need.size > size {
            return None;
        }
        // Vulkan takes the file it's given if all goes well, so it gets one of its own
        let own = unsafe { libc::fcntl(file, libc::F_DUPFD_CLOEXEC, 0) };
        let mut import = vk::ImportMemoryFdInfoKHR::default().handle_type(DMA_BUF).fd(own);
        let info = vk::MemoryAllocateInfo::default().allocation_size(size).memory_type_index(allowed.trailing_zeros()).push_next(&mut import);
        let Ok(raw) = (unsafe { gpu.dev.allocate_memory(&info, None) }) else {
            unsafe { libc::close(own) };
            return None;
        };
        let memory = Memory { raw, gpu: gpu.clone() };
        unsafe { gpu.dev.bind_buffer_memory(buffer.raw, memory.raw, 0) }.ok()?;
        Some(Self { buffer, memory, at: std::ptr::null_mut(), size })
    }

    pub fn raw(&self) -> vk::Buffer { self.buffer.raw }

    /// Where the CPU sees it. Null if it doesn't.
    pub fn at(&self) -> *mut u8 { self.at }

    /// Clears it from the CPU.
    pub fn zero(&self) {
        assert!(!self.at.is_null());
        unsafe { self.at.write_bytes(0, self.size as usize) }
    }

    /// One of the numbers in it, which the GPU may change at any time.
    pub fn word(&self, i: usize) -> *const AtomicU32 {
        assert!(!self.at.is_null() && (i + 1) * 4 <= self.size as usize);
        unsafe { self.at.cast::<AtomicU32>().add(i) }
    }

    pub fn write(&mut self, offset: usize, data: &[u8]) {
        assert!(!self.at.is_null() && offset + data.len() <= self.size as usize);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.at.add(offset), data.len()) }
    }

    /// A part of it, for a descriptor.
    pub fn part(&self, offset: u64, range: u64) -> vk::DescriptorBufferInfo { vk::DescriptorBufferInfo { buffer: self.raw(), offset, range } }
    pub fn whole(&self) -> vk::DescriptorBufferInfo { self.part(0, vk::WHOLE_SIZE) }

    /// Its address on the GPU. It has to be made with SHADER_DEVICE_ADDRESS.
    pub fn address(&self) -> u64 {
        unsafe { self.buffer.gpu.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(self.raw())) }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.at.is_null() {
            unsafe { self.memory.gpu.dev.unmap_memory(self.memory.raw) }
        }
    }
}

pub fn sampler(gpu: &Arc<Gpu>, filter: vk::Filter) -> Option<Sampler> {
    let edge = vk::SamplerAddressMode::CLAMP_TO_EDGE;
    let info = vk::SamplerCreateInfo::default()
        .mag_filter(filter)
        .min_filter(filter)
        .address_mode_u(edge)
        .address_mode_v(edge)
        .address_mode_w(edge);
    Some(Sampler { raw: unsafe { gpu.dev.create_sampler(&info, None) }.ok()?, gpu: gpu.clone() })
}

pub const UNIFORM: vk::DescriptorType = vk::DescriptorType::UNIFORM_BUFFER;
pub const STORAGE_BUFFER: vk::DescriptorType = vk::DescriptorType::STORAGE_BUFFER;
pub const SAMPLER: vk::DescriptorType = vk::DescriptorType::SAMPLER;
/// A texture together with its sampler.
pub const TEXTURE: vk::DescriptorType = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
/// A texture whose sampler is a binding of its own.
pub const SAMPLED: vk::DescriptorType = vk::DescriptorType::SAMPLED_IMAGE;
pub const STORAGE: vk::DescriptorType = vk::DescriptorType::STORAGE_IMAGE;

/// A binding a compute shader has.
pub fn binding(number: u32, kind: vk::DescriptorType) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default().binding(number).descriptor_type(kind).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE)
}

/// The descriptor sets and push constants one or more shaders take.
pub struct Layout {
    raw: PipelineLayout,
    pub sets: Vec<SetLayout>,
}

impl Layout {
    /// `push` is the size of the push constants, or 0.
    pub fn new(gpu: &Arc<Gpu>, sets: &[vk::DescriptorSetLayoutCreateInfo], push: usize) -> Option<Arc<Self>> {
        let set = |info: &vk::DescriptorSetLayoutCreateInfo| Some(SetLayout { raw: unsafe { gpu.dev.create_descriptor_set_layout(info, None) }.ok()?, gpu: gpu.clone() });
        let sets = sets.iter().map(set).collect::<Option<Vec<_>>>()?;
        let raw: Vec<_> = sets.iter().map(|s| s.raw).collect();
        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: push as u32 }];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&raw).push_constant_ranges(&ranges[..usize::from(push > 0)]);
        let raw = PipelineLayout { raw: unsafe { gpu.dev.create_pipeline_layout(&info, None) }.ok()?, gpu: gpu.clone() };
        Some(Arc::new(Self { raw, sets }))
    }
}

/// The name of a shader's entry point, which SPIR-V keeps in an OpEntryPoint instruction.
fn entry_point(code: &[u32]) -> Option<CString> {
    let mut at = 5;
    loop {
        let word = *code.get(at)?;
        let (length, op) = ((word >> 16) as usize, word & 0xffff);
        if op == 15 {
            let name: Vec<u8> = code.get(at + 3..at + length)?.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
            return CString::new(name).ok();
        }
        at += length.max(1);
    }
}

/// One compute shader and what it takes to run it.
pub struct Pass {
    pipeline: Pipeline,
    pub layout: Arc<Layout>,
}

impl Pass {
    pub fn with(gpu: &Arc<Gpu>, file: &Path, layout: &Arc<Layout>) -> Option<Self> {
        let code = ash::util::read_spv(&mut std::fs::File::open(file).ok()?).ok()?;
        let name = entry_point(&code)?;
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        let shader = Shader { raw: unsafe { gpu.dev.create_shader_module(&info, None) }.ok()?, gpu: gpu.clone() };
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader.raw).name(&name);
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout.raw.raw);
        let made = unsafe { gpu.dev.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        Some(Self { pipeline: Pipeline { raw: *made.ok()?.first()?, gpu: gpu.clone() }, layout: layout.clone() })
    }

    /// `bindings` are the shader's bindings 0, 1, 2 and so on.
    pub fn new(gpu: &Arc<Gpu>, file: &Path, bindings: &[vk::DescriptorType], push: usize) -> Option<Self> {
        let bindings: Vec<_> = (0..).zip(bindings).map(|(i, kind)| binding(i, *kind)).collect();
        let layout = Layout::new(gpu, &[vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings)], push)?;
        Self::with(gpu, file, &layout)
    }

    /// The layout of its only descriptor set.
    pub fn set(&self) -> vk::DescriptorSetLayout { self.layout.sets[0].raw }
}

/// Descriptor sets, `layouts` in order, from a pool that holds exactly `sizes`.
pub fn descriptor_sets(gpu: &Arc<Gpu>, max: u32, sizes: &[(vk::DescriptorType, u32)], layouts: &[vk::DescriptorSetLayout]) -> Option<(DescriptorPool, Vec<vk::DescriptorSet>)> {
    let sizes: Vec<_> = sizes.iter().map(|(ty, n)| vk::DescriptorPoolSize { ty: *ty, descriptor_count: *n }).collect();
    let info = vk::DescriptorPoolCreateInfo::default().max_sets(max).pool_sizes(&sizes);
    let pool = DescriptorPool { raw: unsafe { gpu.dev.create_descriptor_pool(&info, None) }.ok()?, gpu: gpu.clone() };
    let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool.raw).set_layouts(layouts);
    let sets = unsafe { gpu.dev.allocate_descriptor_sets(&info) }.ok()?;
    Some((pool, sets))
}

/// What one binding of a descriptor set points at.
#[derive(Clone, Copy)]
pub enum Bind {
    Uniform(vk::DescriptorBufferInfo),
    Buffer(vk::DescriptorBufferInfo),
    /// One of the game's textures, or one of ours in the same layout.
    Texture(vk::Sampler, vk::ImageView),
    Sampled(vk::ImageView),
    /// One of ours that shaders also write to.
    SampledGeneral(vk::ImageView),
    Storage(vk::ImageView),
}

/// Fills in descriptors: a set, a binding, which of the binding's descriptors, and what goes there.
pub fn bind_at(gpu: &Gpu, writes: &[(vk::DescriptorSet, u32, u32, Bind)]) {
    let (readable, general) = (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
    let image = |sampler, image_view, image_layout| vk::DescriptorImageInfo { sampler, image_view, image_layout };
    let none = vk::Sampler::null();
    let what: Vec<_> = writes
        .iter()
        .map(|(.., b)| match *b {
            Bind::Uniform(part) => (UNIFORM, [part], [Default::default()]),
            Bind::Buffer(part) => (STORAGE_BUFFER, [part], [Default::default()]),
            Bind::Texture(sampler, view) => (TEXTURE, [Default::default()], [image(sampler, view, readable)]),
            Bind::Sampled(view) => (SAMPLED, [Default::default()], [image(none, view, readable)]),
            Bind::SampledGeneral(view) => (SAMPLED, [Default::default()], [image(none, view, general)]),
            Bind::Storage(view) => (STORAGE, [Default::default()], [image(none, view, general)]),
        })
        .collect();
    let writes: Vec<_> = writes
        .iter()
        .zip(&what)
        .map(|((set, binding, element, _), (kind, buffer, image))| {
            let w = vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(*binding).dst_array_element(*element).descriptor_type(*kind);
            if matches!(*kind, UNIFORM | STORAGE_BUFFER) { w.buffer_info(buffer) } else { w.image_info(image) }
        })
        .collect();
    unsafe { gpu.dev.update_descriptor_sets(&writes, &[]) }
}

pub fn bind(gpu: &Gpu, writes: &[(vk::DescriptorSet, u32, Bind)]) {
    let writes: Vec<_> = writes.iter().map(|(set, binding, what)| (*set, *binding, 0, *what)).collect();
    bind_at(gpu, &writes);
}

/// Views of the game's images, made once and kept.
#[derive(Default)]
pub struct Views(Vec<(vk::Image, vk::Format, vk::ImageAspectFlags, View)>);

impl Views {
    const MOST: usize = 64;

    pub fn get(&mut self, gpu: &Arc<Gpu>, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<vk::ImageView> {
        if let Some((.., v)) = self.0.iter().find(|(i, f, a, _)| (*i, *f, *a) == (image, format, aspect)) {
            return Some(v.raw);
        }
        let made = view(gpu, image, format, aspect)?;
        if self.0.len() >= Self::MOST {
            self.0.remove(0);
        }
        let raw = made.raw;
        self.0.push((image, format, aspect, made));
        Some(raw)
    }

    /// The game destroyed an image, and its number may come back for another one.
    pub fn forget(&mut self, gone: &[vk::Image]) { self.0.retain(|(i, ..)| !gone.contains(i)) }
}

const SHADER_ANY: vk::AccessFlags = vk::AccessFlags::from_raw(vk::AccessFlags::SHADER_READ.as_raw() | vk::AccessFlags::SHADER_WRITE.as_raw());

const COPY_ANY: vk::AccessFlags = vk::AccessFlags::from_raw(vk::AccessFlags::TRANSFER_READ.as_raw() | vk::AccessFlags::TRANSFER_WRITE.as_raw());

/// How an image or a buffer is used on one side of a barrier.
#[derive(Clone, Copy)]
pub struct Use {
    pub layout: vk::ImageLayout,
    stage: vk::PipelineStageFlags,
    access: vk::AccessFlags,
}

impl Use {
    const fn new(layout: vk::ImageLayout, stage: vk::PipelineStageFlags, access: vk::AccessFlags) -> Self { Self { layout, stage, access } }

    /// Never used before: what's in it doesn't matter.
    pub const FRESH: Self = Self::new(vk::ImageLayout::UNDEFINED, vk::PipelineStageFlags::TOP_OF_PIPE, vk::AccessFlags::empty());
    /// Read by a shader as a texture.
    pub const READ: Self = Self::new(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_READ);
    /// Written by a shader.
    pub const WRITE: Self = Self::new(vk::ImageLayout::GENERAL, vk::PipelineStageFlags::COMPUTE_SHADER, vk::AccessFlags::SHADER_WRITE);
    /// Read or written by a shader, as our own images are.
    pub const SHADER: Self = Self::new(vk::ImageLayout::GENERAL, vk::PipelineStageFlags::COMPUTE_SHADER, SHADER_ANY);
    /// Cleared or copied into, between passes that read and write it.
    pub const CLEAR: Self = Self::new(vk::ImageLayout::GENERAL, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE);
    pub const COPY_WITHIN: Self = Self::new(vk::ImageLayout::GENERAL, vk::PipelineStageFlags::TRANSFER, COPY_ANY);
    /// Used by a shader or cleared, whichever came last.
    pub const SHADER_OR_CLEAR: Self = Self::new(
        vk::ImageLayout::GENERAL,
        vk::PipelineStageFlags::from_raw(Self::SHADER.stage.as_raw() | Self::CLEAR.stage.as_raw()),
        vk::AccessFlags::from_raw(Self::SHADER.access.as_raw() | Self::CLEAR.access.as_raw()),
    );
    pub const COPY_FROM: Self = Self::new(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
    pub const COPY_TO: Self = Self::new(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE);

    /// The CPU has written it, or is going to read it.
    pub const CPU_WRITE: Self = Self::new(vk::ImageLayout::GENERAL, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_WRITE);
    pub const CPU_READ: Self = Self::new(vk::ImageLayout::GENERAL, vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ);
    pub const CLEAR_OR_CPU: Self = Self::new(
        vk::ImageLayout::GENERAL,
        vk::PipelineStageFlags::from_raw(Self::CLEAR.stage.as_raw() | Self::CPU_READ.stage.as_raw()),
        vk::AccessFlags::from_raw(Self::CLEAR.access.as_raw() | Self::CPU_READ.access.as_raw()),
    );

    /// The game may have written the image, by any means.
    pub fn game_wrote(layout: vk::ImageLayout) -> Self { Self::new(layout, vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE) }
    /// The game may do anything with the image.
    pub fn game(layout: vk::ImageLayout) -> Self { Self::new(layout, vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE) }

    /// The same use, whatever layout an image is in.
    pub const fn in_layout(self, layout: vk::ImageLayout) -> Self { Self { layout, ..self } }

    /// Read by a shader or copied, whichever came last.
    pub fn copied_or_read() -> Self {
        Self::new(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, Self::COPY_FROM.stage | Self::READ.stage, Self::COPY_FROM.access | Self::READ.access)
    }

    /// The same, unless the image has nothing in it yet.
    fn of(self, ready: bool) -> Self { if ready { self } else { Self { layout: vk::ImageLayout::UNDEFINED, ..self } } }
}

/// The game's command buffer, and shorthands for what the upscalers record into it.
pub struct Commands<'a> {
    pub gpu: &'a Gpu,
    pub raw: vk::CommandBuffer,
}

impl Commands<'_> {
    pub fn change(&self, image: vk::Image, from: Use, to: Use) { self.change_aspect(image, vk::ImageAspectFlags::COLOR, from, to) }

    pub fn change_aspect(&self, image: vk::Image, aspect: vk::ImageAspectFlags, from: Use, to: Use) {
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(from.access)
            .dst_access_mask(to.access)
            .old_layout(from.layout)
            .new_layout(to.layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range(aspect));
        unsafe { self.gpu.dev.cmd_pipeline_barrier(self.raw, from.stage, to.stage, vk::DependencyFlags::empty(), &[], &[], &[barrier]) }
    }

    /// Makes everything done so far as `from` finish, and show up, before anything done as `to`.
    pub fn wait(&self, from: Use, to: Use) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(from.access).dst_access_mask(to.access);
        unsafe { self.gpu.dev.cmd_pipeline_barrier(self.raw, from.stage, to.stage, vk::DependencyFlags::empty(), &[barrier], &[], &[]) }
    }

    /// The same, for something that happens outside the GPU: it's done when `event` is set.
    pub fn wait_for(&self, event: vk::Event, from: Use, to: Use) {
        let barrier = vk::MemoryBarrier::default().src_access_mask(from.access).dst_access_mask(to.access);
        unsafe { self.gpu.dev.cmd_wait_events(self.raw, &[event], from.stage, to.stage, &[barrier], &[], &[]) }
    }

    /// Gets our own image ready to be written by the next pass. `last` is how it was used before.
    pub fn write_next(&self, image: &Image, last: Use) { self.change(image.raw(), last.of(image.ready), Use::WRITE) }

    /// Fills our own image with zeros if nothing has been drawn in it, and leaves it readable.
    pub fn clear_if_fresh(&self, image: &mut Image) {
        if image.ready {
            return;
        }
        self.change(image.raw(), Use::FRESH, Use::COPY_TO);
        self.fill_image(image, Use::COPY_TO, 0.0);
        self.change(image.raw(), Use::COPY_TO, Use::READ);
        image.ready = true;
    }

    pub fn fill_image(&self, image: &Image, now: Use, value: f32) {
        let value = vk::ClearColorValue { float32: [value; 4] };
        unsafe { self.gpu.dev.cmd_clear_color_image(self.raw, image.raw(), now.layout, &value, &[COLOR]) }
    }

    pub fn zero(&self, buffer: &Buffer) { unsafe { self.gpu.dev.cmd_fill_buffer(self.raw, buffer.raw(), 0, vk::WHOLE_SIZE, 0) } }

    /// Writes one number into a buffer.
    pub fn fill(&self, buffer: &Buffer, at: u64, value: u32) { unsafe { self.gpu.dev.cmd_fill_buffer(self.raw, buffer.raw(), at, 4, value) } }

    pub fn copy_buffer(&self, from: &Buffer, to: &Buffer) {
        let all = vk::BufferCopy { src_offset: 0, dst_offset: 0, size: from.size };
        unsafe { self.gpu.dev.cmd_copy_buffer(self.raw, from.raw(), to.raw(), &[all]) }
    }

    /// Runs `x` x `y` groups of a pass. With no `sets`, the ones bound before stay.
    pub fn dispatch(&self, pass: &Pass, sets: &[vk::DescriptorSet], push: &[u8], x: u32, y: u32) {
        let (dev, compute, layout) = (&self.gpu.dev, vk::PipelineBindPoint::COMPUTE, pass.layout.raw.raw);
        unsafe {
            dev.cmd_bind_pipeline(self.raw, compute, pass.pipeline.raw);
            if !sets.is_empty() {
                dev.cmd_bind_descriptor_sets(self.raw, compute, layout, 0, sets, &[]);
            }
            if !push.is_empty() {
                dev.cmd_push_constants(self.raw, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.cmd_dispatch(self.raw, x, y, 1);
        }
    }

    /// Runs a pass over `w` x `h` pixels, in groups of 8 x 8.
    pub fn run(&self, pass: &Pass, set: vk::DescriptorSet, push: &[u8], w: u32, h: u32) {
        self.dispatch(pass, &[set], push, w.div_ceil(8), h.div_ceil(8));
    }

    /// Copies one rectangle over another, converting between formats and scaling if their sizes
    /// differ.
    pub fn copy(&self, from: vk::Image, source: Rect, to: vk::Image, to_layout: vk::ImageLayout, target: Rect) {
        let corners = |r: Rect| [vk::Offset3D { x: r.x, y: r.y, z: 0 }, vk::Offset3D { x: r.x + r.w as i32, y: r.y + r.h as i32, z: 1 }];
        let blit = vk::ImageBlit { src_subresource: LAYER, src_offsets: corners(source), dst_subresource: LAYER, dst_offsets: corners(target) };
        let same = (source.w, source.h) == (target.w, target.h) || (source.w, source.h) == (1, 1);
        let filter = if same { vk::Filter::NEAREST } else { vk::Filter::LINEAR };
        unsafe { self.gpu.dev.cmd_blit_image(self.raw, from, Use::COPY_FROM.layout, to, to_layout, &[blit], filter) }
    }

    /// Copies one pixel to another in the same image, which has to be in the general layout.
    /// Copies a part of an image to the same place in another of the same format.
    pub fn copy_exactly(&self, from: vk::Image, to: vk::Image, area: Rect) {
        let part = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let at = vk::Offset3D { x: area.x, y: area.y, z: 0 };
        let copy = vk::ImageCopy { src_subresource: part, src_offset: at, dst_subresource: part, dst_offset: at, extent: vk::Extent3D { width: area.w, height: area.h, depth: 1 } };
        unsafe { self.gpu.dev.cmd_copy_image(self.raw, from, Use::COPY_FROM.layout, to, Use::COPY_TO.layout, &[copy]) }
    }

    pub fn copy_pixel(&self, image: &Image, from: i32, to: i32) {
        let at = |x| vk::Offset3D { x, y: 0, z: 0 };
        let copy = vk::ImageCopy { src_subresource: LAYER, src_offset: at(from), dst_subresource: LAYER, dst_offset: at(to), extent: vk::Extent3D { width: 1, height: 1, depth: 1 } };
        let general = vk::ImageLayout::GENERAL;
        unsafe { self.gpu.dev.cmd_copy_image(self.raw, image.raw(), general, image.raw(), general, &[copy]) }
    }
}

const LAYER: vk::ImageSubresourceLayers = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };

/// A part of an image.
#[derive(Clone, Copy)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

impl Rect {
    /// The top left `w` x `h` pixels.
    pub fn of(w: u32, h: u32) -> Self { Self { x: 0, y: 0, w, h } }
}

/// A plain struct as bytes, for push constants. Only for `repr(C)` structs without padding.
pub fn bytes<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(value).cast(), size_of::<T>()) }
}

/// Measures how long the GPU spends on each frame, without ever waiting for it: a frame's time is
/// read when its slot comes round again.
pub struct Timer {
    pool: Option<QueryPool>,
    /// What was measured in each slot, and hasn't been read.
    pending: [Pending; SLOTS],
    next: usize,
    /// The slot in use.
    now: usize,
    pub last_us: u32,
}

#[derive(Clone, Copy, Default, PartialEq)]
enum Pending {
    #[default]
    Nothing,
    Frame,
    /// With a pause in it that doesn't count.
    Paused,
}

impl Timer {
    /// The start, the end, and the start and end of a pause.
    const PER_SLOT: u32 = 4;

    pub fn new(gpu: &Arc<Gpu>) -> Self {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(SLOTS as u32 * Self::PER_SLOT);
        let pool = gpu.tick_ns.and_then(|_| unsafe { gpu.dev.create_query_pool(&info, None) }.ok());
        Self { pool: pool.map(|raw| QueryPool { raw, gpu: gpu.clone() }), pending: Default::default(), next: 0, now: 0, last_us: 0 }
    }

    pub fn begin(&mut self, cmd: &Commands) {
        let (Some(pool), Some(tick)) = (&self.pool, cmd.gpu.tick_ns) else { return };
        self.now = self.next;
        self.next = (self.now + 1) % SLOTS;
        let first = self.now as u32 * Self::PER_SLOT;
        let pending = std::mem::take(&mut self.pending[self.now]);
        let mut at = [0u64; 4];
        let count = match pending {
            Pending::Nothing => 0,
            Pending::Frame => 2,
            Pending::Paused => 4,
        };
        if count > 0 && unsafe { cmd.gpu.dev.get_query_pool_results(pool.raw, first, &mut at[..count], vk::QueryResultFlags::TYPE_64) }.is_ok() {
            let us = (at[1].saturating_sub(at[0]).saturating_sub(at[3].saturating_sub(at[2]))) as f64 * f64::from(tick) * 1e-3;
            // more than that, and the handheld was asleep
            if us < 10_000_000.0 {
                self.last_us = (us + 0.5) as u32;
            }
        }
        unsafe { cmd.gpu.dev.cmd_reset_query_pool(cmd.raw, pool.raw, first, Self::PER_SLOT) };
        self.stamp(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, 0);
    }

    pub fn end(&mut self, cmd: &Commands) {
        self.stamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, 1);
        if self.pending[self.now] == Pending::Nothing {
            self.pending[self.now] = Pending::Frame;
        }
    }

    /// Stops counting while the GPU waits for something else.
    pub fn pause(&mut self, cmd: &Commands) { self.stamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, 2) }

    pub fn resume(&mut self, cmd: &Commands) {
        self.stamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, 3);
        self.pending[self.now] = Pending::Paused;
    }

    fn stamp(&self, cmd: &Commands, stage: vk::PipelineStageFlags, which: u32) {
        if let Some(pool) = &self.pool {
            unsafe { cmd.gpu.dev.cmd_write_timestamp(cmd.raw, stage, pool.raw, self.now as u32 * Self::PER_SLOT + which) }
        }
    }
}
