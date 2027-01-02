//! The part of Vulkan the upscalers share. Everything created here cleans up after itself, so an
//! upscaler that fails halfway through setting up leaves nothing behind.

use ash::vk;
use std::collections::VecDeque;
use std::ffi::CString;
use std::path::Path;
use std::sync::atomic::AtomicU32;
use std::sync::Arc;

/// What some of the upscalers need from the driver.
#[derive(Clone, Copy, Default, Debug)]
pub struct Has {
    /// 16-bit floats, integer dot products and 2x2 quads in compute shaders.
    pub f16: bool,
    pub dot: bool,
    pub quads: bool,
    /// Drawing straight into an image, without a render pass set up beforehand, on every queue the
    /// game has.
    pub draw: bool,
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

    fn allocate(self: &Arc<Self>, need: vk::MemoryRequirements, wanted: vk::MemoryPropertyFlags) -> Option<Memory> {
        let info = vk::MemoryAllocateInfo::default().allocation_size(need.size).memory_type_index(self.memory_type(need.memory_type_bits, wanted)?);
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
/// may still be reading the last ones. Games have three at most, and some upscale two pictures in
/// each, for a split screen or a scope. It has to be even, since every second frame uses the other
/// one of two images.
pub const SLOTS: usize = 6;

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
        let memory = gpu.allocate(need, vk::MemoryPropertyFlags::DEVICE_LOCAL)?;
        unsafe { gpu.dev.bind_image_memory(image.raw, memory.raw, 0) }.ok()?;
        Some(Self { view: view(gpu, image.raw, format, vk::ImageAspectFlags::COLOR)?, image, _memory: memory, w, h, ready: false })
    }

    pub fn raw(&self) -> vk::Image { self.image.raw }
    pub fn view(&self) -> vk::ImageView { self.view.raw }
    pub fn size(&self) -> (u32, u32) { (self.w, self.h) }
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
        let memory = gpu.allocate(need, wanted)?;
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

/// The descriptor set and push constants one or more shaders take.
pub struct Layout {
    raw: PipelineLayout,
    pub set: SetLayout,
}

impl Layout {
    /// `push` is the size of the push constants, or 0.
    pub fn new(gpu: &Arc<Gpu>, bindings: &[vk::DescriptorSetLayoutBinding], push: usize) -> Option<Arc<Self>> {
        Self::for_stages(gpu, vk::ShaderStageFlags::COMPUTE, bindings, push)
    }

    fn for_stages(gpu: &Arc<Gpu>, stages: vk::ShaderStageFlags, bindings: &[vk::DescriptorSetLayoutBinding], push: usize) -> Option<Arc<Self>> {
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
        let set = SetLayout { raw: unsafe { gpu.dev.create_descriptor_set_layout(&info, None) }.ok()?, gpu: gpu.clone() };
        let raw = [set.raw];
        let ranges = [vk::PushConstantRange { stage_flags: stages, offset: 0, size: push as u32 }];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&raw).push_constant_ranges(&ranges[..usize::from(push > 0)]);
        let raw = PipelineLayout { raw: unsafe { gpu.dev.create_pipeline_layout(&info, None) }.ok()?, gpu: gpu.clone() };
        Some(Arc::new(Self { raw, set }))
    }
}

/// What SPIR-V says about a shader.
#[derive(Debug, PartialEq)]
struct About {
    /// The name of its entry point.
    name: CString,
    /// How many pixels wide and high a compute shader's groups are.
    group: (u32, u32),
}

impl About {
    fn read(code: &[u32]) -> Option<Self> {
        const ENTRY_POINT: u32 = 15;
        const EXECUTION_MODE: u32 = 16;
        const FUNCTION: u32 = 54;
        const LOCAL_SIZE: u32 = 17;
        let (mut name, mut group, mut at) = (None, (1, 1), 5);
        while let Some(word) = code.get(at) {
            let (length, op) = ((word >> 16) as usize, word & 0xffff);
            let rest = code.get(at + 1..at + length)?;
            match (op, rest) {
                (ENTRY_POINT, [_, _, text @ ..]) => name = CString::new(text.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect::<Vec<_>>()).ok(),
                (EXECUTION_MODE, [_, LOCAL_SIZE, w, h, _]) => group = (*w, *h),
                // all of this comes before the code
                (FUNCTION, _) => break,
                _ => {}
            }
            at += length;
        }
        Some(Self { name: name?, group })
    }
}

/// A shader from a file.
fn shader(gpu: &Arc<Gpu>, file: &Path) -> Option<(Shader, About)> {
    let code = ash::util::read_spv(&mut std::fs::File::open(file).ok()?).ok()?;
    let info = vk::ShaderModuleCreateInfo::default().code(&code);
    Some((Shader { raw: unsafe { gpu.dev.create_shader_module(&info, None) }.ok()?, gpu: gpu.clone() }, About::read(&code)?))
}

/// One compute shader and what it takes to run it.
pub struct Pass {
    pipeline: Pipeline,
    pub layout: Arc<Layout>,
    group: (u32, u32),
}

impl Pass {
    pub fn with(gpu: &Arc<Gpu>, file: &Path, layout: &Arc<Layout>) -> Option<Self> {
        let (shader, About { name, group }) = shader(gpu, file)?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader.raw).name(&name);
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout.raw.raw);
        let made = unsafe { gpu.dev.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        Some(Self { pipeline: Pipeline { raw: *made.ok()?.first()?, gpu: gpu.clone() }, layout: layout.clone(), group })
    }

    /// `bindings` are the shader's bindings 0, 1, 2 and so on.
    pub fn new(gpu: &Arc<Gpu>, file: &Path, bindings: &[vk::DescriptorType], push: usize) -> Option<Self> {
        let bindings: Vec<_> = (0..).zip(bindings).map(|(i, kind)| binding(i, *kind)).collect();
        let layout = Layout::new(gpu, &bindings, push)?;
        Self::with(gpu, file, &layout)
    }

    /// The layout of its descriptor set.
    pub fn set(&self) -> vk::DescriptorSetLayout { self.layout.set.raw }
}

/// What a drawing's shaders read, and where.
const DRAWS: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(vk::ShaderStageFlags::VERTEX.as_raw() | vk::ShaderStageFlags::FRAGMENT.as_raw());

/// Fills a picture by drawing over all of it, with one shader for the whole and one for each pixel.
pub struct Drawing {
    pipeline: Pipeline,
    layout: Arc<Layout>,
}

impl Drawing {
    /// The bindings it has are textures, 0 to `textures`, and its push constants `push` bytes.
    pub fn new(gpu: &Arc<Gpu>, whole: &Path, pixel: &Path, textures: u32, push: usize, format: vk::Format) -> Option<Self> {
        let bindings: Vec<_> = (0..textures).map(|i| binding(i, TEXTURE).stage_flags(DRAWS)).collect();
        let layout = Layout::for_stages(gpu, DRAWS, &bindings, push)?;
        let (whole, pixel) = (shader(gpu, whole)?, shader(gpu, pixel)?);
        let stage = |(shader, about): &(Shader, About), stage| vk::PipelineShaderStageCreateInfo { stage, module: shader.raw, p_name: about.name.as_ptr(), ..Default::default() };
        let stages = [stage(&whole, vk::ShaderStageFlags::VERTEX), stage(&pixel, vk::ShaderStageFlags::FRAGMENT)];
        let vertices = vk::PipelineVertexInputStateCreateInfo::default();
        let triangles = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let area = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let samples = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let blend = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
        let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&[vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR]);
        let formats = [format];
        let mut into = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertices)
            .input_assembly_state(&triangles)
            .viewport_state(&area)
            .rasterization_state(&raster)
            .multisample_state(&samples)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic)
            .layout(layout.raw.raw)
            .push_next(&mut into);
        let made = unsafe { gpu.dev.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
        Some(Self { pipeline: Pipeline { raw: *made.ok()?.first()?, gpu: gpu.clone() }, layout })
    }

    /// The layout of its descriptor set.
    pub fn set(&self) -> vk::DescriptorSetLayout { self.layout.set.raw }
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

/// Fills in descriptors: a set, a binding, and what goes there.
pub fn bind<const N: usize>(gpu: &Gpu, writes: &[(vk::DescriptorSet, u32, Bind); N]) {
    bind_iter::<N>(gpu, writes.iter().copied());
}

/// Keep the backing storage still until Vulkan has consumed every pointer. Fixed passes
/// need exactly N slots. Variable passes can spill into another update without allocating.
pub fn bind_iter<const N: usize>(gpu: &Gpu, writes: impl Iterator<Item = (vk::DescriptorSet, u32, Bind)>) {
    const { assert!(N > 0) };
    let (readable, general) = (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL);
    let image = |sampler, image_view, image_layout| vk::DescriptorImageInfo { sampler, image_view, image_layout };
    let none = vk::Sampler::null();
    let mut writes = writes.peekable();
    while writes.peek().is_some() {
        let mut buffers = [vk::DescriptorBufferInfo::default(); N];
        let mut images = [vk::DescriptorImageInfo::default(); N];
        let mut batch = [vk::WriteDescriptorSet::default(); N];
        let mut count = 0;
        for ((buffer, image_info), dst) in buffers.iter_mut().zip(&mut images).zip(&mut batch) {
            let Some((set, binding, b)) = writes.next() else { break };
            let (kind, buf, img) = match b {
                Bind::Uniform(part) => (UNIFORM, part, Default::default()),
                Bind::Buffer(part) => (STORAGE_BUFFER, part, Default::default()),
                Bind::Texture(sampler, view) => (TEXTURE, Default::default(), image(sampler, view, readable)),
                Bind::Sampled(view) => (SAMPLED, Default::default(), image(none, view, readable)),
                Bind::SampledGeneral(view) => (SAMPLED, Default::default(), image(none, view, general)),
                Bind::Storage(view) => (STORAGE, Default::default(), image(none, view, general)),
            };
            let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(binding).descriptor_type(kind);
            *dst = if matches!(kind, UNIFORM | STORAGE_BUFFER) {
                *buffer = buf;
                w.buffer_info(std::slice::from_ref(buffer))
            } else {
                *image_info = img;
                w.image_info(std::slice::from_ref(image_info))
            };
            count += 1;
        }
        unsafe { gpu.dev.update_descriptor_sets(&batch[..count], &[]) }
        if count < N { break }
    }
}

/// Views of the game's images, made once and kept.
#[derive(Default)]
pub struct Views {
    kept: Vec<(vk::Image, vk::Format, vk::ImageAspectFlags, View)>,
    /// The ones that had to make room, which the GPU may still be using.
    old: VecDeque<View>,
}

impl Views {
    const MOST: usize = 64;
    /// More than all frames on their way can have between them: a frame has six images at most.
    const OLD: usize = 6 * SLOTS;

    pub fn get(&mut self, gpu: &Arc<Gpu>, image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags) -> Option<vk::ImageView> {
        if let Some((.., v)) = self.kept.iter().find(|(i, f, a, _)| (*i, *f, *a) == (image, format, aspect)) {
            return Some(v.raw);
        }
        let made = view(gpu, image, format, aspect)?;
        if self.kept.len() >= Self::MOST {
            self.old.push_back(self.kept.remove(0).3);
            if self.old.len() > Self::OLD {
                self.old.pop_front();
            }
        }
        let raw = made.raw;
        self.kept.push((image, format, aspect, made));
        Some(raw)
    }

    /// The game destroyed an image, and its number may come back for another one.
    pub fn forget(&mut self, gone: &[vk::Image]) { self.kept.retain(|(i, ..)| !gone.contains(i)) }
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
    /// Read as a texture while drawing.
    pub const LOOK: Self = Self::new(
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::from_raw(vk::PipelineStageFlags::VERTEX_SHADER.as_raw() | vk::PipelineStageFlags::FRAGMENT_SHADER.as_raw()),
        vk::AccessFlags::SHADER_READ,
    );
    /// Either of the two.
    pub const LOOK_OR_READ: Self = Self::new(
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        vk::PipelineStageFlags::from_raw(Self::LOOK.stage.as_raw() | Self::READ.stage.as_raw()),
        vk::AccessFlags::SHADER_READ,
    );
    /// Drawn into.
    pub const DRAW: Self = Self::new(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags::COLOR_ATTACHMENT_WRITE);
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

    /// The same, unless the image has nothing in it yet.
    pub fn of(self, ready: bool) -> Self { if ready { self } else { Self { layout: vk::ImageLayout::UNDEFINED, ..self } } }
}

/// The game's command buffer, and shorthands for what the upscalers record into it.
pub struct Commands<'a> {
    pub gpu: &'a Gpu,
    pub raw: vk::CommandBuffer,
}

impl Commands<'_> {
    pub fn change(&self, image: vk::Image, from: Use, to: Use) {
        self.transitions(from, to, &[Self::barrier(image, vk::ImageAspectFlags::COLOR, from, to)]);
    }

    pub fn barrier(image: vk::Image, aspect: vk::ImageAspectFlags, from: Use, to: Use) -> vk::ImageMemoryBarrier<'static> {
        vk::ImageMemoryBarrier::default()
            .src_access_mask(from.access)
            .dst_access_mask(to.access)
            .old_layout(from.layout)
            .new_layout(to.layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(range(aspect))
    }

    /// Independent layout transitions between the same two pipeline stages.
    pub fn transitions(&self, from: Use, to: Use, barriers: &[vk::ImageMemoryBarrier]) {
        if barriers.is_empty() { return }
        unsafe { self.gpu.dev.cmd_pipeline_barrier(self.raw, from.stage, to.stage, vk::DependencyFlags::empty(), &[], &[], barriers) }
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

    /// Gets our own image ready to be drawn into. `last` is how it was used before.
    pub fn draw_next(&self, image: &Image, last: Use) { self.change(image.raw(), last.of(image.ready), Use::DRAW) }

    /// Gets our own image ready to be written by the next pass. `last` is how it was used before.
    pub fn write_next(&self, image: &Image, last: Use) { self.change(image.raw(), last.of(image.ready), Use::WRITE) }

    /// Fills our own image with zeros if nothing has been drawn in it, and leaves it ready for `then`.
    pub fn clear_if_fresh(&self, image: &mut Image, then: Use) {
        if image.ready {
            return;
        }
        self.change(image.raw(), Use::FRESH, Use::COPY_TO);
        self.fill_image(image, Use::COPY_TO, 0.0);
        self.change(image.raw(), Use::COPY_TO, then);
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

    /// Runs `x` x `y` groups of a pass.
    pub fn dispatch(&self, pass: &Pass, set: vk::DescriptorSet, push: &[u8], x: u32, y: u32) {
        let (dev, compute, layout) = (&self.gpu.dev, vk::PipelineBindPoint::COMPUTE, pass.layout.raw.raw);
        unsafe {
            dev.cmd_bind_pipeline(self.raw, compute, pass.pipeline.raw);
            dev.cmd_bind_descriptor_sets(self.raw, compute, layout, 0, &[set], &[]);
            if !push.is_empty() {
                dev.cmd_push_constants(self.raw, layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.cmd_dispatch(self.raw, x, y, 1);
        }
    }

    /// Runs a pass over `w` x `h` pixels.
    pub fn run(&self, pass: &Pass, set: vk::DescriptorSet, push: &[u8], w: u32, h: u32) {
        self.dispatch(pass, set, push, w.div_ceil(pass.group.0), h.div_ceil(pass.group.1));
    }

    /// Draws over a part of an image, which has to be ready for that (`Use::DRAW`).
    pub fn draw(&self, drawing: &Drawing, set: vk::DescriptorSet, push: &[u8], into: vk::ImageView, part: Rect) {
        let (dev, graphics, layout) = (&self.gpu.dev, vk::PipelineBindPoint::GRAPHICS, drawing.layout.raw.raw);
        let area = vk::Rect2D { offset: vk::Offset2D { x: part.x, y: part.y }, extent: vk::Extent2D { width: part.w, height: part.h } };
        let view = vk::Viewport { x: part.x as f32, y: part.y as f32, width: part.w as f32, height: part.h as f32, min_depth: 0.0, max_depth: 1.0 };
        // all of it is drawn over, so what was there needn't be fetched
        let target = [vk::RenderingAttachmentInfo::default()
            .image_view(into)
            .image_layout(Use::DRAW.layout)
            .load_op(vk::AttachmentLoadOp::DONT_CARE)
            .store_op(vk::AttachmentStoreOp::STORE)];
        let info = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&target);
        unsafe {
            dev.cmd_begin_rendering(self.raw, &info);
            dev.cmd_bind_pipeline(self.raw, graphics, drawing.pipeline.raw);
            dev.cmd_set_viewport(self.raw, 0, &[view]);
            dev.cmd_set_scissor(self.raw, 0, &[area]);
            dev.cmd_bind_descriptor_sets(self.raw, graphics, layout, 0, &[set], &[]);
            dev.cmd_push_constants(self.raw, layout, DRAWS, 0, push);
            dev.cmd_draw(self.raw, 3, 1, 0, 0);
            dev.cmd_end_rendering(self.raw);
        }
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

    /// Copies a part of an image to the same place in another of the same format.
    pub fn copy_exactly(&self, from: vk::Image, to: vk::Image, area: Rect) {
        let part = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let at = vk::Offset3D { x: area.x, y: area.y, z: 0 };
        let copy = vk::ImageCopy { src_subresource: part, src_offset: at, dst_subresource: part, dst_offset: at, extent: vk::Extent3D { width: area.w, height: area.h, depth: 1 } };
        unsafe { self.gpu.dev.cmd_copy_image(self.raw, from, Use::COPY_FROM.layout, to, Use::COPY_TO.layout, &[copy]) }
    }

    /// Copies one pixel to another in the same image, which has to be in the general layout.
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
        // the game's own drawing may still be going on, which isn't ours to count
        self.stamp(cmd, 0);
    }

    pub fn end(&mut self, cmd: &Commands) {
        self.stamp(cmd, 1);
        if self.pending[self.now] == Pending::Nothing {
            self.pending[self.now] = Pending::Frame;
        }
    }

    /// Stops counting while the GPU waits for something else.
    pub fn pause(&mut self, cmd: &Commands) { self.stamp(cmd, 2) }

    pub fn resume(&mut self, cmd: &Commands) {
        self.stamp(cmd, 3);
        self.pending[self.now] = Pending::Paused;
    }

    /// Notes the time when everything up to here is done.
    fn stamp(&self, cmd: &Commands, which: u32) {
        if let Some(pool) = &self.pool {
            unsafe { cmd.gpu.dev.cmd_write_timestamp(cmd.raw, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool.raw, self.now as u32 * Self::PER_SLOT + which) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knows_our_shaders() {
        let about = |file: &str| {
            let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../assets").join(file);
            About::read(&ash::util::read_spv(&mut std::fs::File::open(path).unwrap()).unwrap()).unwrap()
        };
        assert_eq!(about("fsr3_prepare.spv"), About { name: c"main".into(), group: (8, 8) });
        assert_eq!(about("fsr3_accumulate.spv").group, (16, 8));
        assert_eq!(about("steamling_build.spv").name.as_c_str(), c"main");
        assert_eq!(About::read(&[0x0723_0203, 0, 0, 0, 0, 9 << 16 | 15]), None);
    }
}
