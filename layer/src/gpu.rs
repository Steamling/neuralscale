//! The part of Vulkan the upscalers share. Everything created here cleans up after itself, so an
//! upscaler that fails halfway through setting up leaves nothing behind.

use ash::vk;
use std::path::Path;
use std::sync::Arc;

pub struct Gpu {
    pub dev: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// Nanoseconds per timestamp tick, if the queue can take timestamps.
    tick_ns: Option<f32>,
}

impl Gpu {
    pub fn new(dev: ash::Device, memory: vk::PhysicalDeviceMemoryProperties, tick_ns: Option<f32>) -> Arc<Self> {
        Arc::new(Self { dev, memory, tick_ns: tick_ns.filter(|t| *t > 0.0) })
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
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(need.size)
            .memory_type_index(self.memory_type(need.memory_type_bits, wanted)?);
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
}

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
}

/// A small uniform buffer the CPU writes each frame. It holds one `T`.
pub struct Uniform<T: Copy> {
    buffer: RawBuffer,
    memory: Memory,
    at: *mut T,
}

// The pointer is to GPU memory this struct owns; nothing else has it.
unsafe impl<T: Copy + Send> Send for Uniform<T> {}

impl<T: Copy> Uniform<T> {
    pub fn new(gpu: &Arc<Gpu>) -> Option<Self> {
        let info = vk::BufferCreateInfo::default().size(size_of::<T>() as u64).usage(vk::BufferUsageFlags::UNIFORM_BUFFER);
        let buffer = RawBuffer { raw: unsafe { gpu.dev.create_buffer(&info, None) }.ok()?, gpu: gpu.clone() };
        let need = unsafe { gpu.dev.get_buffer_memory_requirements(buffer.raw) };
        let memory = gpu.allocate(need, vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
        let at = unsafe {
            gpu.dev.bind_buffer_memory(buffer.raw, memory.raw, 0).ok()?;
            gpu.dev.map_memory(memory.raw, 0, info.size, vk::MemoryMapFlags::empty()).ok()?
        };
        Some(Self { buffer, memory, at: at.cast() })
    }

    pub fn write(&mut self, value: T) {
        // Mapped memory is aligned to at least 64 bytes, and `T` fits: the buffer was made for it.
        unsafe { self.at.write_volatile(value) }
    }

    pub fn info(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo { buffer: self.buffer.raw, offset: 0, range: size_of::<T>() as u64 }
    }
}

impl<T: Copy> Drop for Uniform<T> {
    fn drop(&mut self) {
        unsafe { self.memory.gpu.dev.unmap_memory(self.memory.raw) }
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

fn shader(gpu: &Arc<Gpu>, file: &Path) -> Option<Shader> {
    let code = ash::util::read_spv(&mut std::fs::File::open(file).ok()?).ok()?;
    let info = vk::ShaderModuleCreateInfo::default().code(&code);
    Some(Shader { raw: unsafe { gpu.dev.create_shader_module(&info, None) }.ok()?, gpu: gpu.clone() })
}

pub const UNIFORM: vk::DescriptorType = vk::DescriptorType::UNIFORM_BUFFER;
pub const TEXTURE: vk::DescriptorType = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
pub const STORAGE: vk::DescriptorType = vk::DescriptorType::STORAGE_IMAGE;

/// One compute shader and what it takes to run it.
pub struct Pass {
    pipeline: Pipeline,
    layout: PipelineLayout,
    pub sets: SetLayout,
}

impl Pass {
    /// `bindings` are the shader's bindings 0, 1, 2 and so on; `push` is the size of its push
    /// constants, or 0.
    pub fn new(gpu: &Arc<Gpu>, file: &Path, bindings: &[vk::DescriptorType], push: usize) -> Option<Self> {
        let shader = shader(gpu, file)?;
        let bindings: Vec<_> = (0..)
            .zip(bindings)
            .map(|(i, t)| vk::DescriptorSetLayoutBinding::default().binding(i).descriptor_type(*t).descriptor_count(1).stage_flags(vk::ShaderStageFlags::COMPUTE))
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let sets = SetLayout { raw: unsafe { gpu.dev.create_descriptor_set_layout(&info, None) }.ok()?, gpu: gpu.clone() };

        let ranges = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: push as u32 }];
        let layouts = [sets.raw];
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts).push_constant_ranges(&ranges[..usize::from(push > 0)]);
        let layout = PipelineLayout { raw: unsafe { gpu.dev.create_pipeline_layout(&info, None) }.ok()?, gpu: gpu.clone() };

        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(shader.raw).name(c"main");
        let info = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout.raw);
        let made = unsafe { gpu.dev.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        Some(Self { pipeline: Pipeline { raw: *made.ok()?.first()?, gpu: gpu.clone() }, layout, sets })
    }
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
pub enum Bind {
    Uniform(vk::DescriptorBufferInfo),
    Texture(vk::Sampler, vk::ImageView),
    Storage(vk::ImageView),
}

pub fn bind(gpu: &Gpu, writes: &[(vk::DescriptorSet, u32, Bind)]) {
    let info = |sampler, image_view, image_layout| vk::DescriptorImageInfo { sampler, image_view, image_layout };
    let what: Vec<_> = writes
        .iter()
        .map(|(_, _, b)| match b {
            Bind::Uniform(u) => (UNIFORM, [*u], [vk::DescriptorImageInfo::default()]),
            Bind::Texture(s, v) => (TEXTURE, [Default::default()], [info(*s, *v, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)]),
            Bind::Storage(v) => (STORAGE, [Default::default()], [info(vk::Sampler::null(), *v, vk::ImageLayout::GENERAL)]),
        })
        .collect();
    let writes: Vec<_> = writes
        .iter()
        .zip(&what)
        .map(|((set, binding, _), (ty, buffer, image))| {
            let w = vk::WriteDescriptorSet::default().dst_set(*set).dst_binding(*binding).descriptor_type(*ty);
            if *ty == UNIFORM { w.buffer_info(buffer) } else { w.image_info(image) }
        })
        .collect();
    unsafe { gpu.dev.update_descriptor_sets(&writes, &[]) }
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
}

/// How an image is used on one side of a barrier.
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
    pub const COPY_FROM: Self = Self::new(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_READ);
    pub const COPY_TO: Self = Self::new(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE);

    /// The game may have written the image, by any means.
    pub fn game_wrote(layout: vk::ImageLayout) -> Self { Self::new(layout, vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_WRITE) }
    /// The game may do anything with the image.
    pub fn game(layout: vk::ImageLayout) -> Self { Self::new(layout, vk::PipelineStageFlags::ALL_COMMANDS, vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE) }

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

    /// Gets our own image ready to be written by the next pass. `last` is how it was used before.
    pub fn write_next(&self, image: &Image, last: Use) { self.change(image.raw(), last.of(image.ready), Use::WRITE) }

    /// Fills our own image with zeros if nothing has been drawn in it, and leaves it readable.
    pub fn clear_if_fresh(&self, image: &mut Image) {
        if image.ready {
            return;
        }
        self.change(image.raw(), Use::FRESH, Use::COPY_TO);
        let zero = vk::ClearColorValue { float32: [0.0; 4] };
        unsafe { self.gpu.dev.cmd_clear_color_image(self.raw, image.raw(), Use::COPY_TO.layout, &zero, &[COLOR]) }
        self.change(image.raw(), Use::COPY_TO, Use::READ);
        image.ready = true;
    }

    /// Runs a pass over `w` x `h` pixels, in groups of 8 x 8.
    pub fn run(&self, pass: &Pass, set: vk::DescriptorSet, push: &[u8], w: u32, h: u32) {
        let (dev, compute) = (&self.gpu.dev, vk::PipelineBindPoint::COMPUTE);
        unsafe {
            dev.cmd_bind_pipeline(self.raw, compute, pass.pipeline.raw);
            dev.cmd_bind_descriptor_sets(self.raw, compute, pass.layout.raw, 0, &[set], &[]);
            if !push.is_empty() {
                dev.cmd_push_constants(self.raw, pass.layout.raw, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            dev.cmd_dispatch(self.raw, w.div_ceil(8), h.div_ceil(8), 1);
        }
    }

    /// Copies `w` x `h` pixels to `x`, `y` in `to`, converting between formats.
    pub fn copy(&self, from: vk::Image, to: vk::Image, x: i32, y: i32, w: u32, h: u32) {
        let layer = vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let at = |x, y, z| vk::Offset3D { x, y, z };
        let (w, h) = (w as i32, h as i32);
        let blit = vk::ImageBlit { src_subresource: layer, src_offsets: [at(0, 0, 0), at(w, h, 1)], dst_subresource: layer, dst_offsets: [at(x, y, 0), at(x + w, y + h, 1)] };
        unsafe { self.gpu.dev.cmd_blit_image(self.raw, from, Use::COPY_FROM.layout, to, Use::COPY_TO.layout, &[blit], vk::Filter::NEAREST) }
    }
}

/// A plain struct as bytes, for push constants. Only for `repr(C)` structs without padding.
pub fn bytes<T: Copy>(value: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts(std::ptr::from_ref(value).cast(), size_of::<T>()) }
}

/// Measures how long the GPU spends on each frame, without ever waiting for it: a frame's time is
/// read when its slot comes round again.
pub struct Timer {
    pool: Option<QueryPool>,
    pending: [bool; Self::SLOTS],
    next: usize,
    pub last_us: u32,
}

impl Timer {
    const SLOTS: usize = 4;
    const PER_SLOT: u32 = 4;

    pub fn new(gpu: &Arc<Gpu>) -> Self {
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(Self::SLOTS as u32 * Self::PER_SLOT);
        let pool = gpu.tick_ns.and_then(|_| unsafe { gpu.dev.create_query_pool(&info, None) }.ok());
        Self { pool: pool.map(|raw| QueryPool { raw, gpu: gpu.clone() }), pending: [false; Self::SLOTS], next: 0, last_us: 0 }
    }

    pub fn begin(&mut self, cmd: &Commands) -> usize {
        let slot = self.next;
        let (Some(pool), Some(tick)) = (&self.pool, cmd.gpu.tick_ns) else { return slot };
        self.next = (slot + 1) % Self::SLOTS;
        let first = slot as u32 * Self::PER_SLOT;
        if std::mem::take(&mut self.pending[slot]) {
            let mut at = [0u64; 2];
            let read = unsafe { cmd.gpu.dev.get_query_pool_results(pool.raw, first, &mut at, vk::QueryResultFlags::TYPE_64) };
            if read.is_ok() && at[1] >= at[0] {
                let us = (at[1] - at[0]) as f64 * f64::from(tick) * 1e-3;
                if us < 500_000.0 {
                    self.last_us = (us + 0.5) as u32;
                }
            }
        }
        unsafe {
            cmd.gpu.dev.cmd_reset_query_pool(cmd.raw, pool.raw, first, Self::PER_SLOT);
            cmd.gpu.dev.cmd_write_timestamp(cmd.raw, vk::PipelineStageFlags::TOP_OF_PIPE, pool.raw, first);
        }
        slot
    }

    pub fn end(&mut self, cmd: &Commands, slot: usize) {
        let Some(pool) = &self.pool else { return };
        unsafe { cmd.gpu.dev.cmd_write_timestamp(cmd.raw, vk::PipelineStageFlags::BOTTOM_OF_PIPE, pool.raw, slot as u32 * Self::PER_SLOT + 1) }
        self.pending[slot] = true;
    }
}
