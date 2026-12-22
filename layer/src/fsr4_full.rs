//! FSR 4.1.1 Full: AMD's whole network, twelve blocks in 8-bit integers. Its shaders come from
//! AMD's Direct3D 12 version, so they find everything through two big arrays of descriptors and
//! a pointer to their settings.

use crate::fsr4::{Images, Network, Shot, OUT_H, OUT_W};
use crate::gpu::{self, bind_at, binding, bytes, descriptor_sets, Bind, Buffer, Commands, DescriptorPool, Gpu, Has, Layout, Pass, Sampler, Use, SAMPLED, SAMPLER, STORAGE, STORAGE_BUFFER};
use crate::inputs::Reason;
use crate::say;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

/// Frames that can be on their way at once, each with descriptors and settings of its own.
const SLOTS: usize = 4;
/// The network's working memory.
const SCRATCH: u64 = 20_880_256;

/// 0 measures the exposure and 1 is the prepass. Then come twelve blocks with a small pass around
/// each that fills in the border of what was written, and 27 is the postpass.
const PASSES: usize = 28;
const METER: usize = 0;
const PREPASS: usize = 1;
const POSTPASS: usize = 27;

/// The descriptor sets, by the numbers the shaders know them by. They don't use the first.
const IMAGES: usize = 1;
const BUFFERS: usize = 2;
const SETS: usize = 4;
/// How many descriptors the two arrays have, and the places in them the shaders look at. Prepass,
/// postpass and meter each add the start they're given to numbers of their own.
const ARRAY: u32 = 128;
const PREPASS_IMAGES: u32 = 0;
const POSTPASS_IMAGES: u32 = 51;
const NETWORK_BUFFERS: u32 = 12;
const POSTPASS_BUFFERS: u32 = 63;
const WEIGHTS: u32 = 30;
const METER_IMAGES: u32 = 90;
const METER_COLOR: u32 = 93;

/// How much smaller than the picture each of the network's 17 layers is.
const LAYERS: [u32; 17] = [2, 1, 2, 2, 4, 4, 4, 8, 8, 8, 4, 4, 2, 2, 1, 1, 1];

/// One slot's part of the settings buffer: the settings, the meter's and the layers' sizes.
const STRIDE: usize = 2048;
const METER_AT: usize = 512;
const LAYERS_AT: usize = 1024;

pub struct Full {
    passes: Vec<Pass>,
    _pool: DescriptorPool,
    /// `SETS` for each slot.
    sets: Vec<vk::DescriptorSet>,
    scratch: Buffer,
    _weights: Buffer,
    settings: Buffer,
    /// Where the GPU finds `settings`.
    settings_at: u64,
    _sampler: Sampler,
    slot: usize,
    gpu: Arc<Gpu>,
}

fn is_border(pass: usize) -> bool { pass != METER && pass.is_multiple_of(2) }

/// How many groups of a pass cover its layer.
fn groups(pass: usize) -> (u32, u32) {
    match pass {
        PREPASS => (OUT_W.div_ceil(16), OUT_H.div_ceil(16)),
        POSTPASS => (OUT_W.div_ceil(32), OUT_H.div_ceil(32)),
        _ if is_border(pass) => {
            const SMALLER: [u32; 13] = [2, 2, 2, 4, 4, 4, 8, 8, 8, 4, 4, 2, 2];
            let by = SMALLER[pass / 2 - 1];
            // one pixel on every side
            let (w, h) = (OUT_W / by, OUT_H / by);
            (((w + 2) * 2 + h * 2).div_ceil(32), 1)
        }
        _ => {
            let by = match pass / 2 { 1 | 2 | 12 => 2, 3..=5 | 10 | 11 => 4, _ => 8 };
            ((OUT_W / by).div_ceil(64), OUT_H / by)
        }
    }
}

impl Network for Full {
    const LEAST: (u32, u32) = (320, 180);
    const TAG: &'static str = "411";

    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        let Has { f16, dot, quads, i8, mutable, address } = gpu.has;
        if !(f16 && dot && quads && i8 && mutable && address) {
            say!(WARN, "FSR 4.1 Full needs a newer graphics driver");
            return Err(format!("missing_vk_mut_{}_i8_{}_dot_{}_deriv_{}", u8::from(mutable), u8::from(i8), u8::from(dot), u8::from(quads)).into());
        }
        let assets = assets.join("fsr411_full");
        let weights = std::fs::read(assets.join("initializers.bin")).map_err(|_| "missing_411_full")?;
        let sampler = gpu::sampler(gpu, vk::Filter::LINEAR).ok_or("411_sampler_fail")?;
        let layout = layout(gpu, &sampler).ok_or("411_dsl_fail")?;
        let passes = (0..PASSES).map(|i| Pass::with(gpu, &assets.join(format!("pass-{i:02}.spv")), &layout).ok_or_else(|| format!("411_pipe_{i:02}").into()));
        let passes = passes.collect::<Result<Vec<_>, Reason>>()?;
        Self::build(gpu, &weights, sampler, &layout, passes).ok_or("411_buf_alloc".into()).inspect(|_| say!(INFO, "FSR 4.1 Full is ready"))
    }

    fn run(&mut self, cmd: &Commands, images: &Images, shot: &Shot) -> &'static str {
        let slot = self.slot;
        self.slot = (slot + 1) % SLOTS;
        self.settings.write(slot * STRIDE, bytes(&shot.settings));
        self.settings.write(slot * STRIDE + METER_AT, bytes(&shot.meter));
        self.fill_in(slot, images, shot);

        cmd.wait(Use::SHADER, Use::CLEAR);
        cmd.zero(&self.scratch);
        cmd.wait(Use::CLEAR, Use::SHADER);

        let mut sets = &self.sets[slot * SETS..][..SETS];
        let at = self.settings_at + (slot * STRIDE) as u64;
        let first = if shot.measure { METER } else { PREPASS };
        for pass in first..PASSES {
            if pass != first {
                cmd.wait(Use::WRITE, Use::SHADER);
            }
            let layers = at + LAYERS_AT as u64;
            let push = |numbers: &[u32]| -> Vec<u8> { numbers.iter().flat_map(|n| n.to_le_bytes()).collect() };
            let from = |at: u64, numbers: &[u32]| push(&[&[at as u32, (at >> 32) as u32], numbers].concat());
            let push = match pass {
                METER => from(at + METER_AT as u64, &[METER_IMAGES, METER_COLOR]),
                PREPASS => from(at, &[PREPASS_IMAGES, NETWORK_BUFFERS]),
                POSTPASS => from(at, &[POSTPASS_IMAGES, POSTPASS_BUFFERS]),
                _ if is_border(pass) => from(layers, &[0]),
                // these four have their sizes built in
                7 | 13 | 15 | 17 => push(&[0, NETWORK_BUFFERS]),
                _ => from(layers, &[0, NETWORK_BUFFERS]),
            };
            let (x, y) = if pass == METER { (shot.render.0.div_ceil(64), shot.render.1.div_ceil(64)) } else { groups(pass) };
            cmd.dispatch(&self.passes[pass], std::mem::take(&mut sets), &push, x, y);
        }
        "ok_fsr411_full_gpu"
    }
}

fn layout(gpu: &Arc<Gpu>, sampler: &Sampler) -> Option<Arc<Layout>> {
    type Set<'a> = vk::DescriptorSetLayoutCreateInfo<'a>;
    // The arrays are mostly empty: only the places above are ever filled.
    let partly = [vk::DescriptorBindingFlags::PARTIALLY_BOUND; 2];
    let mut partly_images = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&partly);
    let mut partly_buffers = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&partly[1..]);
    // any of the images can be one to read or one to write
    let either = [SAMPLED, STORAGE];
    let either = [Default::default(), vk::MutableDescriptorTypeListEXT::default().descriptor_types(&either)];
    let mut either = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&either);

    let samplers = [sampler.raw];
    // The shaders leave binding 0 alone.
    let images = [binding(0, STORAGE_BUFFER), binding(1, vk::DescriptorType::MUTABLE_EXT).descriptor_count(ARRAY)];
    let buffers = [binding(0, STORAGE_BUFFER).descriptor_count(ARRAY)];
    let sampler = [binding(0, SAMPLER).immutable_samplers(&samplers)];
    let sets: [Set; SETS] = [
        Set::default(),
        Set::default().bindings(&images).push_next(&mut partly_images).push_next(&mut either),
        Set::default().bindings(&buffers).push_next(&mut partly_buffers),
        Set::default().bindings(&sampler),
    ];
    Layout::new(gpu, &sets, 16)
}

impl Full {
    fn build(gpu: &Arc<Gpu>, weights: &[u8], sampler: Sampler, layout: &Layout, passes: Vec<Pass>) -> Option<Self> {
        type U = vk::BufferUsageFlags;
        let scratch = Buffer::on_gpu(gpu, SCRATCH, U::STORAGE_BUFFER | U::TRANSFER_DST)?;
        let mut on_gpu = Buffer::shared(gpu, weights.len() as u64, U::STORAGE_BUFFER)?;
        on_gpu.write(0, weights);
        let mut settings = Buffer::shared(gpu, (SLOTS * STRIDE) as u64, U::STORAGE_BUFFER | U::SHADER_DEVICE_ADDRESS)?;
        let sizes = LAYERS.map(|by| [OUT_W / by, OUT_H / by, 0, 0]);
        for slot in 0..SLOTS {
            settings.write(slot * STRIDE + LAYERS_AT, bytes(&sizes));
        }
        let layouts: Vec<_> = (0..SLOTS).flat_map(|_| layout.sets.iter().map(|s| s.raw)).collect();
        let array = ARRAY * SLOTS as u32;
        let (pool, sets) = descriptor_sets(gpu, layouts.len() as u32, &[(vk::DescriptorType::MUTABLE_EXT, array), (STORAGE_BUFFER, array + SLOTS as u32), (SAMPLER, SLOTS as u32)], &layouts)?;
        for set in sets.chunks(SETS) {
            let buffer = |at, b: &Buffer| (set[BUFFERS], 0, at, Bind::Buffer(b.whole()));
            bind_at(gpu, &[buffer(NETWORK_BUFFERS - 1, &scratch), buffer(POSTPASS_BUFFERS - 1, &scratch), buffer(WEIGHTS, &on_gpu)]);
        }
        let settings_at = settings.address();
        Some(Self { passes, _pool: pool, sets, scratch, _weights: on_gpu, settings, settings_at, _sampler: sampler, slot: 0, gpu: gpu.clone() })
    }

    fn fill_in(&self, slot: usize, images: &Images, shot: &Shot) {
        let read = |i: &gpu::Image| Bind::SampledGeneral(i.view());
        let write = |i: &gpu::Image| Bind::Storage(i.view());
        let places = [
            (3, write(&images.moved)),
            (12, read(&images.history)),
            (13, Bind::Sampled(shot.motion)),
            (14, Bind::Sampled(shot.depth)),
            (15, Bind::Sampled(shot.color)),
            (16, read(&images.recurrent)),
            (29, read(&images.exposure)),
            (POSTPASS_IMAGES + 1, write(&images.history)),
            (POSTPASS_IMAGES + 2, Bind::Storage(shot.out)),
            (POSTPASS_IMAGES + 6, write(&images.recurrent)),
            (POSTPASS_IMAGES + 15, Bind::Sampled(shot.color)),
            (POSTPASS_IMAGES + 21, read(&images.moved)),
            (POSTPASS_IMAGES + 29, read(&images.exposure)),
            (METER_IMAGES, write(&images.counter)),
            (METER_IMAGES + 1, write(&images.mip)),
            (METER_IMAGES + 2, write(&images.exposure)),
            (METER_COLOR, Bind::Sampled(shot.color)),
        ];
        let set = self.sets[slot * SETS + IMAGES];
        bind_at(&self.gpu, &places.map(|(at, what)| (set, 1, at, what)));
    }
}
