//! FSR 4.1.2 Lite: AMD's 1080p network cut down to three blocks, in 8-bit integers.

use crate::fsr4::{Images, Network, Shot};
use crate::gpu::{self, bind_iter, binding, bytes, descriptor_sets, Bind, Buffer, Commands, DescriptorPool, Gpu, Has, Layout, Old, Pass, Sampler, Timer, Use, SAMPLED, SAMPLER, SLOTS, STORAGE, STORAGE_BUFFER, UNIFORM};
use crate::inputs::Reason;
use crate::say;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

/// The network's working memory.
const SCRATCH: u64 = 25_030_656;
const WEIGHTS: usize = 27_392;

/// A shader and how many groups of it to run.
struct Step {
    file: &'static str,
    groups: (u32, u32),
    bindings: &'static [(u32, What)],
}

/// What a binding holds. The numbers are the shaders' own.
#[derive(Clone, Copy, PartialEq)]
enum What {
    Sampler,
    Scratch,
    Weights,
    Sizes,
    Settings,
    Meter,
    Color,
    Depth,
    Motion,
    ReadHistory,
    ReadMoved,
    ReadRecurrent,
    ReadExposure,
    History,
    Moved,
    Recurrent,
    Exposure,
    Counter,
    Mip,
    Out,
}

const METER: usize = 0;
const PREPASS: usize = 1;
const POSTPASS: usize = 10;

use What::*;
const BORDER: &[(u32, What)] = &[(320, Sampler), (141, Scratch), (256, Sizes)];
const BLOCK: &[(u32, What)] = &[(320, Sampler), (21, Weights), (141, Scratch), (256, Sizes)];
const STEPS: [Step; 11] = [
    // its group count depends on the frame's size
    Step { file: "0010.spv", groups: (0, 0), bindings: &[(320, Sampler), (0, Color), (128, Counter), (129, Mip), (130, Exposure), (256, Meter)] },
    Step {
        file: "0000.spv",
        groups: (120, 68),
        bindings: &[(320, Sampler), (0, ReadHistory), (1, Motion), (2, Depth), (3, Color), (4, ReadRecurrent), (17, ReadExposure), (21, Weights), (131, Moved), (141, Scratch), (257, Settings)],
    },
    // After every block, a small pass fills in the border around what it wrote.
    Step { file: "0001.spv", groups: (94, 1), bindings: BORDER },
    Step { file: "0002.spv", groups: (30, 135), bindings: &[(320, Sampler), (21, Weights), (141, Scratch)] },
    Step { file: "0003.spv", groups: (94, 1), bindings: BORDER },
    Step { file: "0004.spv", groups: (47, 1), bindings: BORDER },
    Step { file: "0005.spv", groups: (8, 270), bindings: BLOCK },
    Step { file: "0006.spv", groups: (47, 1), bindings: BORDER },
    Step { file: "0007.spv", groups: (8, 270), bindings: BLOCK },
    Step { file: "0008.spv", groups: (94, 1), bindings: BORDER },
    Step {
        file: "0009.spv",
        groups: (60, 34),
        bindings: &[(320, Sampler), (3, Color), (9, ReadMoved), (17, ReadExposure), (129, History), (130, Out), (134, Recurrent), (141, Scratch), (257, Settings)],
    },
];
/// The postpass's second half, with the same bindings and size.
const FINISH: &str = "0013.spv";

/// Width and height of the network's nine layers.
const LAYER_SIZES: [[u32; 4]; 9] = {
    const FULL: [u32; 4] = [1920, 1080, 0, 0];
    const HALF: [u32; 4] = [960, 540, 0, 0];
    const QUARTER: [u32; 4] = [480, 270, 0, 0];
    [HALF, FULL, HALF, QUARTER, QUARTER, HALF, FULL, FULL, FULL]
};

/// Every slot's settings share one buffer, this far apart, which is a multiple of what any GPU
/// asks for.
const STRIDE: usize = 256;

pub struct Lite {
    passes: Vec<Pass>,
    finish: Pass,
    _pool: DescriptorPool,
    /// `STEPS.len()` sets for each slot.
    sets: Vec<vk::DescriptorSet>,
    /// The network's working memory, as long as it runs here.
    scratch: Option<Buffer>,
    old: Old<Buffer>,
    weights: Buffer,
    upload: Buffer,
    settings: Buffer,
    _sampler: Sampler,
    slot: usize,
    gpu: Arc<Gpu>,
}

fn kind(what: What) -> vk::DescriptorType {
    match what {
        Sampler => SAMPLER,
        Scratch | Weights => STORAGE_BUFFER,
        Sizes | Settings | Meter => UNIFORM,
        Color | Depth | Motion | ReadHistory | ReadMoved | ReadRecurrent | ReadExposure => SAMPLED,
        History | Moved | Recurrent | Exposure | Counter | Mip | Out => STORAGE,
    }
}

/// Where in the settings buffer a step's own part starts.
fn part(slot: usize, step: usize) -> usize { (slot * STEPS.len() + step) * STRIDE }

impl Network for Lite {
    const LEAST: (u32, u32) = (426, 240);
    const RES_UNSUPPORTED: &'static str = "lite_res_unsupported";
    const OFFSET_UNSUPPORTED: &'static str = "lite_offset_unsupported";
    const VIEW_FAIL: &'static str = "lite_view_fail";
    const IMG_ALLOC: &'static str = "lite_img_alloc";

    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        let Has { f16, dot, quads, .. } = gpu.has;
        if !(f16 && dot && quads) {
            say!(WARN, "FSR 4.1 Lite needs a newer graphics driver");
            return Err(format!("missing_vk_f16_{}_dot_{}_deriv_{}", u8::from(f16), u8::from(dot), u8::from(quads)).into());
        }
        let assets = assets.join("fsr412_lite");
        let weights = std::fs::read(assets.join("weights.bin")).ok().filter(|w| w.len() == WEIGHTS).ok_or("missing_lite_weights")?;
        let sampler = gpu::sampler(gpu, vk::Filter::LINEAR).ok_or("lite_sampler_fail")?;
        let mut passes = Vec::new();
        for (i, step) in STEPS.iter().enumerate() {
            let samplers = [sampler.raw];
            let bindings: Vec<_> = step
                .bindings
                .iter()
                .map(|(number, what)| if *what == Sampler { binding(*number, SAMPLER).immutable_samplers(&samplers) } else { binding(*number, kind(*what)) })
                .collect();
            let layout = Layout::new(gpu, &bindings, 0);
            let pass = layout.and_then(|l| Pass::with(gpu, &assets.join(step.file), &l));
            passes.push(pass.ok_or_else(|| format!("lite_pipe_{i}"))?);
        }
        let finish = Pass::with(gpu, &assets.join(FINISH), &passes[POSTPASS].layout).ok_or("lite_pipe_k2")?;
        Self::build(gpu, &weights, sampler, passes, finish).ok_or("lite_buf_alloc".into()).inspect(|_| say!(INFO, "FSR 4.1 Lite is ready"))
    }

    fn prepare(&mut self, cmd: &Commands) {
        if let Some(scratch) = &self.scratch {
            cmd.zero(scratch);
        }
        cmd.copy_buffer(&self.upload, &self.weights);
    }

    fn run(&mut self, cmd: &Commands, _: &mut Timer, images: &Images, shot: &Shot) -> Reason {
        let Some(scratch) = self.scratch_for(cmd) else { return "lite_buf_alloc".into() };
        let slot = self.slot;
        self.start(cmd, images, shot, scratch);
        self.fill_in(slot, PREPASS + 1..POSTPASS, images, shot, scratch);
        for (step, pass) in self.passes.iter().enumerate().take(POSTPASS).skip(PREPASS + 1) {
            cmd.wait(Use::WRITE, Use::SHADER);
            let (x, y) = STEPS[step].groups;
            cmd.dispatch(pass, self.set(slot, step), &[], x, y);
        }
        cmd.wait(Use::WRITE, Use::SHADER);
        self.finish_in(cmd, slot, images, shot, scratch);
        "ok_fsr412_lite_gpu".into()
    }
}

/// How the network's working memory is used.
const WORK: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw());

impl Lite {
    fn scratch_for(&mut self, cmd: &Commands) -> Option<vk::DescriptorBufferInfo> {
        if self.scratch.is_none() {
            let new = self.scratch.insert(Buffer::on_gpu(&self.gpu, SCRATCH, WORK)?);
            // the borders around what the shaders write have to be empty
            cmd.zero(new);
            cmd.wait(Use::CLEAR, Use::SHADER);
        }
        self.scratch.as_ref().map(Buffer::whole)
    }

    /// Gives back the working memory while the network runs elsewhere. `frame` counts up.
    pub fn rest(&mut self, frame: u64) {
        self.old.tidy(frame);
        self.old.keep(frame, self.scratch.take());
    }

    /// The first pass, up to where the network starts.
    pub fn start(&mut self, cmd: &Commands, images: &Images, shot: &Shot, scratch: vk::DescriptorBufferInfo) {
        let slot = self.slot;
        self.slot = (slot + 1) % SLOTS;
        self.settings.write(part(slot, METER), bytes(&shot.meter));
        self.settings.write(part(slot, PREPASS), bytes(&shot.settings));
        let first = if shot.measure { METER } else { PREPASS };
        self.fill_in(slot, first..PREPASS + 1, images, shot, scratch);
        if shot.measure {
            cmd.dispatch(&self.passes[METER], self.set(slot, METER), &[], shot.render.0.div_ceil(64), shot.render.1.div_ceil(64));
            cmd.wait(Use::WRITE, Use::SHADER);
        }
        let (x, y) = STEPS[PREPASS].groups;
        cmd.dispatch(&self.passes[PREPASS], self.set(slot, PREPASS), &[], x, y);
    }

    /// The last pass, once the network has run. Only for a frame before the one `start` does next,
    /// so that both can use the same slot.
    pub fn finish(&mut self, cmd: &Commands, images: &Images, shot: &Shot, scratch: vk::DescriptorBufferInfo) { self.finish_in(cmd, self.slot, images, shot, scratch) }

    fn finish_in(&mut self, cmd: &Commands, slot: usize, images: &Images, shot: &Shot, scratch: vk::DescriptorBufferInfo) {
        self.settings.write(part(slot, POSTPASS), bytes(&shot.settings));
        self.fill_in(slot, POSTPASS..STEPS.len(), images, shot, scratch);
        let (x, y) = STEPS[POSTPASS].groups;
        let set = self.set(slot, POSTPASS);
        cmd.dispatch(&self.passes[POSTPASS], set, &[], x, y);
        cmd.wait(Use::WRITE, Use::SHADER);
        cmd.dispatch(&self.finish, set, &[], x, y);
    }

    fn build(gpu: &Arc<Gpu>, weights: &[u8], sampler: Sampler, passes: Vec<Pass>, finish: Pass) -> Option<Self> {
        type U = vk::BufferUsageFlags;
        let scratch = Buffer::on_gpu(gpu, SCRATCH, WORK)?;
        let on_gpu = Buffer::on_gpu(gpu, WEIGHTS as u64, WORK)?;
        let mut upload = Buffer::shared(gpu, WEIGHTS as u64, U::TRANSFER_SRC)?;
        upload.write(0, weights);
        let mut settings = Buffer::shared(gpu, part(SLOTS, 0) as u64, U::UNIFORM_BUFFER)?;
        for slot in 0..SLOTS {
            for (i, _) in STEPS.iter().enumerate().filter(|(_, s)| s.bindings.iter().any(|(_, w)| *w == Sizes)) {
                settings.write(part(slot, i), bytes(&LAYER_SIZES));
            }
        }
        let count = |kinds: &dyn Fn(vk::DescriptorType) -> bool| STEPS.iter().flat_map(|s| s.bindings).filter(|(_, w)| kinds(kind(*w))).count() as u32 * SLOTS as u32;
        let sizes = [SAMPLER, SAMPLED, STORAGE, UNIFORM, STORAGE_BUFFER].map(|k| (k, count(&|x| x == k)));
        let layouts: Vec<_> = (0..SLOTS).flat_map(|_| passes.iter().map(Pass::set)).collect();
        let (pool, sets) = descriptor_sets(gpu, layouts.len() as u32, &sizes, &layouts)?;
        Some(Self { passes, finish, _pool: pool, sets, scratch: Some(scratch), old: Old::default(), weights: on_gpu, upload, settings, _sampler: sampler, slot: 0, gpu: gpu.clone() })
    }

    fn set(&self, slot: usize, step: usize) -> vk::DescriptorSet { self.sets[slot * STEPS.len() + step] }

    fn fill_in(&self, slot: usize, steps: std::ops::Range<usize>, images: &Images, shot: &Shot, scratch: vk::DescriptorBufferInfo) {
        let writes = steps.flat_map(|step| STEPS[step].bindings.iter().map(move |b| (step, b))).filter_map(|(step, (number, what))| {
            let settings = |size: usize| Bind::Uniform(self.settings.part(part(slot, step) as u64, size as u64));
            let what = match what {
                Sampler => return None,
                Scratch => Bind::Buffer(scratch),
                Weights => Bind::Buffer(self.weights.whole()),
                Sizes => settings(size_of_val(&LAYER_SIZES)),
                Settings => settings(size_of_val(&shot.settings)),
                Meter => settings(size_of_val(&shot.meter)),
                Color => Bind::Sampled(shot.color.view),
                Depth => Bind::Sampled(shot.depth),
                Motion => Bind::Sampled(shot.motion),
                ReadHistory => Bind::SampledGeneral(images.history.view()),
                ReadMoved => Bind::SampledGeneral(images.moved.view()),
                ReadRecurrent => Bind::SampledGeneral(images.recurrent.view()),
                ReadExposure => Bind::SampledGeneral(images.exposure.view()),
                History => Bind::Storage(images.history.view()),
                Moved => Bind::Storage(images.moved.view()),
                Recurrent => Bind::Storage(images.recurrent.view()),
                Exposure => Bind::Storage(images.exposure.view()),
                Counter => Bind::Storage(images.counter.view()),
                Mip => Bind::Storage(images.mip.view()),
                Out => Bind::Storage(shot.out),
            };
            Some((self.set(slot, step), *number, what))
        });
        bind_iter::<32>(&self.gpu, writes);
    }
}
