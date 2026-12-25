//! FSR 3.1's temporal upscaler, in three compute passes: prepare (dilate the motion vectors),
//! accumulate (blend with the history at the output size) and RCAS (sharpen, into the game's image).

use crate::gpu::{bind, bytes, descriptor_sets, Bind, Commands, DescriptorPool, Gpu, Image, Old, Pass, Timer, Use, Views, SLOTS, STORAGE, TEXTURE};
use crate::inputs::{room, Done, Inputs, Job, Params, Reason, Samplers, Steady, Targets};
use crate::upscaler::Engine;
use crate::say;
use neuralscale_proto::flag;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

/// The images that are as big as the render, or as it was at its biggest.
struct Small {
    motion: Image,
    locks: Image,
}


pub struct Fsr3 {
    timer: Timer,
    small: Option<Small>,
    /// The pictures built up so far, which go with one output size.
    history: Option<[Image; 2]>,
    targets: Targets,
    empty: Image,
    _pool: DescriptorPool,
    /// For each slot, those of the three passes.
    sets: [[vk::DescriptorSet; 3]; SLOTS],
    prepare: Pass,
    accumulate: Pass,
    rcas: Pass,
    samplers: Samplers,
    steady: Steady,
    reset: bool,
    frames: u64,
    /// The slots whose sets still name the images from before the size changed. Only a slot's own
    /// turn is a safe time to change that.
    stale: [bool; SLOTS],
    old: Old<(Option<Small>, Option<[Image; 2]>)>,
    gpu: Arc<Gpu>,
}

impl Fsr3 {
    fn build(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        let samplers = Samplers::new(gpu)?;
        let pass = |file: &str, bindings: &[_]| Pass::new(gpu, &assets.join(file), bindings, size_of::<Params>());
        let prepare = pass("fsr3_prepare.spv", &[TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE, TEXTURE, TEXTURE])?;
        let accumulate = pass("fsr3_accumulate.spv", &[TEXTURE, TEXTURE, TEXTURE, TEXTURE, STORAGE, TEXTURE])?;
        let rcas = pass("fsr3_rcas.spv", &[TEXTURE, STORAGE, TEXTURE])?;

        let layouts = [[prepare.set(), accumulate.set(), rcas.set()]; SLOTS];
        let (pool, sets) = descriptor_sets(gpu, 3 * SLOTS as u32, &[(TEXTURE, 12 * SLOTS as u32), (STORAGE, 4 * SLOTS as u32)], layouts.as_flattened())?;
        let empty = Image::new(gpu, 1, 1, vk::Format::R16G16_SFLOAT, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
        Some(Self {
            timer: Timer::new(gpu),
            small: None,
            history: None,
            targets: Targets::written(),
            empty,
            _pool: pool,
            sets: std::array::from_fn(|slot| std::array::from_fn(|pass| sets[slot * 3 + pass])),
            prepare,
            accumulate,
            rcas,
            samplers,
            steady: Steady::default(),
            reset: true,
            frames: 0,
            stale: [false; SLOTS],
            old: Old::default(),
            gpu: gpu.clone(),
        })
    }

    /// Makes the images for these sizes, unless they're there already.
    fn resize(&mut self, render: (u32, u32), output: (u32, u32)) -> Option<()> {
        let history_fits = self.history.as_ref().is_some_and(|h| h[0].size() == output);
        let had = self.small.as_ref().map(|s| &s.motion);
        let (w, h) = room(had.filter(|_| history_fits), render);
        let small_fits = had.is_some_and(|i| i.size() == (w, h));
        if small_fits && history_fits {
            return Some(());
        }
        let small = if small_fits { None } else { self.small.take() };
        let history = if history_fits { None } else { self.history.take() };
        self.old.keep(self.frames, Some((small, history)));
        self.stale = [true; SLOTS];
        let gpu = &self.gpu;
        let hdr = vk::Format::R16G16B16A16_SFLOAT;
        let kept = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
        if !small_fits {
            let make = |format| Image::new(gpu, w, h, format, kept);
            self.small = Some(Small { motion: make(vk::Format::R16G16_SFLOAT)?, locks: make(hdr)? });
        }
        if !history_fits {
            let make = || Image::new(gpu, output.0, output.1, hdr, kept);
            self.history = Some([make()?, make()?]);
            // The history is at the output size, so it survives a game changing its render size.
            self.reset = true;
        }
        say!(INFO, "FSR 3.1: {}x{} to {}x{}", render.0, render.1, output.0, output.1);
        Some(())
    }

    /// Has a slot's sets name our own images.
    fn bind_ours(&self, slot: usize) -> Option<()> {
        let (small, history) = (self.small.as_ref()?, self.history.as_ref()?);
        let ([prepare, accumulate, rcas], now) = (self.sets[slot], slot % 2);
        let (exact, smooth) = (self.samplers.exact.raw, self.samplers.smooth.raw);
        bind(&self.gpu, &[
            (prepare, 3, Bind::Storage(small.motion.view())),
            (prepare, 4, Bind::Storage(small.locks.view())),
            (accumulate, 1, Bind::Texture(exact, small.motion.view())),
            (accumulate, 2, Bind::Texture(exact, small.locks.view())),
            (accumulate, 3, Bind::Texture(smooth, history[now ^ 1].view())),
            (accumulate, 4, Bind::Storage(history[now].view())),
            (rcas, 0, Bind::Texture(exact, history[now].view())),
        ]);
        Some(())
    }
}

impl Engine for Fsr3 {
    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        Self::build(gpu, assets).ok_or("missing_fsr3_shaders".into()).inspect(|_| say!(INFO, "FSR 3.1 is ready"))
    }

    fn reset(&mut self) {
        self.reset = true;
        self.steady.forget();
    }

    fn upscale(&mut self, views: &mut Views, raw: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
        let render = job.render;
        self.resize(render, (job.out_w, job.out_h)).ok_or("fsr3_alloc_failed")?;
        let inputs = Inputs::new(&self.gpu, views, job, true).ok_or("fsr3_view_failed")?;
        let target = self.targets.pick(&self.gpu, views, job, true, (job.out_w, job.out_h), self.frames).ok_or("fsr3_alloc_failed")?;
        let slot = self.frames as usize % SLOTS;
        self.old.tidy(self.frames);
        if std::mem::take(&mut self.stale[slot]) {
            self.bind_ours(slot);
        }
        let (Some(small), Some(history)) = (&mut self.small, &mut self.history) else { return Err("fsr3_alloc_failed".into()) };
        let cmd = Commands { gpu: &self.gpu, raw };

        let now = slot % 2;
        let before = now ^ 1;
        cmd.clear_if_fresh(&mut self.empty, Use::READ);
        let reset = std::mem::take(&mut self.reset) || !history[before].ready || job.flag(flag::RESET);
        cmd.clear_if_fresh(&mut history[before], Use::READ);

        let [prepare, accumulate, rcas] = self.sets[slot];
        let empty = self.empty.view();
        let game = |view| Bind::Texture(self.samplers.exact.raw, view);
        let maybe = |view: Option<_>| game(view.unwrap_or(empty));
        bind(&self.gpu, &[
            (prepare, 0, game(inputs.color)),
            (prepare, 1, maybe(inputs.depth)),
            (prepare, 2, maybe(inputs.motion)),
            (prepare, 5, maybe(inputs.reactive)),
            (prepare, 6, maybe(inputs.exposure)),
            (accumulate, 0, game(inputs.color)),
            (accumulate, 5, maybe(inputs.exposure)),
            (rcas, 1, Bind::Storage(target.view)),
            (rcas, 2, maybe(inputs.exposure)),
        ]);
        inputs.take(&cmd);

        let sharpness = if job.sharpness.is_finite() && job.sharpness >= 0.0 {
            job.sharpness.min(1.0)
        } else if job.frame.sharpness.is_finite() && job.frame.sharpness >= 0.05 {
            job.frame.sharpness.min(1.0)
        } else {
            0.55
        };
        let params = Params { output_origin: target.origin, ..Params::new(&mut self.steady, job, &inputs, render, reset, sharpness) };
        let push = bytes(&params);
        self.timer.begin(&cmd);

        for image in [&mut small.motion, &mut small.locks] {
            cmd.write_next(image, Use::READ);
            image.ready = true;
        }
        cmd.run(&self.prepare, prepare, push, render.0, render.1);

        cmd.change(small.motion.raw(), Use::WRITE, Use::READ);
        cmd.change(small.locks.raw(), Use::WRITE, Use::READ);
        cmd.write_next(&history[now], Use::READ);
        cmd.run(&self.accumulate, accumulate, push, job.out_w, job.out_h);
        history[now].ready = true;

        cmd.change(history[now].raw(), Use::WRITE, Use::READ);
        self.targets.open(&cmd, job, &target);
        cmd.run(&self.rcas, rcas, push, job.out_w, job.out_h);
        self.targets.close(&cmd, job, &target);
        inputs.give_back(&cmd);
        self.timer.end(&cmd);
        self.frames += 1;
        Ok(Done { gpu_us: self.timer.last_us, frames: self.frames, how: "ok_fsr3_gpu".into() })
    }
}
