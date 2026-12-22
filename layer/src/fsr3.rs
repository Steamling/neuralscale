//! FSR 3.1's temporal upscaler, in three compute passes: prepare (dilate the motion vectors),
//! accumulate (blend with the history at the output size) and RCAS (sharpen).

use crate::gpu::{bind, bytes, descriptor_sets, Bind, Commands, DescriptorPool, Gpu, Image, Pass, Timer, Use, Views, STORAGE, TEXTURE};
use crate::inputs::{hand_over, Done, Inputs, Job, Params, Reason, Samplers, Steady};
use crate::{proto, say};
use ash::vk;
use std::path::Path;
use std::sync::Arc;

/// The images that go with one render size.
struct Small {
    motion: Image,
    locks: Image,
}

/// The images that go with one output size.
struct Large {
    history: [Image; 2],
    out: Image,
}

pub struct Fsr3 {
    timer: Timer,
    views: Views,
    small: Option<Small>,
    large: Option<Large>,
    empty: Image,
    _pool: DescriptorPool,
    // even frames use the first of each pair, odd frames the second
    prepare_sets: [vk::DescriptorSet; 2],
    accumulate_sets: [vk::DescriptorSet; 2],
    rcas_sets: [vk::DescriptorSet; 2],
    prepare: Pass,
    accumulate: Pass,
    rcas: Pass,
    samplers: Samplers,
    steady: Steady,
    reset: bool,
    frames: u64,
    gpu: Arc<Gpu>,
}

impl Fsr3 {
    pub fn new(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        if !assets.join("fsr3_prepare.spv").exists() {
            return None;
        }
        let made = Self::build(gpu, assets);
        match made {
            Some(_) => say!(INFO, "FSR 3.1 is ready"),
            None => say!(ERROR, "FSR 3.1 couldn't be set up from {}", assets.display()),
        }
        made
    }

    fn build(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        let samplers = Samplers::new(gpu)?;
        let pass = |file: &str, bindings: &[_]| Pass::new(gpu, &assets.join(file), bindings, size_of::<Params>());
        let prepare = pass("fsr3_prepare.spv", &[TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE, TEXTURE, TEXTURE])?;
        let accumulate = pass("fsr3_accumulate.spv", &[TEXTURE, TEXTURE, TEXTURE, TEXTURE, STORAGE, TEXTURE])?;
        let rcas = pass("fsr3_rcas.spv", &[TEXTURE, STORAGE, TEXTURE])?;

        let (p, a, r) = (prepare.set(), accumulate.set(), rcas.set());
        let (pool, sets) = descriptor_sets(gpu, 6, &[(TEXTURE, 32), (STORAGE, 12)], &[p, p, a, a, r, r])?;
        let empty = Image::new(gpu, 1, 1, vk::Format::R16G16_SFLOAT, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
        Some(Self {
            timer: Timer::new(gpu),
            views: Views::default(),
            small: None,
            large: None,
            empty,
            _pool: pool,
            prepare_sets: [sets[0], sets[1]],
            accumulate_sets: [sets[2], sets[3]],
            rcas_sets: [sets[4], sets[5]],
            prepare,
            accumulate,
            rcas,
            samplers,
            steady: Steady::default(),
            reset: true,
            frames: 0,
            gpu: gpu.clone(),
        })
    }

    /// Start over on the next frame, as after a scene cut.
    pub fn reset(&mut self) {
        self.reset = true;
        self.steady.forget();
    }

    /// Makes the images for these sizes, unless they're there already.
    fn resize(&mut self, render: (u32, u32), output: (u32, u32)) -> Option<()> {
        let small_fits = self.small.as_ref().is_some_and(|s| (s.motion.w, s.motion.h) == render);
        let large_fits = self.large.as_ref().is_some_and(|l| (l.out.w, l.out.h) == output);
        if small_fits && large_fits {
            return Some(());
        }
        let _ = unsafe { self.gpu.dev.device_wait_idle() };
        let gpu = &self.gpu;
        let hdr = vk::Format::R16G16B16A16_SFLOAT;
        let kept = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_DST;
        if !small_fits {
            self.small = None;
            let make = |format| Image::new(gpu, render.0, render.1, format, kept);
            self.small = Some(Small { motion: make(vk::Format::R16G16_SFLOAT)?, locks: make(hdr)? });
        }
        if !large_fits {
            self.large = None;
            let make = |usage| Image::new(gpu, output.0, output.1, hdr, usage);
            self.large = Some(Large { history: [make(kept)?, make(kept)?], out: make(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC)? });
            // The history is at the output size, so it survives a game changing its render size.
            self.reset = true;
        }

        let (small, large) = (self.small.as_ref()?, self.large.as_ref()?);
        let exact = self.samplers.exact.raw;
        for now in 0..2 {
            let (prepare, accumulate, rcas) = (self.prepare_sets[now], self.accumulate_sets[now], self.rcas_sets[now]);
            bind(gpu, &[(prepare, 3, Bind::Storage(small.motion.view())), (prepare, 4, Bind::Storage(small.locks.view()))]);
            bind(gpu, &[
                (accumulate, 1, Bind::Texture(exact, small.motion.view())),
                (accumulate, 2, Bind::Texture(exact, small.locks.view())),
                (accumulate, 3, Bind::Texture(self.samplers.smooth.raw, large.history[now ^ 1].view())),
                (accumulate, 4, Bind::Storage(large.history[now].view())),
            ]);
            bind(gpu, &[(rcas, 0, Bind::Texture(exact, large.history[now].view())), (rcas, 1, Bind::Storage(large.out.view()))]);
        }
        say!(INFO, "FSR 3.1: {}x{} to {}x{}", render.0, render.1, output.0, output.1);
        Some(())
    }

    pub fn upscale(&mut self, raw: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
        let render = job.render_size().ok_or("fsr3_empty_frame")?;
        self.resize(render, (job.out_w, job.out_h)).ok_or("fsr3_alloc_failed")?;
        let inputs = Inputs::new(&self.gpu, &mut self.views, job, true).ok_or("fsr3_view_failed")?;
        let (Some(small), Some(large)) = (&mut self.small, &mut self.large) else { return Err("fsr3_alloc_failed".into()) };
        let cmd = Commands { gpu: &self.gpu, raw };

        let now = (self.frames & 1) as usize;
        let before = now ^ 1;
        cmd.clear_if_fresh(&mut self.empty);
        let reset = std::mem::take(&mut self.reset) || !large.history[before].ready || job.flag(proto::FLAG_RESET);
        cmd.clear_if_fresh(&mut large.history[before]);

        let (prepare, accumulate, rcas) = (self.prepare_sets[now], self.accumulate_sets[now], self.rcas_sets[now]);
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
        let params = Params::new(&mut self.steady, job, &inputs, render, reset, sharpness);
        let push = bytes(&params);
        let slot = self.timer.begin(&cmd);

        for image in [&mut small.motion, &mut small.locks] {
            cmd.write_next(image, Use::READ);
            image.ready = true;
        }
        cmd.run(&self.prepare, prepare, push, render.0, render.1);

        cmd.change(small.motion.raw(), Use::WRITE, Use::READ);
        cmd.change(small.locks.raw(), Use::WRITE, Use::READ);
        cmd.write_next(&large.history[now], Use::READ);
        cmd.run(&self.accumulate, accumulate, push, job.out_w, job.out_h);
        large.history[now].ready = true;

        cmd.change(large.history[now].raw(), Use::WRITE, Use::READ);
        cmd.write_next(&large.out, Use::COPY_FROM);
        cmd.run(&self.rcas, rcas, push, job.out_w, job.out_h);
        large.out.ready = true;

        hand_over(&cmd, &large.out, job);
        inputs.give_back(&cmd);
        self.timer.end(&cmd, slot);
        self.frames += 1;
        Ok(Done { gpu_us: self.timer.last_us, frames: self.frames, how: "ok_fsr3_gpu" })
    }
}
