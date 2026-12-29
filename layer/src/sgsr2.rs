//! Snapdragon Game Super Resolution 2, Qualcomm's temporal upscaler, in three compute passes:
//! convert (dilate the motion vectors, pack the color), activate (find what can't be trusted
//! from the history) and upscale. FSR's RCAS follows if the user wants it sharper. Whichever comes
//! last writes the game's image.

use crate::gpu::{bind, bytes, descriptor_sets, Bind, Buffer, Commands, DescriptorPool, Gpu, Image, Old, Pass, Timer, Use, Views, SLOTS, STORAGE, TEXTURE, UNIFORM};
use crate::inputs::{room, Done, Inputs, Job, Meter, Params, Reason, Samplers, Steady, Targets};
use crate::upscaler::Engine;
use crate::say;
use neuralscale_proto::flag;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

/// The shaders' uniform buffer.
#[repr(C)]
#[derive(Clone, Copy)]
struct Settings {
    render: [u32; 2],
    output: [u32; 2],
    render_inv: [f32; 2],
    output_inv: [f32; 2],
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    jitter_cancel: [f32; 2],
    exposure: f32,
    /// Half the width of the view at distance 1.
    half_width: f32,
    flags: u32,
    color_origin: u32,
    depth_origin: u32,
    motion_origin: u32,
    reactive_origin: u32,
    sharpness: f32,
    output_origin: u32,
    /// Than a frame ago, apart from what the exposure image says.
    brighter: f32,
    /// The size of the render a frame ago.
    last_render: [u32; 2],
    /// The size of `Small`'s images.
    room_inv: [f32; 2],
}

const _: () = assert!(size_of::<Settings>() == 112);

/// In `Settings::flags`, next to those of `Params`: nothing follows the third pass, so it's the one
/// that writes the game's image.
const LAST_PASS: u32 = 1 << 6;

/// The images that are as big as the render, or as it was at its biggest.
struct Small {
    packed: Image,
    motion: Image,
    trust: Image,
    luma: [Image; 2],
}


pub struct Sgsr2 {
    timer: Timer,
    small: Option<Small>,
    /// The pictures built up so far, which go with one output size.
    history: Option<[Image; 2]>,
    targets: Targets,
    empty: Image,
    settings: [Buffer; SLOTS],
    _pool: DescriptorPool,
    /// For each slot, those of the four passes.
    sets: [[vk::DescriptorSet; 4]; SLOTS],
    convert: Pass,
    activate: Pass,
    upscale: Pass,
    sharpen: Pass,
    samplers: Samplers,
    meter: Meter,
    steady: Steady,
    reset: bool,
    last_render: (u32, u32),
    frames: u64,
    /// The slots whose sets still name the images from before the size changed. Only a slot's own
    /// turn is a safe time to change that.
    stale: [bool; SLOTS],
    old: Old<(Option<Small>, Option<[Image; 2]>)>,
    gpu: Arc<Gpu>,
}

impl Sgsr2 {
    fn build(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        let samplers = Samplers::new(gpu)?;
        let pass = |file: &str, bindings: &[_]| Pass::new(gpu, &assets.join(file), bindings, 0);
        let convert = pass("sgsr2_convert.spv", &[UNIFORM, TEXTURE, TEXTURE, TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE])?;
        let activate = pass("sgsr2_activate.spv", &[UNIFORM, TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE])?;
        let upscale = pass("sgsr2_upscale.spv", &[UNIFORM, TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE, TEXTURE])?;
        let sharpen = pass("sgsr2_finish.spv", &[UNIFORM, TEXTURE, STORAGE, TEXTURE])?;

        let layouts = [[convert.set(), activate.set(), upscale.set(), sharpen.set()]; SLOTS];
        let each = |n: usize| (n * SLOTS) as u32;
        let (pool, sets) = descriptor_sets(gpu, each(4), &[(UNIFORM, each(4)), (TEXTURE, each(14)), (STORAGE, each(7))], layouts.as_flattened())?;
        let settings = |_| Buffer::shared(gpu, size_of::<Settings>() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER);
        let settings = (0..SLOTS).map(settings).collect::<Option<Vec<_>>>()?.try_into().ok()?;
        let empty = Image::new(gpu, 1, 1, vk::Format::R16G16_SFLOAT, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
        Some(Self {
            timer: Timer::new(gpu),
            small: None,
            history: None,
            targets: Targets::written(),
            empty,
            settings,
            _pool: pool,
            sets: std::array::from_fn(|slot| std::array::from_fn(|pass| sets[slot * 4 + pass])),
            convert,
            activate,
            upscale,
            sharpen,
            samplers,
            meter: Meter::new(gpu, assets)?,
            steady: Steady::default(),
            reset: true,
            last_render: (1, 1),
            frames: 0,
            stale: [false; SLOTS],
            old: Old::default(),
            gpu: gpu.clone(),
        })
    }

    /// Makes the images for these sizes, unless they're there already.
    fn resize(&mut self, render: (u32, u32), output: (u32, u32)) -> Option<()> {
        let history_fits = self.history.as_ref().is_some_and(|h| h[0].size() == output);
        let had = self.small.as_ref().map(|s| &s.packed);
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
        let (packed, hdr) = (vk::Format::R32_UINT, vk::Format::R16G16B16A16_SFLOAT);
        type U = vk::ImageUsageFlags;
        let kept = U::SAMPLED | U::STORAGE | U::TRANSFER_DST;
        if !small_fits {
            let make = |format| Image::new(gpu, w, h, format, kept);
            self.small = Some(Small { packed: make(packed)?, motion: make(hdr)?, trust: make(hdr)?, luma: [make(packed)?, make(packed)?] });
        }
        if !history_fits {
            let make = || Image::new(gpu, output.0, output.1, hdr, kept);
            self.history = Some([make()?, make()?]);
            self.reset = true;
        }
        say!(INFO, "SGSR 2: {}x{} to {}x{}", render.0, render.1, output.0, output.1);
        Some(())
    }

    /// Has a slot's sets name our own images.
    fn bind_ours(&self, slot: usize) -> Option<()> {
        let (small, history) = (self.small.as_ref()?, self.history.as_ref()?);
        let exact = |i: &Image| Bind::Texture(self.samplers.exact.raw, i.view());
        let smooth = |i: &Image| Bind::Texture(self.samplers.smooth.raw, i.view());
        let storage = |i: &Image| Bind::Storage(i.view());
        let ([convert, activate, upscale, sharpen], now) = (self.sets[slot], slot % 2);
        let before = now ^ 1;
        let settings = || Bind::Uniform(self.settings[slot].part(0, size_of::<Settings>() as u64));
        bind(&self.gpu, &[(convert, 0, settings()), (convert, 6, storage(&small.packed)), (convert, 7, storage(&small.motion))]);
        bind(&self.gpu, &[
            (activate, 0, settings()),
            (activate, 1, exact(&small.luma[before])),
            (activate, 2, exact(&small.motion)),
            (activate, 3, exact(&small.packed)),
            (activate, 4, storage(&small.trust)),
            (activate, 5, storage(&small.luma[now])),
        ]);
        bind(&self.gpu, &[
            (upscale, 0, settings()),
            (upscale, 1, smooth(&history[before])),
            (upscale, 2, smooth(&small.trust)),
            (upscale, 3, exact(&small.packed)),
            (upscale, 4, storage(&history[now])),
        ]);
        bind(&self.gpu, &[(sharpen, 0, settings()), (sharpen, 1, exact(&history[now]))]);
        Some(())
    }
}

impl Engine for Sgsr2 {
    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        Self::build(gpu, assets).ok_or("missing_sgsr2_shaders".into()).inspect(|_| say!(INFO, "SGSR 2 is ready"))
    }

    fn reset(&mut self) {
        self.reset = true;
        self.steady.forget();
    }

    fn upscale(&mut self, views: &mut Views, raw: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
        let render = job.render;
        self.resize(render, (job.out_w, job.out_h)).ok_or("sgsr2_alloc_failed")?;
        let inputs = Inputs::new(&self.gpu, views, job, true).ok_or("sgsr2_view_failed")?.metered(job, &mut self.meter, true);
        let target = self.targets.pick(&self.gpu, views, job, true, (job.out_w, job.out_h), self.frames).ok_or("sgsr2_alloc_failed")?;
        let slot = self.frames as usize % SLOTS;
        self.old.tidy(self.frames);
        if std::mem::take(&mut self.stale[slot]) {
            self.bind_ours(slot);
        }
        let (Some(small), Some(history)) = (&mut self.small, &mut self.history) else { return Err("sgsr2_alloc_failed".into()) };
        let cmd = Commands { gpu: &self.gpu, raw };

        let now = slot % 2;
        let before = now ^ 1;
        cmd.clear_if_fresh(&mut self.empty, Use::READ);
        let reset = std::mem::take(&mut self.reset) || !history[before].ready || job.flag(flag::RESET);
        cmd.clear_if_fresh(&mut small.luma[before], Use::READ);
        cmd.clear_if_fresh(&mut history[before], Use::READ);

        let [convert, activate, upscale, sharpen] = self.sets[slot];
        let empty = self.empty.view();
        let game = |view| Bind::Texture(self.samplers.exact.raw, view);
        let maybe = |view: Option<_>| game(view.unwrap_or(empty));
        bind(&self.gpu, &[
            (convert, 1, game(inputs.color)),
            (convert, 2, maybe(inputs.depth)),
            (convert, 3, maybe(inputs.motion)),
            (convert, 4, maybe(inputs.reactive)),
            (convert, 5, maybe(inputs.exposure)),
            (upscale, 5, Bind::Storage(target.view)),
            (upscale, 6, maybe(inputs.exposure)),
            (sharpen, 2, Bind::Storage(target.view)),
            (sharpen, 3, maybe(inputs.exposure)),
        ]);
        inputs.take(&cmd);

        let sharpness = if job.sharpness.is_finite() { job.sharpness.clamp(0.0, 1.0) } else { 0.0 };
        let sharper = sharpness >= 0.01;
        let p = Params::new(&mut self.steady, job, &inputs, render, reset, sharpness);
        let fov = job.frame.camera_fov_y;
        let fov = if fov.is_finite() && fov > 0.05 && fov < 3.0 { fov } else { 60.0 * std::f32::consts::PI / 180.0 };
        let inverse = |size: [u32; 2]| size.map(|s| 1.0 / s as f32);
        let settings = Settings {
            render: p.render,
            output: p.output,
            render_inv: inverse(p.render),
            output_inv: inverse(p.output),
            jitter: p.jitter,
            mv_scale: p.mv_scale,
            jitter_cancel: p.jitter_cancel,
            exposure: p.exposure,
            half_width: (fov * 0.5).tan() * (render.0 as f32 / render.1 as f32),
            flags: p.flags | if sharper { 0 } else { LAST_PASS },
            color_origin: p.color_origin,
            depth_origin: p.depth_origin,
            motion_origin: p.motion_origin,
            reactive_origin: p.reactive_origin,
            sharpness,
            output_origin: target.origin,
            brighter: p.brighter.seen,
            last_render: std::mem::replace(&mut self.last_render, render).into(),
            room_inv: inverse(small.packed.size().into()),
        };
        self.settings[slot].write(0, bytes(&settings));
        self.timer.begin(&cmd);
        self.meter.run(&cmd, job, &inputs, reset, Use::READ, self.frames);

        for image in [&mut small.packed, &mut small.motion] {
            cmd.write_next(image, Use::READ);
            image.ready = true;
        }
        cmd.run(&self.convert, convert, &[], render.0, render.1);

        cmd.change(small.packed.raw(), Use::WRITE, Use::READ);
        cmd.change(small.motion.raw(), Use::WRITE, Use::READ);
        for image in [&mut small.trust, &mut small.luma[now]] {
            cmd.write_next(image, Use::READ);
            image.ready = true;
        }
        cmd.run(&self.activate, activate, &[], render.0, render.1);

        cmd.change(small.trust.raw(), Use::WRITE, Use::READ);
        cmd.change(small.luma[now].raw(), Use::WRITE, Use::READ);
        cmd.write_next(&history[now], Use::READ);
        self.targets.open(&cmd, job, &target);
        cmd.run(&self.upscale, upscale, &[], job.out_w, job.out_h);
        history[now].ready = true;
        cmd.change(history[now].raw(), Use::WRITE, Use::READ);
        if sharper {
            cmd.run(&self.sharpen, sharpen, &[], job.out_w, job.out_h);
        }
        self.targets.close(&cmd, job, &target);
        let how = if sharper { "ok_sgsr2_rcas" } else { "ok_sgsr2_3pass" };
        inputs.give_back(&cmd);
        self.timer.end(&cmd);
        self.frames += 1;
        Ok(Done { gpu_us: self.timer.last_us, frames: self.frames, how: how.into() })
    }
}
