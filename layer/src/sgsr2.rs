//! Snapdragon Game Super Resolution 2, Qualcomm's temporal upscaler, in three compute passes:
//! convert (dilate the motion vectors, pack the color), activate (find what can't be trusted
//! from the history) and upscale. FSR's RCAS follows if the user wants it sharper.

use crate::gpu::{bind, bytes, descriptor_sets, Bind, Buffer, Commands, DescriptorPool, Gpu, Image, Old, Pass, Timer, Use, Views, SLOTS, STORAGE, TEXTURE, UNIFORM};
use crate::inputs::{hand_over, Done, Inputs, Job, Params, Reason, Samplers, Steady};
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
    pad: [f32; 2],
}

const _: () = assert!(size_of::<Settings>() == 96);

/// The images that go with one render size.
struct Small {
    packed: Image,
    motion: Image,
    trust: Image,
    luma: [Image; 2],
}

/// The images that go with one output size.
struct Large {
    history: [Image; 2],
    scene: Image,
    sharp: Image,
}

struct Sharpen {
    pass: Pass,
    sets: [vk::DescriptorSet; SLOTS],
}

pub struct Sgsr2 {
    timer: Timer,
    small: Option<Small>,
    large: Option<Large>,
    empty: Image,
    settings: [Buffer; SLOTS],
    _pool: DescriptorPool,
    /// For each slot, those of the three passes.
    sets: [[vk::DescriptorSet; 3]; SLOTS],
    convert: Pass,
    activate: Pass,
    upscale: Pass,
    sharpen: Option<Sharpen>,
    samplers: Samplers,
    steady: Steady,
    reset: bool,
    frames: u64,
    /// The slots whose sets still name the images from before the size changed. Only a slot's own
    /// turn is a safe time to change that.
    stale: [bool; SLOTS],
    old: Old<(Option<Small>, Option<Large>)>,
    gpu: Arc<Gpu>,
}

impl Sgsr2 {
    fn build(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        let samplers = Samplers::new(gpu)?;
        let pass = |file: &str, bindings: &[_], push| Pass::new(gpu, &assets.join(file), bindings, push);
        let convert = pass("sgsr2_convert.spv", &[UNIFORM, TEXTURE, TEXTURE, TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE], 0)?;
        let activate = pass("sgsr2_activate.spv", &[UNIFORM, TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE], 0)?;
        let upscale = pass("sgsr2_upscale.spv", &[UNIFORM, TEXTURE, TEXTURE, TEXTURE, STORAGE, STORAGE, TEXTURE], 0)?;
        let rcas = pass("fsr3_rcas.spv", &[TEXTURE, STORAGE, TEXTURE], size_of::<Params>());

        let mut layouts = [[convert.set(), activate.set(), upscale.set()]; SLOTS].as_flattened().to_vec();
        layouts.extend(rcas.iter().flat_map(|r| [r.set(); SLOTS]));
        let each = |n: usize| (n * SLOTS) as u32;
        let (pool, sets) = descriptor_sets(gpu, each(4), &[(UNIFORM, each(3)), (TEXTURE, each(14)), (STORAGE, each(7))], &layouts)?;
        let settings = |_| Buffer::shared(gpu, size_of::<Settings>() as u64, vk::BufferUsageFlags::UNIFORM_BUFFER);
        let settings = (0..SLOTS).map(settings).collect::<Option<Vec<_>>>()?.try_into().ok()?;
        let empty = Image::new(gpu, 1, 1, vk::Format::R16G16_SFLOAT, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
        Some(Self {
            timer: Timer::new(gpu),
            small: None,
            large: None,
            empty,
            settings,
            _pool: pool,
            sets: std::array::from_fn(|slot| std::array::from_fn(|pass| sets[slot * 3 + pass])),
            convert,
            activate,
            upscale,
            sharpen: rcas.map(|pass| Sharpen { pass, sets: std::array::from_fn(|slot| sets[3 * SLOTS + slot]) }),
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
        let small_fits = self.small.as_ref().is_some_and(|s| (s.packed.w, s.packed.h) == render);
        let large_fits = self.large.as_ref().is_some_and(|l| (l.scene.w, l.scene.h) == output);
        if small_fits && large_fits {
            return Some(());
        }
        let small = if small_fits { None } else { self.small.take() };
        let large = if large_fits { None } else { self.large.take() };
        self.old.keep(self.frames, Some((small, large)));
        self.stale = [true; SLOTS];
        let gpu = &self.gpu;
        let (packed, hdr) = (vk::Format::R32_UINT, vk::Format::R16G16B16A16_SFLOAT);
        type U = vk::ImageUsageFlags;
        let kept = U::SAMPLED | U::STORAGE | U::TRANSFER_DST;
        if !small_fits {
            let make = |format| Image::new(gpu, render.0, render.1, format, kept);
            self.small = Some(Small { packed: make(packed)?, motion: make(hdr)?, trust: make(hdr)?, luma: [make(packed)?, make(packed)?] });
        }
        if !large_fits {
            let make = |usage| Image::new(gpu, output.0, output.1, hdr, usage);
            self.large = Some(Large { history: [make(kept)?, make(kept)?], scene: make(kept | U::TRANSFER_SRC)?, sharp: make(U::STORAGE | U::TRANSFER_SRC)? });
        }
        self.reset = true;

        say!(INFO, "SGSR 2: {}x{} to {}x{}", render.0, render.1, output.0, output.1);
        Some(())
    }

    /// Has a slot's sets name our own images.
    fn bind_ours(&self, slot: usize) -> Option<()> {
        let (small, large) = (self.small.as_ref()?, self.large.as_ref()?);
        let exact = |i: &Image| Bind::Texture(self.samplers.exact.raw, i.view());
        let smooth = |i: &Image| Bind::Texture(self.samplers.smooth.raw, i.view());
        let storage = |i: &Image| Bind::Storage(i.view());
        let ([convert, activate, upscale], now) = (self.sets[slot], slot % 2);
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
            (upscale, 1, smooth(&large.history[before])),
            (upscale, 2, smooth(&small.trust)),
            (upscale, 3, exact(&small.packed)),
            (upscale, 4, storage(&large.history[now])),
            (upscale, 5, storage(&large.scene)),
        ]);
        if let Some(s) = &self.sharpen {
            bind(&self.gpu, &[(s.sets[slot], 0, exact(&large.scene)), (s.sets[slot], 1, storage(&large.sharp))]);
        }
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
        let render = job.render_size().ok_or("sgsr2_empty_frame")?;
        self.resize(render, (job.out_w, job.out_h)).ok_or("sgsr2_alloc_failed")?;
        let inputs = Inputs::new(&self.gpu, views, job, true).ok_or("sgsr2_view_failed")?;
        let slot = self.frames as usize % SLOTS;
        self.old.tidy(self.frames);
        if std::mem::take(&mut self.stale[slot]) {
            self.bind_ours(slot);
        }
        let (Some(small), Some(large)) = (&mut self.small, &mut self.large) else { return Err("sgsr2_alloc_failed".into()) };
        let cmd = Commands { gpu: &self.gpu, raw };

        let now = slot % 2;
        let before = now ^ 1;
        cmd.clear_if_fresh(&mut self.empty, Use::READ);
        let reset = std::mem::take(&mut self.reset) || !large.history[before].ready || !small.luma[before].ready || job.flag(flag::RESET);
        cmd.clear_if_fresh(&mut small.luma[before], Use::READ);
        cmd.clear_if_fresh(&mut large.history[before], Use::READ);

        let [convert, activate, upscale] = self.sets[slot];
        let empty = self.empty.view();
        let game = |view| Bind::Texture(self.samplers.exact.raw, view);
        let maybe = |view: Option<_>| game(view.unwrap_or(empty));
        let mut writes = vec![
            (convert, 1, game(inputs.color)),
            (convert, 2, maybe(inputs.depth)),
            (convert, 3, maybe(inputs.motion)),
            (convert, 4, maybe(inputs.reactive)),
            (convert, 5, maybe(inputs.exposure)),
            (upscale, 6, maybe(inputs.exposure)),
        ];
        writes.extend(self.sharpen.iter().map(|s| (s.sets[slot], 2, maybe(inputs.exposure))));
        bind(&self.gpu, &writes);
        inputs.take(&cmd);

        let sharpness = if job.sharpness.is_finite() { job.sharpness.clamp(0.0, 1.0) } else { 0.0 };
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
            flags: p.flags,
            color_origin: p.color_origin,
            depth_origin: p.depth_origin,
            motion_origin: p.motion_origin,
            reactive_origin: p.reactive_origin,
            sharpness,
            pad: [0.0; 2],
        };
        self.settings[slot].write(0, bytes(&settings));
        self.timer.begin(&cmd);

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
        cmd.write_next(&large.history[now], Use::READ);
        cmd.write_next(&large.scene, Use::copied_or_read());
        cmd.run(&self.upscale, upscale, &[], job.out_w, job.out_h);
        large.history[now].ready = true;
        large.scene.ready = true;
        cmd.change(large.history[now].raw(), Use::WRITE, Use::READ);

        let mut how = "ok_sgsr2_3pass";
        let mut picture = &large.scene;
        if let Some(s) = self.sharpen.as_ref().filter(|_| sharpness >= 0.01) {
            cmd.change(large.scene.raw(), Use::WRITE, Use::READ);
            cmd.write_next(&large.sharp, Use::COPY_FROM);
            cmd.run(&s.pass, s.sets[slot], bytes(&p), job.out_w, job.out_h);
            large.sharp.ready = true;
            // the next frame expects to find it the way a copy leaves it
            cmd.change(large.scene.raw(), Use::READ, Use::COPY_FROM);
            picture = &large.sharp;
            how = "ok_sgsr2_rcas";
        }
        hand_over(&cmd, picture, Use::WRITE, job);
        inputs.give_back(&cmd);
        self.timer.end(&cmd);
        self.frames += 1;
        Ok(Done { gpu_us: self.timer.last_us, frames: self.frames, how: how.into() })
    }
}
