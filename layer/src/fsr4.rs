//! What the two versions of FSR 4.1 have in common. Both are a small neural network, run as
//! compute shaders, that always works at 1920x1080: a first pass (the prepass) lines the frame up
//! with the last ones, the network decides how to blend them, and a last pass (the postpass) does
//! it. For any other output size, the finished picture is scaled.
//!
//! The network itself, its weights and how its shaders are bound differ: see `fsr4_lite` and
//! `fsr4_full`.

use crate::gpu::{Commands, Gpu, Image, Rect, Timer, Use, Views};
use crate::inputs::{hand_over, pre_exposure, Done, Inputs, Job, Reason, Steady};
use neuralscale_proto::flag;
use crate::upscaler::Engine;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

pub const OUT_W: u32 = 1920;
pub const OUT_H: u32 = 1080;

/// What the prepass and postpass shaders need to know.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Settings {
    inv_size: [f32; 2],
    scale: [f32; 2],
    inv_scale: [f32; 2],
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    size: [f32; 2],
    render: [f32; 2],
    jitter_cancel: [f32; 2],
    width: u32,
    height: u32,
    reset: u32,
    render_w: u32,
    render_h: u32,
    exposure: f32,
    last_exposure: f32,
    /// Has to stay 0: with the shaders' own sharpening on, the picture isn't converted back to
    /// linear light and comes out grey.
    sharpen: u32,
    sharpness: f32,
    pad: f32,
}

/// What the shader that measures how bright the frame is needs to know.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Meter {
    mips: u32,
    groups: u32,
    offset: [u32; 2],
    inv_size: [f32; 2],
    exposure: f32,
    pad: f32,
}

const _: () = assert!(size_of::<Settings>() == 104 && size_of::<Meter>() == 32);

/// The images both networks work with. They stay in the general layout.
pub struct Images {
    pub history: Image,
    /// The history, moved to where things are now.
    pub moved: Image,
    /// What the network wants to remember for the next frame.
    pub recurrent: Image,
    /// The brightness meter's scratch space.
    pub counter: Image,
    pub mip: Image,
    /// This frame's exposure and the last one's, one pixel each.
    pub exposure: Image,
    pub out: Image,
}

impl Images {
    fn new(gpu: &Arc<Gpu>) -> Option<Self> {
        type U = vk::ImageUsageFlags;
        type F = vk::Format;
        let image = |w, h, format, more| Image::new(gpu, w, h, format, U::SAMPLED | U::STORAGE | U::TRANSFER_DST | more);
        let none = U::empty();
        Some(Self {
            history: image(OUT_W, OUT_H, F::R16G16B16A16_SFLOAT, none)?,
            moved: image(OUT_W, OUT_H, F::R16G16B16A16_SFLOAT, none)?,
            recurrent: image(OUT_W, OUT_H, F::R8G8B8A8_UNORM, none)?,
            counter: image(1, 1, F::R32_UINT, none)?,
            mip: image(OUT_W.div_ceil(16), OUT_H.div_ceil(16), F::R32_SFLOAT, none)?,
            exposure: image(2, 1, F::R32_SFLOAT, U::TRANSFER_SRC)?,
            out: image(OUT_W, OUT_H, F::R16G16B16A16_SFLOAT, U::TRANSFER_SRC)?,
        })
    }

    fn clear(&self, cmd: &Commands) {
        for image in [&self.history, &self.moved, &self.recurrent, &self.counter, &self.mip, &self.exposure, &self.out] {
            cmd.change(image.raw(), Use::FRESH, Use::CLEAR);
            cmd.fill_image(image, Use::CLEAR, if std::ptr::eq(image, &self.exposure) { 1.0 } else { 0.0 });
        }
    }
}

/// The game's picture.
#[derive(Clone, Copy)]
pub struct Color {
    pub view: vk::ImageView,
    pub image: vk::Image,
    pub format: vk::Format,
}

/// One frame, as the network gets it.
#[derive(Clone, Copy)]
pub struct Shot {
    pub color: Color,
    pub depth: vk::ImageView,
    pub motion: vk::ImageView,
    /// Where the finished picture goes: `Images::out`, or straight into the game's image.
    pub out: vk::ImageView,
    pub render: (u32, u32),
    pub settings: Settings,
    pub meter: Meter,
    /// Measure how bright the frame is first.
    pub measure: bool,
}

impl Shot {
    /// The same frame, but with a copy of the game's picture.
    pub fn with_color(self, view: vk::ImageView) -> Self { Self { color: Color { view, ..self.color }, ..self } }
}

pub trait Network: Sized {
    /// The least the game may draw at.
    const LEAST: (u32, u32);
    /// For the reasons in the status file.
    const TAG: &'static str;

    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason>;

    /// Runs once, ahead of the first frame.
    fn prepare(&mut self, _cmd: &Commands) {}

    /// Runs every pass. Says how, for the status file.
    fn run(&mut self, cmd: &Commands, timer: &mut Timer, images: &Images, shot: &Shot) -> Reason;

    /// Another upscaler has been at work since the last frame.
    fn forget(&mut self) {}

    /// Whether the last frame went through the NPU and how many microseconds that took, if the
    /// network can use one.
    fn npu(&self) -> Option<(bool, u32)> { None }
}

pub struct Fsr4<N> {
    timer: Timer,
    images: Images,
    steady: Steady,
    network: N,
    /// The images have been cleared and the network prepared.
    started: bool,
    reset: bool,
    /// The exposure image holds something other than ones.
    exposed: bool,
    last_exposure: f32,
    frames: u64,
    gpu: Arc<Gpu>,
}

/// Formats the shaders can write a finished picture in.
fn writable(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R16G16B16A16_SFLOAT | F::B10G11R11_UFLOAT_PACK32 | F::R32G32B32A32_SFLOAT | F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32
    )
}

impl<N: Network> Engine for Fsr4<N> {
    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        let network = N::new(gpu, assets)?;
        let images = Images::new(gpu).ok_or_else(|| format!("{}_img_alloc", N::TAG))?;
        Ok(Self {
            timer: Timer::new(gpu),
            images,
            steady: Steady::default(),
            network,
            started: false,
            reset: true,
            exposed: false,
            last_exposure: 0.0,
            frames: 0,
            gpu: gpu.clone(),
        })
    }

    fn reset(&mut self) {
        self.reset = true;
        self.steady.forget();
        self.network.forget();
    }

    fn upscale(&mut self, views: &mut Views, raw: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
        let render = (job.frame.render_w, job.frame.render_h);
        if render.0 < N::LEAST.0 || render.1 < N::LEAST.1 || render.0 > OUT_W || render.1 > OUT_H {
            return Err(format!("{}_res_unsupported", N::TAG).into());
        }
        // these shaders always start at a corner
        if [&job.frame.color, &job.frame.depth, &job.frame.motion].iter().any(|i| i.origin() != 0) {
            return Err(format!("{}_offset_unsupported", N::TAG).into());
        }
        let inputs = Inputs::new(&self.gpu, views, job, false);
        let Some((Inputs { color, depth: Some(depth), motion: Some(motion), .. }, inputs)) = inputs.as_ref().map(|i| (i, i)) else {
            return Err(format!("{}_view_fail", N::TAG).into());
        };
        // Written straight into the game's image when it's the right size, which saves a copy.
        let place = &job.frame.output;
        let direct = (job.out_w, job.out_h) == (OUT_W, OUT_H) && job.output_writable && writable(job.output.format) && (place.x, place.y) == (0, 0);
        let direct = if direct { views.get(&self.gpu, job.output.image, job.output.format, vk::ImageAspectFlags::COLOR) } else { None };

        let gpu = self.gpu.clone();
        let cmd = Commands { gpu: &gpu, raw };
        self.timer.begin(&cmd);
        if !self.started {
            self.images.clear(&cmd);
            self.network.prepare(&cmd);
            cmd.wait(Use::CLEAR, Use::SHADER);
        }
        let reset = std::mem::take(&mut self.reset) | !std::mem::replace(&mut self.started, true) | job.flag(flag::RESET);
        inputs.take(&cmd);
        let layout = place.layout_or(vk::ImageLayout::GENERAL);
        if direct.is_some() {
            cmd.change(job.output.image, Use::game(layout), Use::WRITE);
        }
        let measure = self.expose(&cmd, job, reset);

        let shot = self.shot(job, (Color { view: *color, image: job.color.image, format: job.color.format }, *depth, *motion, direct.unwrap_or(self.images.out.view())), render, reset, measure);
        cmd.wait(Use::game_wrote(vk::ImageLayout::GENERAL), Use::SHADER);
        let how = self.network.run(&cmd, &mut self.timer, &self.images, &shot);

        if direct.is_some() {
            cmd.change(job.output.image, Use::WRITE, Use::game(layout));
        } else {
            hand_over(&cmd, &self.images.out, job);
            cmd.change(self.images.out.raw(), Use::COPY_FROM, Use::WRITE);
        }
        inputs.give_back(&cmd);
        self.timer.end(&cmd);
        self.frames += 1;
        Ok(Done { gpu_us: self.timer.last_us, frames: self.frames, how })
    }

    fn npu(&self) -> Option<(bool, u32)> { self.network.npu() }
}

impl<N: Network> Fsr4<N> {
    /// Fills in the exposure image with what the game gave. True if the frame has to be measured
    /// instead: that's only for HDR without any exposure of its own, or when it's asked for.
    fn expose(&mut self, cmd: &Commands, job: &Job, reset: bool) -> bool {
        let ours = &self.images.exposure;
        let forced = job.flag(flag::AUTO_EXPOSURE);
        if let Some(given) = job.exposure.known().filter(|_| !forced) {
            let layout = job.frame.exposure.layout_or(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            cmd.change(given.image, Use::game_wrote(layout), Use::COPY_FROM);
            cmd.change(ours.raw(), Use::SHADER_OR_CLEAR, Use::COPY_WITHIN);
            if !reset {
                cmd.copy_pixel(ours, 0, 1);
                cmd.change(ours.raw(), Use::COPY_WITHIN, Use::COPY_WITHIN);
            }
            cmd.copy(given.image, Rect::of(1, 1), ours.raw(), vk::ImageLayout::GENERAL, Rect::of(if reset { 2 } else { 1 }, 1));
            cmd.change(given.image, Use::COPY_FROM, Use::game(layout));
            cmd.change(ours.raw(), Use::CLEAR, Use::READ.in_layout(vk::ImageLayout::GENERAL));
            self.exposed = true;
            return false;
        }
        let own_value = pre_exposure(job.frame).is_some_and(|e| (e - 1.0).abs() > 1e-3);
        let measure = forced || (job.flag(flag::HDR) && !own_value);
        if !measure && self.exposed {
            cmd.change(ours.raw(), Use::SHADER_OR_CLEAR, Use::CLEAR);
            cmd.fill_image(ours, Use::CLEAR, 1.0);
            cmd.wait(Use::CLEAR, Use::READ);
        }
        self.exposed = measure;
        measure
    }

    fn shot(&mut self, job: &Job, views: (Color, vk::ImageView, vk::ImageView, vk::ImageView), render: (u32, u32), reset: bool, measure: bool) -> Shot {
        let (color, depth, motion, out) = views;
        let (w, h) = (OUT_W as f32, OUT_H as f32);
        let (rw, rh) = (render.0 as f32, render.1 as f32);
        let scale = [w / rw, h / rh];
        let read = self.steady.motion(job, render, reset);
        let exposure = pre_exposure(job.frame).unwrap_or(1.0);
        let last_exposure = std::mem::replace(&mut self.last_exposure, exposure);
        Shot {
            color,
            depth,
            motion,
            out,
            render,
            settings: Settings {
                inv_size: [1.0 / w, 1.0 / h],
                scale,
                inv_scale: scale.map(|s| 1.0 / s),
                jitter: [job.frame.jitter_x, job.frame.jitter_y],
                mv_scale: read.scale,
                size: [w, h],
                render: [rw, rh],
                jitter_cancel: read.jitter_cancel,
                width: OUT_W,
                height: OUT_H,
                reset: reset.into(),
                render_w: render.0,
                render_h: render.1,
                exposure,
                last_exposure: if reset || last_exposure <= 0.0 { exposure } else { last_exposure },
                sharpen: 0,
                sharpness: 0.0,
                pad: 0.0,
            },
            meter: Meter {
                mips: render.0.max(render.1).ilog2().min(12),
                groups: render.0.div_ceil(64) * render.1.div_ceil(64),
                offset: [0; 2],
                inv_size: [1.0 / rw, 1.0 / rh],
                exposure,
                pad: 0.0,
            },
            measure,
        }
    }
}
