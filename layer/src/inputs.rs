//! What a game hands over each frame, made ready for the shaders, and the numbers the upscalers
//! work out from it.

use crate::gpu::{self, Commands, Gpu, Image, Rect, Sampler, Use, Views};
use neuralscale_proto::{flag, Frame, ImageRef};
use ash::vk;
use std::borrow::Cow;
use std::sync::Arc;

/// An image of the game's, with its format already looked up.
#[derive(Clone, Copy)]
pub struct Picture {
    pub image: vk::Image,
    pub format: vk::Format,
}

impl Picture {
    /// The image, if there is one and its format is known.
    pub fn known(self) -> Option<Self> {
        (self.image != vk::Image::null() && self.format != vk::Format::UNDEFINED).then_some(self)
    }
}

/// One frame to upscale.
pub struct Job<'a> {
    pub frame: &'a Frame,
    pub color: Picture,
    pub color_w: u32,
    pub color_h: u32,
    pub depth: Picture,
    pub motion: Picture,
    pub reactive: Picture,
    pub exposure: Picture,
    pub output: Picture,
    /// Shaders can write straight into `output`.
    pub output_writable: bool,
    /// It can be drawn into.
    pub output_drawable: bool,
    pub out_w: u32,
    pub out_h: u32,
    /// The user's setting, 0 to 1, or anything else for the upscaler's own default.
    pub sharpness: f32,
}

impl Job<'_> {
    /// Whether a flag of the frame's is set.
    pub fn flag(&self, bit: u32) -> bool { self.frame.flags & bit != 0 }

    /// The size the game drew at, never more than the image holds. None if there's nothing to do.
    pub fn render_size(&self) -> Option<(u32, u32)> {
        let size = |asked: u32, have: u32| if asked == 0 || (have != 0 && asked > have) { have } else { asked };
        let (w, h) = (size(self.frame.render_w, self.color_w), size(self.frame.render_h, self.color_h));
        (w != 0 && h != 0 && self.out_w != 0 && self.out_h != 0).then_some((w, h))
    }
}

/// Why a frame couldn't be upscaled, in the short form the status file has.
pub type Reason = Cow<'static, str>;

/// What came out of it.
pub struct Done {
    pub gpu_us: u32,
    pub frames: u64,
    pub how: Reason,
}

fn has_depth_aspect(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(format, F::D16_UNORM | F::X8_D24_UNORM_PACK32 | F::D32_SFLOAT | F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT)
}

/// A barrier on a depth image has to name its stencil part too, if it has one.
fn barrier_aspect(format: vk::Format) -> vk::ImageAspectFlags {
    use vk::Format as F;
    match format {
        F::D16_UNORM_S8_UINT | F::D24_UNORM_S8_UINT | F::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        f if has_depth_aspect(f) => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// The game's images as the shaders see them, apart from the ones it didn't give.
pub struct Inputs {
    pub color: vk::ImageView,
    pub depth: Option<vk::ImageView>,
    pub motion: Option<vk::ImageView>,
    pub reactive: Option<vk::ImageView>,
    pub exposure: Option<vk::ImageView>,
    /// The images that have to change layout for us, and back again afterwards.
    borrowed: Vec<(vk::Image, vk::ImageAspectFlags, vk::ImageLayout)>,
    /// How we use them.
    used: Use,
}

impl Inputs {
    /// None if the color image can't be viewed, since there's no upscaling without it. Not every
    /// upscaler uses the `extras`, the reactive mask and the exposure.
    pub fn new(gpu: &Arc<Gpu>, views: &mut Views, job: &Job, extras: bool) -> Option<Self> {
        let color_bit = vk::ImageAspectFlags::COLOR;
        let frame = job.frame;
        let color = views.get(gpu, job.color.image, job.color.format, color_bit)?;
        let motion = job.motion.known().and_then(|m| views.get(gpu, m.image, m.format, color_bit));
        let depth = job.depth.known().and_then(|d| {
            let aspect = if has_depth_aspect(d.format) { vk::ImageAspectFlags::DEPTH } else { color_bit };
            views.get(gpu, d.image, d.format, aspect)
        });
        let mut extra = |given: &ImageRef, picture: Picture| {
            use vk::Handle;
            if !extras || picture.image == vk::Image::null() {
                return None;
            }
            if given.view != 0 {
                return Some(vk::ImageView::from_raw(given.view));
            }
            picture.known().and_then(|p| views.get(gpu, p.image, p.format, color_bit))
        };
        let reactive = extra(&frame.reactive, job.reactive);
        let exposure = extra(&frame.exposure, job.exposure);

        let readable = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let mut borrowed = Vec::with_capacity(5);
        let mut borrow = |yes: bool, image: vk::Image, aspect, layout| {
            if yes && layout != readable {
                borrowed.push((image, aspect, layout));
            }
        };
        borrow(true, job.color.image, color_bit, frame.color.layout_or(vk::ImageLayout::GENERAL));
        borrow(job.motion.image != vk::Image::null(), job.motion.image, color_bit, frame.motion.layout_or(vk::ImageLayout::GENERAL));
        borrow(depth.is_some(), job.depth.image, barrier_aspect(job.depth.format), frame.depth.layout_or(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL));
        borrow(reactive.is_some(), job.reactive.image, color_bit, frame.reactive.layout_or(readable));
        borrow(exposure.is_some(), job.exposure.image, color_bit, frame.exposure.layout_or(readable));
        Some(Self { color, depth, motion, reactive, exposure, borrowed, used: Use::READ })
    }

    /// The same, but read while drawing.
    pub fn for_drawing(self) -> Self { Self { used: Use::LOOK, ..self } }

    pub fn take(&self, cmd: &Commands) {
        for (image, aspect, layout) in &self.borrowed {
            cmd.change_aspect(*image, *aspect, Use::game_wrote(*layout), self.used);
        }
    }

    pub fn give_back(&self, cmd: &Commands) {
        for (image, aspect, layout) in &self.borrowed {
            cmd.change_aspect(*image, *aspect, self.used, Use::game(*layout));
        }
    }
}

/// The numbers most of the upscalers need, in the order their push constants have them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Params {
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub jitter_cancel: [f32; 2],
    pub exposure: f32,
    pub sharpness: f32,
    pub render: [u32; 2],
    pub output: [u32; 2],
    pub flags: u32,
    pub color_origin: u32,
    pub depth_origin: u32,
    pub motion_origin: u32,
    pub reactive_origin: u32,
    pub output_origin: u32,
}

const _: () = assert!(size_of::<Params>() == 72);

/// The frame's own exposure value, if the game gave one that makes sense.
pub fn pre_exposure(frame: &Frame) -> Option<f32> { Some(frame.pre_exposure).filter(|e| e.is_finite() && *e > 1e-4) }

/// How to read the game's motion vectors.
pub struct Motion {
    /// Turns them into a fraction of the picture.
    pub scale: [f32; 2],
    /// What to add to undo the camera jitter in them.
    pub jitter_cancel: [f32; 2],
}

/// Remembers the last frame's jitter, for games whose motion vectors include it.
#[derive(Default)]
pub struct Steady {
    last_jitter: Option<[f32; 2]>,
}

impl Steady {
    pub fn forget(&mut self) { self.last_jitter = None; }

    pub fn motion(&mut self, job: &Job, render: (u32, u32), reset: bool) -> Motion {
        let f = job.frame;
        let (rw, rh) = render;
        let (mv_w, mv_h) = if f.flags & flag::DISPLAY_RES_MV != 0 { (job.out_w, job.out_h) } else { render };
        let scale = |s: f32, size: u32| (if s != 0.0 { s } else { 1.0 }) / size as f32;
        let jitter = [f.jitter_x, f.jitter_y];
        let jitter_cancel = match self.last_jitter.replace(jitter) {
            Some(last) if f.flags & flag::MV_JITTERED != 0 && !reset => [(last[0] - jitter[0]) / rw as f32, (last[1] - jitter[1]) / rh as f32],
            _ => [0.0; 2],
        };
        Motion { scale: [scale(f.mv_scale_x, mv_w), scale(f.mv_scale_y, mv_h)], jitter_cancel }
    }
}

impl Params {
    pub fn new(steady: &mut Steady, job: &Job, inputs: &Inputs, render: (u32, u32), reset: bool, sharpness: f32) -> Self {
        let f = job.frame;
        let motion = steady.motion(job, render, reset);
        let flag = |on: bool, bit: u32| u32::from(on) << bit;
        Self {
            jitter: [f.jitter_x, f.jitter_y],
            mv_scale: motion.scale,
            jitter_cancel: motion.jitter_cancel,
            exposure: pre_exposure(f).unwrap_or(1.0),
            sharpness,
            render: [render.0, render.1],
            output: [job.out_w, job.out_h],
            flags: flag(inputs.depth.is_some(), 0)
                | flag(f.flags & flag::DEPTH_INVERTED != 0, 1)
                | flag(f.flags & flag::DISPLAY_RES_MV != 0, 2)
                | flag(reset, 3)
                | flag(inputs.reactive.is_some(), 4)
                | flag(inputs.exposure.is_some(), 5),
            color_origin: f.color.origin(),
            depth_origin: f.depth.origin(),
            motion_origin: f.motion.origin(),
            reactive_origin: f.reactive.origin(),
            output_origin: f.output.origin(),
        }
    }
}

/// The two ways the shaders read textures.
pub struct Samplers {
    pub smooth: Sampler,
    pub exact: Sampler,
}

impl Samplers {
    pub fn new(gpu: &Arc<Gpu>) -> Option<Self> {
        Some(Self { smooth: gpu::sampler(gpu, vk::Filter::LINEAR)?, exact: gpu::sampler(gpu, vk::Filter::NEAREST)? })
    }
}

/// Copies the finished picture into the game's image, wherever in it the game wants it, at the size
/// it wants. `made` is how it got there.
pub fn hand_over(cmd: &Commands, picture: &Image, made: Use, job: &Job) {
    let (to, given) = (job.output.image, &job.frame.output);
    let layout = given.layout_or(vk::ImageLayout::GENERAL);
    let place = Rect { x: given.x.into(), y: given.y.into(), w: job.out_w, h: job.out_h };
    cmd.change(picture.raw(), made, Use::COPY_FROM);
    cmd.change(to, Use::game(layout), Use::COPY_TO);
    cmd.copy(picture.raw(), Rect::of(picture.w, picture.h), to, Use::COPY_TO.layout, place);
    cmd.change(to, Use::COPY_TO, Use::game(layout));
}
