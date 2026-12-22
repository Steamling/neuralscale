//! What a game hands over each frame, made ready for the shaders, and the numbers SGSR 2 and
//! FSR 3 both work out from it.

use crate::gpu::{self, Commands, Gpu, Image, Sampler, Use, Views};
use crate::proto::{self, Frame, ImageRef};
use ash::vk;
use std::sync::Arc;

/// An image of the game's, with its format already looked up.
#[derive(Clone, Copy)]
pub struct Picture {
    pub image: vk::Image,
    pub format: vk::Format,
}

impl Picture {
    /// The image, if there is one and its format is known.
    fn known(self) -> Option<Self> {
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
    pub output: vk::Image,
    pub out_w: u32,
    pub out_h: u32,
    /// The user's setting, 0 to 1, or anything else for the upscaler's own default.
    pub sharpness: f32,
    /// Finds the format of an image the game created, for the ones it sends without.
    pub format_of: &'a dyn Fn(vk::Image) -> vk::Format,
}

impl Job<'_> {
    /// The size the game drew at, never more than the image holds. None if there's nothing to do.
    pub fn render_size(&self) -> Option<(u32, u32)> {
        let size = |asked: u32, have: u32| if asked == 0 || (have != 0 && asked > have) { have } else { asked };
        let (w, h) = (size(self.frame.render_w, self.color_w), size(self.frame.render_h, self.color_h));
        (w != 0 && h != 0 && self.out_w != 0 && self.out_h != 0).then_some((w, h))
    }
}

/// What came out of it.
pub struct Done {
    pub gpu_us: u32,
    pub frames: u64,
    pub how: &'static str,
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

/// The game's images as the shaders see them. Images it didn't give are stood in for by an empty
/// one, and the shader is told not to use them.
pub struct Inputs {
    pub color: vk::ImageView,
    pub depth: vk::ImageView,
    pub motion: vk::ImageView,
    pub reactive: vk::ImageView,
    pub exposure: vk::ImageView,
    pub has_depth: bool,
    pub has_reactive: bool,
    pub has_exposure: bool,
    /// The images that have to change layout for us, and back again afterwards.
    borrowed: Vec<(vk::Image, vk::ImageAspectFlags, vk::ImageLayout)>,
}

impl Inputs {
    /// None if the color image can't be viewed, since there's no upscaling without it.
    pub fn new(gpu: &Arc<Gpu>, views: &mut Views, empty: &Image, job: &Job) -> Option<Self> {
        let color_bit = vk::ImageAspectFlags::COLOR;
        let frame = job.frame;
        let color = views.get(gpu, job.color.image, job.color.format, color_bit)?;
        let motion = job.motion.known().and_then(|m| views.get(gpu, m.image, m.format, color_bit));
        let depth = job.depth.known().and_then(|d| {
            let aspect = if has_depth_aspect(d.format) { vk::ImageAspectFlags::DEPTH } else { color_bit };
            views.get(gpu, d.image, d.format, aspect)
        });
        let mut optional = |given: &ImageRef| {
            use vk::Handle;
            let image = vk::Image::from_raw(given.image);
            if image == vk::Image::null() {
                return None;
            }
            let mut format = vk::Format::from_raw(given.format);
            if format == vk::Format::UNDEFINED {
                format = (job.format_of)(image);
            }
            if given.view != 0 {
                return Some(vk::ImageView::from_raw(given.view));
            }
            Picture { image, format }.known().and_then(|p| views.get(gpu, p.image, p.format, color_bit))
        };
        let reactive = optional(&frame.reactive);
        let exposure = optional(&frame.exposure);

        let readable = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let mut borrowed = Vec::with_capacity(5);
        let mut borrow = |yes: bool, image: vk::Image, aspect, layout| {
            if yes && layout != readable {
                borrowed.push((image, aspect, layout));
            }
        };
        let raw = |r: &ImageRef| <vk::Image as vk::Handle>::from_raw(r.image);
        borrow(true, job.color.image, color_bit, frame.color.layout_or(vk::ImageLayout::GENERAL));
        borrow(job.motion.image != vk::Image::null(), job.motion.image, color_bit, frame.motion.layout_or(vk::ImageLayout::GENERAL));
        borrow(depth.is_some(), job.depth.image, barrier_aspect(job.depth.format), frame.depth.layout_or(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL));
        borrow(reactive.is_some(), raw(&frame.reactive), color_bit, frame.reactive.layout_or(readable));
        borrow(exposure.is_some(), raw(&frame.exposure), color_bit, frame.exposure.layout_or(readable));

        let or_empty = |v: Option<vk::ImageView>| v.unwrap_or(empty.view());
        Some(Self {
            color,
            depth: or_empty(depth),
            motion: or_empty(motion),
            reactive: or_empty(reactive),
            exposure: or_empty(exposure),
            has_depth: depth.is_some(),
            has_reactive: reactive.is_some(),
            has_exposure: exposure.is_some(),
            borrowed,
        })
    }

    pub fn take(&self, cmd: &Commands) {
        for (image, aspect, layout) in &self.borrowed {
            cmd.change_aspect(*image, *aspect, Use::game_wrote(*layout), Use::READ);
        }
    }

    pub fn give_back(&self, cmd: &Commands) {
        for (image, aspect, layout) in &self.borrowed {
            cmd.change_aspect(*image, *aspect, Use::READ, Use::game(*layout));
        }
    }
}

/// The numbers the shaders need, in the order FSR 3's push constants have them.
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
    pub pad: u32,
}

const _: () = assert!(size_of::<Params>() == 72);

/// Works out `Params`. It remembers the last frame's jitter, for games whose motion vectors
/// include it.
#[derive(Default)]
pub struct Steady {
    last_jitter: Option<[f32; 2]>,
}

impl Steady {
    pub fn forget(&mut self) { self.last_jitter = None; }

    pub fn params(&mut self, job: &Job, inputs: &Inputs, render: (u32, u32), reset: bool, sharpness: f32) -> Params {
        let f = job.frame;
        let (rw, rh) = render;
        let display_mv = f.flags & proto::FLAG_DISPLAY_RES_MV != 0;
        let (mv_w, mv_h) = if display_mv { (job.out_w, job.out_h) } else { (rw, rh) };
        let scale = |s: f32, size: u32| (if s != 0.0 { s } else { 1.0 }) / size as f32;

        let jitter = [f.jitter_x, f.jitter_y];
        let jitter_cancel = match self.last_jitter.replace(jitter) {
            Some(last) if f.flags & proto::FLAG_MV_JITTERED != 0 && !reset => [(last[0] - jitter[0]) / rw as f32, (last[1] - jitter[1]) / rh as f32],
            _ => [0.0; 2],
        };
        let flag = |on: bool, bit: u32| u32::from(on) << bit;
        Params {
            jitter,
            mv_scale: [scale(f.mv_scale_x, mv_w), scale(f.mv_scale_y, mv_h)],
            jitter_cancel,
            exposure: if f.pre_exposure.is_finite() && f.pre_exposure > 1e-4 { f.pre_exposure } else { 1.0 },
            sharpness,
            render: [rw, rh],
            output: [job.out_w, job.out_h],
            flags: flag(inputs.has_depth, 0)
                | flag(f.flags & proto::FLAG_DEPTH_INVERTED != 0, 1)
                | flag(display_mv, 2)
                | flag(reset, 3)
                | flag(inputs.has_reactive, 4)
                | flag(inputs.has_exposure, 5),
            color_origin: f.color.origin(),
            depth_origin: f.depth.origin(),
            motion_origin: f.motion.origin(),
            reactive_origin: f.reactive.origin(),
            pad: 0,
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

/// Copies the finished picture into the game's image, wherever in it the game wants it.
pub fn hand_over(cmd: &Commands, picture: &Image, job: &Job) {
    let to = &job.frame.output;
    let layout = to.layout_or(vk::ImageLayout::GENERAL);
    cmd.change(picture.raw(), Use::WRITE, Use::COPY_FROM);
    cmd.change(job.output, Use::game(layout), Use::COPY_TO);
    cmd.copy(picture.raw(), job.output, i32::from(to.x), i32::from(to.y), job.out_w, job.out_h);
    cmd.change(job.output, Use::COPY_TO, Use::game(layout));
}
