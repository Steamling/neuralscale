//! What a game hands over each frame, made ready for the shaders, and the numbers the upscalers
//! work out from it.

use crate::gpu::{self, bind, bytes, descriptor_sets, Bind, Commands, DescriptorPool, Gpu, Image, Old, Pass, Rect, Sampler, Use, Views, SLOTS, STORAGE, TEXTURE};
use neuralscale_proto::{flag, Frame, ImageRef};
use ash::vk;
use std::borrow::Cow;
use std::path::Path;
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
    pub depth: Picture,
    pub motion: Picture,
    pub reactive: Picture,
    pub exposure: Picture,
    pub output: Picture,
    /// Shaders can write straight into `output`.
    pub output_writable: bool,
    /// It can be drawn into.
    pub output_drawable: bool,
    /// How big the picture is, and is to become. None of it is ever 0, or more than the images hold.
    pub render: (u32, u32),
    pub out_w: u32,
    pub out_h: u32,
    /// The user's setting, 0 to 1, or anything else for the upscaler's own default.
    pub sharpness: f32,
}

impl Job<'_> {
    /// Whether a flag of the frame's is set.
    pub fn flag(&self, bit: u32) -> bool { self.frame.flags & bit != 0 }

    /// Where in the game's image the picture is.
    pub fn from(&self) -> Rect { Rect { x: self.frame.color.x.into(), y: self.frame.color.y.into(), w: self.render.0, h: self.render.1 } }

    /// Where in its other image the finished one goes.
    pub fn place(&self) -> Rect { Rect { x: self.frame.output.x.into(), y: self.frame.output.y.into(), w: self.out_w, h: self.out_h } }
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

/// Where our own exposure image gets its number from.
#[derive(Clone, Copy)]
enum Exposure {
    Given(vk::ImageView),
    Measured,
}

/// Color, motion, depth, reactive mask and exposure can all need a layout change.
/// Each has its own layout but the same pipeline stages, so they can travel together.
#[derive(Default)]
struct Borrowed {
    images: [(vk::Image, vk::ImageAspectFlags, vk::ImageLayout); 5],
    len: usize,
}

impl Borrowed {
    fn add(&mut self, image: vk::Image, aspect: vk::ImageAspectFlags, layout: vk::ImageLayout) {
        if layout == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL || self.images[..self.len].iter().any(|b| b.0 == image && b.1 == aspect) {
            return;
        }
        self.images[self.len] = (image, aspect, layout);
        self.len += 1;
    }

    fn change(&self, cmd: &Commands, from: Use, to: Use, take: bool) {
        if self.len == 0 { return }
        let mut barriers = [vk::ImageMemoryBarrier::default(); 5];
        for (dst, &(image, aspect, layout)) in barriers.iter_mut().zip(&self.images[..self.len]) {
            let (before, after) = if take { (from.in_layout(layout), to) } else { (from, to.in_layout(layout)) };
            *dst = Commands::barrier(image, aspect, before, after);
        }
        cmd.transitions(from, to, &barriers[..self.len]);
    }
}

/// The game's images as the shaders see them, apart from the ones it didn't give.
pub struct Inputs {
    pub color: vk::ImageView,
    pub depth: Option<vk::ImageView>,
    pub motion: Option<vk::ImageView>,
    pub reactive: Option<vk::ImageView>,
    pub exposure: Option<vk::ImageView>,
    /// What the game gave, if `exposure` is from our own `Meter`.
    metered: Option<Exposure>,
    /// The images that have to change layout for us, and back again afterwards.
    borrowed: Borrowed,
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
        let mut borrowed = Borrowed::default();
        let mut borrow = |yes: bool, image, aspect, layout| {
            if yes { borrowed.add(image, aspect, layout); }
        };
        borrow(true, job.color.image, color_bit, frame.color.layout_or(vk::ImageLayout::GENERAL));
        borrow(motion.is_some(), job.motion.image, color_bit, frame.motion.layout_or(vk::ImageLayout::GENERAL));
        borrow(depth.is_some(), job.depth.image, barrier_aspect(job.depth.format), frame.depth.layout_or(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL));
        borrow(reactive.is_some(), job.reactive.image, color_bit, frame.reactive.layout_or(readable));
        borrow(exposure.is_some(), job.exposure.image, color_bit, frame.exposure.layout_or(readable));
        Some(Self { color, depth, motion, reactive, exposure, metered: None, borrowed, used: Use::READ })
    }

    /// The same, but read while drawing.
    pub fn for_drawing(self) -> Self { Self { used: Use::LOOK, ..self } }

    /// The same, with an exposure of our own if the game leaves that to us. For those who need to know
    /// what it was a frame ago, too (`both`), it's always ours.
    pub fn metered(self, job: &Job, meter: &mut Meter, both: bool) -> Self {
        let metered = match self.exposure {
            given if meter.has_to_look(job, given.is_some()) => Exposure::Measured,
            Some(view) if both => Exposure::Given(view),
            _ => return self,
        };
        // the meter computes, whatever the upscaler does
        Self { exposure: Some(meter.image.view()), metered: Some(metered), used: Use::LOOK_OR_READ, ..self }
    }

    pub fn take(&self, cmd: &Commands) {
        self.borrowed.change(cmd, Use::game_wrote(self.used.layout), self.used, true);
    }

    pub fn give_back(&self, cmd: &Commands) {
        self.borrowed.change(cmd, self.used, Use::game(self.used.layout), false);
    }
}

/// The numbers most of the upscalers need, in the order their push constants have them.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Params {
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub jitter_cancel: [f32; 2],
    /// What the colors have to be multiplied by, times what's in the exposure image, if there is one.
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
    pub brighter: Brighter,
}

const _: () = assert!(size_of::<Params>() == 80);

/// What the game has multiplied the colors by already, if it said and that makes sense.
pub fn pre_exposure(frame: &Frame) -> Option<f32> { Some(frame.pre_exposure).filter(|e| e.is_finite() && *e > 1e-4) }

/// Whether that says anything. Games that don't care leave it at 1.
pub fn exposes(frame: &Frame) -> bool { pre_exposure(frame).is_some_and(|e| (e - 1.0).abs() > 1e-3) }

/// What brings the colors to where the upscalers expect them: around 1 for what's neither bright nor
/// dark. An exposure image says how far off the scene is, from before the game multiplied it by
/// anything. Without one, whatever the game multiplied it by was to get it there.
fn exposure(frame: &Frame, image: bool) -> f32 {
    let still_to_do = image || frame.flags & flag::NOT_EXPOSED != 0;
    pre_exposure(frame).filter(|_| still_to_do).map_or(1.0, |e| 1.0 / e)
}

/// How much brighter everything is than a frame ago, because the camera gets used to the light. What
/// we keep from the past has to follow, or it leaves trails.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Brighter {
    /// As we see it, but without what an exposure image says.
    pub seen: f32,
    /// The colors that the game gives us.
    pub game: f32,
}

/// What multiplied a frame's colors.
#[derive(Clone, Copy, PartialEq)]
struct Light {
    game: f32,
    ours: f32,
    image: bool,
}

impl Light {
    fn of(frame: &Frame, image: bool) -> Self {
        let game = pre_exposure(frame).filter(|_| frame.flags & flag::NOT_EXPOSED == 0).unwrap_or(1.0);
        Self { game, ours: exposure(frame, image), image }
    }

    fn since(self, before: Option<Self>) -> Brighter {
        // more than that at once isn't a camera getting used to something
        let change = |now: f32, before: f32| Some(now / before).filter(|c| (0.02..50.0).contains(c)).unwrap_or(1.0);
        match before {
            Some(b) if b.image == self.image => Brighter { seen: change(self.game * self.ours, b.game * b.ours), game: change(self.game, b.game) },
            _ => Brighter { seen: 1.0, game: 1.0 },
        }
    }
}

/// Where the camera was moved to, in pixels of the render. It's always within one, so anything a lot
/// larger is a mistake.
pub fn jitter(frame: &Frame) -> [f32; 2] { [frame.jitter_x, frame.jitter_y].map(|j| if j.abs() <= 16.0 { j } else { 0.0 }) }

/// How to read the game's motion vectors.
pub struct Motion {
    /// Turns them into a fraction of the picture.
    pub scale: [f32; 2],
    /// What to add to undo the camera jitter in them.
    pub jitter_cancel: [f32; 2],
}

/// Remembers the last frame's jitter, for games whose motion vectors include it, and its light.
#[derive(Default)]
pub struct Steady {
    last_jitter: Option<[f32; 2]>,
    last_light: Option<Light>,
}

impl Steady {
    pub fn forget(&mut self) { *self = Self::default(); }

    pub fn motion(&mut self, job: &Job, render: (u32, u32), reset: bool) -> Motion {
        let f = job.frame;
        let (rw, rh) = render;
        let (mv_w, mv_h) = if f.flags & flag::DISPLAY_RES_MV != 0 { (job.out_w, job.out_h) } else { render };
        let scale = |s: f32, size: u32| (if s != 0.0 && s.is_finite() { s } else { 1.0 }) / size as f32;
        let jitter = jitter(f);
        let jitter_cancel = match self.last_jitter.replace(jitter) {
            // The jitter moved everything by this much since the frame before, so it comes off.
            Some(last) if f.flags & flag::MV_JITTERED != 0 && !reset => [(jitter[0] - last[0]) / rw as f32, (jitter[1] - last[1]) / rh as f32],
            _ => [0.0; 2],
        };
        Motion { scale: [scale(f.mv_scale_x, mv_w), scale(f.mv_scale_y, mv_h)], jitter_cancel }
    }
}

impl Params {
    pub fn new(steady: &mut Steady, job: &Job, inputs: &Inputs, render: (u32, u32), reset: bool, sharpness: f32) -> Self {
        let f = job.frame;
        let motion = steady.motion(job, render, reset);
        let light = Light::of(f, inputs.exposure.is_some());
        let brighter = light.since(steady.last_light.replace(light).filter(|_| !reset));
        let flag = |on: bool, bit: u32| u32::from(on) << bit;
        Self {
            jitter: jitter(f),
            mv_scale: motion.scale,
            jitter_cancel: motion.jitter_cancel,
            exposure: light.ours,
            sharpness,
            render: [render.0, render.1],
            output: [job.out_w, job.out_h],
            flags: flag(inputs.depth.is_some(), 0)
                | flag(f.flags & flag::DEPTH_INVERTED != 0, 1)
                | flag(f.flags & flag::DISPLAY_RES_MV != 0, 2)
                | flag(reset, 3)
                | flag(inputs.reactive.is_some(), 4)
                | flag(inputs.exposure.is_some(), 5)
                | flag(inputs.metered.is_some(), 7),
            color_origin: f.color.origin(),
            depth_origin: f.depth.origin(),
            motion_origin: f.motion.origin(),
            reactive_origin: f.reactive.origin(),
            output_origin: f.output.origin(),
            brighter,
        }
    }
}

/// What the meter's shader needs to know.
#[repr(C)]
#[derive(Clone, Copy)]
struct Look {
    render: [u32; 2],
    at: u32,
    start_over: u32,
    undo: f32,
    given: u32,
}

/// Measures how bright the picture is, for games that leave that to the upscaler, and remembers what
/// the exposure was a frame ago. Its result takes the place of the game's own exposure image.
pub struct Meter {
    pass: Pass,
    _pool: DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    exact: Sampler,
    /// One pixel: what to multiply the colors by, now and a frame ago.
    image: Image,
    /// The game has said something about its exposure before.
    game_knows: bool,
}

impl Meter {
    pub fn new(gpu: &Arc<Gpu>, assets: &Path) -> Option<Self> {
        let pass = Pass::new(gpu, &assets.join("measure.spv"), &[TEXTURE, TEXTURE, STORAGE], size_of::<Look>())?;
        let (pool, sets) = descriptor_sets(gpu, SLOTS as u32, &[(TEXTURE, 2 * SLOTS as u32), (STORAGE, SLOTS as u32)], &[pass.set(); SLOTS])?;
        let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE;
        Some(Self { pass, _pool: pool, sets, exact: gpu::sampler(gpu, vk::Filter::NEAREST)?, image: Image::new(gpu, 1, 1, vk::Format::R16G16B16A16_SFLOAT, usage)?, game_knows: false })
    }

    /// Whether the exposure is for us to find out: if the game says so, or if it never says anything.
    /// Without HDR, it's all where it should be already.
    fn has_to_look(&mut self, job: &Job, given: bool) -> bool {
        self.game_knows |= given || exposes(job.frame);
        job.flag(flag::HDR) && (job.flag(flag::AUTO_EXPOSURE) || !self.game_knows)
    }

    /// Does its part for this frame, once the game's images are ready to be read. `then` is how the
    /// upscaler reads the result, and `frame` counts up.
    pub fn run(&mut self, cmd: &Commands, job: &Job, inputs: &Inputs, reset: bool, then: Use, frame: u64) {
        let Some(from) = inputs.metered else {
            // too long ago to go by the next time
            self.image.ready = false;
            return;
        };
        let given = if let Exposure::Given(view) = from { Some(view) } else { None };
        let game = |view| Bind::Texture(self.exact.raw, view);
        let set = self.sets[frame as usize % SLOTS];
        bind(cmd.gpu, &[(set, 0, game(inputs.color)), (set, 1, game(given.unwrap_or(inputs.color))), (set, 2, Bind::Storage(self.image.view()))]);
        let look = Look { render: job.render.into(), at: job.frame.color.origin(), start_over: (reset || !self.image.ready).into(), undo: exposure(job.frame, true), given: given.is_some().into() };
        cmd.change(self.image.raw(), then.of(self.image.ready), Use::SHADER);
        cmd.dispatch(&self.pass, set, bytes(&look), 1, 1);
        cmd.change(self.image.raw(), Use::WRITE, then);
        self.image.ready = true;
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

/// How big the images that hold a render have to be, going by one there is. Games with a dynamic
/// resolution change the size of theirs all the time, so these only ever grow.
pub fn room(had: Option<&Image>, render: (u32, u32)) -> (u32, u32) {
    let had = had.map_or((0, 0), Image::size);
    (had.0.max(render.0), had.1.max(render.1))
}

/// Formats a compute shader can write a finished picture in.
fn writable(format: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        format,
        F::R16G16B16A16_SFLOAT | F::B10G11R11_UFLOAT_PACK32 | F::R32G32B32A32_SFLOAT | F::R8G8B8A8_UNORM | F::B8G8R8A8_UNORM | F::A2B10G10R10_UNORM_PACK32 | F::A2R10G10B10_UNORM_PACK32
    )
}

/// Where the finished picture goes.
#[derive(Clone, Copy)]
pub struct Target {
    pub view: vk::ImageView,
    /// Where in the image it starts, the way the shaders read it.
    pub origin: u32,
    /// It's the game's own image, not one of ours.
    pub direct: bool,
}

/// Finds a place for the finished picture. The game's own image is best, because every copy goes
/// through the memory twice. But not every game's image can be written by a shader or drawn into,
/// and then there's one of ours, which is copied over after.
pub struct Targets {
    /// `Use::WRITE` or `Use::DRAW`.
    how: Use,
    ours: Option<Image>,
    old: Old<Image>,
}

impl Targets {
    pub const FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;

    /// For compute shaders.
    pub fn written() -> Self { Self { how: Use::WRITE, ours: None, old: Old::default() } }
    /// For drawings.
    pub fn drawn() -> Self { Self { how: Use::DRAW, ours: None, old: Old::default() } }

    /// `direct` is whether the shaders can work in the game's image as far as they're concerned,
    /// `size` is how big ours has to be if not, and `frame` counts up.
    pub fn pick(&mut self, gpu: &Arc<Gpu>, views: &mut Views, job: &Job, direct: bool, size: (u32, u32), frame: u64) -> Option<Target> {
        self.old.tidy(frame);
        let drawn = self.how.layout == Use::DRAW.layout;
        let can = if drawn { job.output_drawable } else { job.output_writable && writable(job.output.format) };
        // a picture can't be read and written at once
        let can = can && direct && job.output.image != job.color.image;
        let theirs = job.output.known().filter(|_| can).and_then(|o| views.get(gpu, o.image, o.format, vk::ImageAspectFlags::COLOR));
        if let Some(view) = theirs {
            self.old.keep(frame, self.ours.take());
            return Some(Target { view, origin: job.frame.output.origin(), direct: true });
        }
        if !self.ours.as_ref().is_some_and(|o| (o.w, o.h) == size) {
            self.old.keep(frame, self.ours.take());
            let usage = if drawn { vk::ImageUsageFlags::COLOR_ATTACHMENT } else { vk::ImageUsageFlags::STORAGE };
            self.ours = Some(Image::new(gpu, size.0, size.1, Self::FORMAT, usage | vk::ImageUsageFlags::TRANSFER_SRC)?);
        }
        Some(Target { view: self.ours.as_ref()?.view(), origin: 0, direct: false })
    }

    /// Gets it ready for the last pass.
    pub fn open(&self, cmd: &Commands, job: &Job, target: &Target) {
        match &self.ours {
            Some(ours) if !target.direct => cmd.change(ours.raw(), Use::COPY_FROM.of(ours.ready), self.how),
            _ => cmd.change(job.output.image, Use::game(layout(job)), self.how),
        }
    }

    /// Gives the game its image back, with the picture in it.
    pub fn close(&mut self, cmd: &Commands, job: &Job, target: &Target) {
        let (to, layout) = (job.output.image, layout(job));
        match &mut self.ours {
            Some(ours) if !target.direct => {
                ours.ready = true;
                cmd.change(ours.raw(), self.how, Use::COPY_FROM);
                cmd.change(to, Use::game(layout), Use::COPY_TO);
                cmd.copy(ours.raw(), Rect::of(ours.w, ours.h), to, Use::COPY_TO.layout, job.place());
                cmd.change(to, Use::COPY_TO, Use::game(layout));
            }
            _ => cmd.change(to, self.how, Use::game(layout)),
        }
    }
}

/// The layout the game's image is in, and has to be in again afterwards.
fn layout(job: &Job) -> vk::ImageLayout { job.frame.output.layout_or(vk::ImageLayout::GENERAL) }

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_inputs_change_layout_once() {
        use vk::Handle;
        let mut borrowed = Borrowed::default();
        let color = vk::ImageAspectFlags::COLOR;
        borrowed.add(vk::Image::from_raw(1), color, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(borrowed.len, 0);
        for id in [1, 1, 2, 3, 4, 5] {
            borrowed.add(vk::Image::from_raw(id), color, vk::ImageLayout::GENERAL);
        }
        assert_eq!(borrowed.len, 5);
        assert_eq!(borrowed.images.map(|b| b.0.as_raw()), [1, 2, 3, 4, 5]);
    }

    #[test]
    fn the_past_follows_the_light() {
        let of = |pre_exposure, flags, image| Light::of(&Frame { pre_exposure, flags, ..Default::default() }, image);
        let since = |now: Light, before| now.since(Some(before));
        // a game that does it all itself, and is half as bright as before
        assert_eq!(since(of(0.5, 0, false), of(1.0, 0, false)), Brighter { seen: 0.5, game: 0.5 });
        // the exposure image is from before that, so for us nothing has changed
        assert_eq!(since(of(0.5, 0, true), of(1.0, 0, true)), Brighter { seen: 1.0, game: 0.5 });
        // Intel's number is for us to use
        assert_eq!(since(of(1.0 / 0.25, flag::NOT_EXPOSED, false), of(1.0 / 0.5, flag::NOT_EXPOSED, false)), Brighter { seen: 0.5, game: 1.0 });
        let same = Brighter { seen: 1.0, game: 1.0 };
        assert_eq!(of(0.5, 0, false).since(None), same);
        assert_eq!(since(of(0.5, 0, false), of(1.0, 0, true)), same);
        for nonsense in [0.0, -1.0, f32::NAN, f32::INFINITY, 1e30] {
            assert_eq!(since(of(1.0, 0, false), of(nonsense, 0, false)), same);
        }
    }

    #[test]
    fn a_jitter_that_makes_no_sense_is_none() {
        let of = |jitter_x, jitter_y| jitter(&Frame { jitter_x, jitter_y, ..Default::default() });
        assert_eq!(of(0.5, -0.4), [0.5, -0.4]);
        assert_eq!(of(f32::NAN, 0.25), [0.0, 0.25]);
        assert_eq!(of(f32::NEG_INFINITY, 1e30), [0.0; 2]);
    }

    #[test]
    fn exposures() {
        let of = |pre_exposure, flags, image| exposure(&Frame { pre_exposure, flags, ..Default::default() }, image);
        // made 20 times darker already, and the image says that's what it takes
        assert_eq!(of(0.05, 0, true) * 0.05, 1.0);
        assert_eq!(of(0.05, 0, false), 1.0);
        // Intel's number is for something that's still to be done
        assert_eq!(of(1.0 / 0.25, flag::NOT_EXPOSED, false), 0.25);
        for nonsense in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(of(nonsense, 0, true), 1.0);
        }
    }
}
