//! What FSR 2, 3 and 4 share: how a game describes a frame has stayed nearly the same since FSR 2.

use crate::common::{or, quality_of, scale, State, Texture};
use crate::link::Link;
use neuralscale_proto::{flag, Frame, ImageRef};
use std::ffi::c_void;

/// How a game hands over one texture, which each version of FSR does a little differently.
pub trait Resource: Copy {
    fn texture(&self) -> Texture;
}

/// What a texture looks like.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Description {
    pub kind: u32,
    pub format: u32,
    pub size: [u32; 2],
    pub depth: u32,
    pub mips: u32,
    pub flags: u32,
}

/// `Description::kind`
pub const TEXTURE_2D: u32 = 2;

/// A frame to upscale. FSR 3.0 and most of 3.1 have 3 `shared` textures more than the others, and
/// from 3.1 there are 2 `sizes` instead of 1: the render's and the output's.
#[repr(C)]
pub struct Dispatch<R, const SHARED: usize, const SIZES: usize> {
    pub commands: *mut c_void,
    pub color: R,
    pub depth: R,
    pub motion: R,
    pub exposure: R,
    pub reactive: R,
    pub transparency: R,
    pub shared: [R; SHARED],
    pub output: R,
    pub jitter: [f32; 2],
    pub mv_scale: [f32; 2],
    pub sizes: [[u32; 2]; SIZES],
    pub sharpen: u8,
    pub sharpness: f32,
    pub frame_time_ms: f32,
    pub pre_exposure: f32,
    pub reset: u8,
    pub near: f32,
    pub far: f32,
    pub fov: f32,
}

/// A request for a mask of what's transparent in a frame.
#[repr(C)]
pub struct MaskRequest<R> {
    pub commands: *mut c_void,
    pub opaque: R,
    pub everything: R,
    pub mask: R,
}

/// Roughly how much memory it takes, and how much of that could be shared.
pub const MEMORY_USAGE: [u64; 2] = [64 << 20, 0];

/// What FSR 3 and 4 call the states of a texture.
pub fn state(bits: u32) -> State {
    const NAMES: [(u32, State); 5] =
        [(1 << 1, State::Write), (1 << 2 | 1 << 3, State::Read), (1 << 4, State::CopyFrom), (1 << 5, State::CopyTo), (1 << 8, State::Drawn)];
    NAMES.into_iter().find(|(bit, _)| bits & bit != 0).map_or(State::Any, |(_, s)| s)
}

/// The context a game makes before its first frame.
pub struct Context {
    link: Link,
    /// `Frame::flags` for every frame.
    flags: u32,
    /// The biggest sizes, for games that don't give them with every frame.
    render: [u32; 2],
    output: [u32; 2],
    first: bool,
    /// A mask the game asked for but that was never drawn, and so mustn't be used.
    empty_mask: *mut c_void,
}

impl Context {
    pub fn new(link: Link, given: u32, render: [u32; 2], output: [u32; 2]) -> Self {
        const NAMES: [(u32, u32); 5] =
            [(1 << 0, flag::HDR), (1 << 1, flag::DISPLAY_RES_MV), (1 << 2, flag::MV_JITTERED), (1 << 3, flag::DEPTH_INVERTED), (1 << 5, flag::AUTO_EXPOSURE)];
        let flags = NAMES.into_iter().filter(|(bit, _)| given & bit != 0).fold(0, |all, (_, f)| all | f);
        Self { link, flags, render, output, first: true, empty_mask: std::ptr::null_mut() }
    }

    pub fn largest_render(&self) -> [u32; 2] { self.render }

    /// AMD can work out which parts are transparent from a picture with and without them. The
    /// upscalers here do without, so the mask is left alone and ignored later.
    pub fn skip_mask(&mut self, mask: *mut c_void) { self.empty_mask = mask; }

    pub unsafe fn upscale<R: Resource, const SHARED: usize, const SIZES: usize>(&mut self, d: &Dispatch<R, SHARED, SIZES>, api: u32) -> bool {
        let render: [u32; 2] = std::array::from_fn(|i| or(d.sizes[0][i], self.render[i]));
        let output: [u32; 2] = std::array::from_fn(|i| or(d.sizes.get(1).map_or(0, |s| s[i]), or(self.output[i], d.output.texture().size[i])));
        let mut flags = self.flags;
        if d.sharpen != 0 {
            flags |= flag::SHARPEN;
        }
        if d.reset != 0 || std::mem::take(&mut self.first) {
            flags |= flag::RESET;
        }
        let mut picture = |r: &R| self.link.picture(r.texture());
        let reactive = d.reactive.texture().object;
        let frame = Frame {
            color: picture(&d.color),
            depth: picture(&d.depth),
            motion: picture(&d.motion),
            output: picture(&d.output),
            exposure: picture(&d.exposure),
            reactive: if reactive.is_null() || reactive == self.empty_mask { ImageRef::default() } else { picture(&d.reactive) },
            render_w: render[0],
            render_h: render[1],
            output_w: output[0],
            output_h: output[1],
            jitter_x: d.jitter[0],
            jitter_y: d.jitter[1],
            mv_scale_x: scale(d.mv_scale[0]),
            mv_scale_y: scale(d.mv_scale[1]),
            pre_exposure: if d.pre_exposure > 0.0 { d.pre_exposure } else { 1.0 },
            sharpness: d.sharpness,
            camera_fov_y: d.fov,
            flags,
            api,
            quality: quality_of(render[0], output[0]),
            ..Default::default()
        };
        self.link.upscale(d.commands, &frame)
    }

    /// The code for the game's API: the first is Vulkan's, the second Direct3D 12's.
    pub fn api(&self, [vulkan, dx12]: [u32; 2]) -> u32 { if self.link.is_vulkan() { vulkan } else { dx12 } }

    /// Whether colors come with a curve already, as for a screen.
    pub fn not_linear(&mut self) { self.flags &= !flag::HDR; }
}
