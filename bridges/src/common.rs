//! What the functions of all the upscalers have in common.

use ash::vk;
use neuralscale_proto::quality;
use std::ffi::c_void;
use std::sync::OnceLock;

/// What a game last did with a texture, or lets us do.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum State {
    Any,
    /// Shaders read it.
    Read,
    /// Shaders write it.
    Write,
    CopyFrom,
    CopyTo,
    Drawn,
}

impl State {
    /// The bits Direct3D 12 has for it.
    pub fn dx12(self) -> u32 {
        const PIXEL_SHADER: u32 = 0x80;
        const OTHER_SHADERS: u32 = 0x40;
        match self {
            Self::Any => 0,
            Self::Read => PIXEL_SHADER | OTHER_SHADERS,
            Self::Write => 0x8,
            Self::CopyFrom => 0x800,
            Self::CopyTo => 0x400,
            Self::Drawn => 0x4,
        }
    }

    /// The Vulkan layout that goes with it.
    pub fn layout(self) -> vk::ImageLayout {
        match self {
            Self::Any | Self::Write => vk::ImageLayout::GENERAL,
            Self::Read => vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            Self::CopyFrom => vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            Self::CopyTo => vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            Self::Drawn => vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }
    }
}

/// A texture as a game hands it over: a `VkImage` or a Direct3D object.
#[derive(Clone, Copy)]
pub struct Texture {
    pub object: *mut c_void,
    /// The `VkImageView` that came with it, or 0.
    pub view: u64,
    /// 0 if the game didn't say.
    pub size: [u32; 2],
    pub state: State,
}

impl Texture {
    pub fn new(object: *mut c_void, state: State) -> Self { Self { object, view: 0, size: [0; 2], state } }
}

/// How much bigger the output is than the render, each way. The game asks for this, so it's also
/// where a game can be made to draw less than it offers itself: `NEURALSCALE_RENDER` is how many
/// percent of each side it may draw at most.
pub fn ratio(q: u32) -> f32 {
    static LEAST: OnceLock<f32> = OnceLock::new();
    let least = *LEAST.get_or_init(|| {
        let most = std::env::var("NEURALSCALE_RENDER").ok().and_then(|v| v.trim().parse::<f32>().ok());
        most.filter(|p| (20.0..100.0).contains(p)).map_or(1.0, |p| 100.0 / p)
    });
    usual_ratio(q).max(least)
}

fn usual_ratio(q: u32) -> f32 {
    match q {
        quality::NATIVE => 1.0,
        quality::ULTRA_QUALITY => 1.3,
        quality::QUALITY => 1.5,
        quality::BALANCED => 1.7,
        quality::ULTRA_PERFORMANCE => 3.0,
        _ => 2.0,
    }
}

/// The quality setting closest to what the game does.
pub fn quality_of(render_w: u32, output_w: u32) -> u32 {
    let ratio = output_w as f32 / render_w.max(1) as f32;
    match ratio {
        r if r < 1.15 => quality::NATIVE,
        r if r < 1.38 => quality::ULTRA_QUALITY,
        r if r < 1.60 => quality::QUALITY,
        r if r < 1.85 => quality::BALANCED,
        r if r < 2.45 => quality::PERFORMANCE,
        _ => quality::ULTRA_PERFORMANCE,
    }
}

/// How many frames pass before the camera's jitter repeats itself, the way AMD works it out.
pub fn jitter_phases(render_w: i32, output_w: i32) -> i32 {
    let ratio = output_w as f32 / render_w.max(1) as f32;
    ((8.0 * ratio * ratio) as i32).max(8)
}

/// The camera's offset for a frame, in pixels, from AMD's Halton sequence.
pub fn jitter(index: i32, phases: i32) -> (f32, f32) {
    let step = index.rem_euclid(phases.max(1)) + 1;
    let halton = |base: i32| {
        let (mut fraction, mut sum, mut rest) = (1.0, 0.0, step);
        while rest > 0 {
            fraction /= base as f32;
            sum += fraction * (rest % base) as f32;
            rest /= base;
        }
        sum - 0.5
    };
    (halton(2), halton(3))
}

/// Writes to where the game wants it, if anywhere.
pub unsafe fn put<T>(to: *mut T, value: T) {
    if !to.is_null() {
        to.write(value);
    }
}

/// The game's scale, or 1 if it left it at 0.
pub fn scale(given: f32) -> f32 { if given == 0.0 { 1.0 } else { given } }

/// The first size that isn't 0.
pub fn or(given: u32, otherwise: u32) -> u32 { if given == 0 { otherwise } else { given } }
