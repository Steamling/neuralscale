//! What there is to see, and the kinds of games it can be seen in.

use ash::vk::Format as F;
use neuralscale_proto::{api, flag, quality, Frame};

pub struct Scenario {
    pub name: &'static str,
    pub render: [u32; 2],
    pub output: [u32; 2],
    /// The output has the same.
    pub color: F,
    pub depth: F,
    pub motion: F,
    flags: u32,
    api: u32,
    quality: u32,
    sharpness: f32,
    pre_exposure: f32,
    pub mv_scale: [f32; 2],
    /// The frame that cuts to something else, as far as the game says.
    cut: Option<u32>,
    /// The frame from which it renders smaller.
    smaller: Option<u32>,
    pub mask: bool,
    pub exposure: bool,
}

const HDR: F = F::R16G16B16A16_SFLOAT;
const SCREEN: F = F::R8G8B8A8_UNORM;

const PLAIN: Scenario = Scenario {
    name: "",
    render: [320, 180],
    output: [640, 360],
    color: HDR,
    depth: F::D32_SFLOAT,
    motion: F::R16G16_SFLOAT,
    flags: flag::HDR,
    api: api::DLSS_VULKAN,
    quality: 0,
    sharpness: 0.5,
    pre_exposure: 1.0,
    mv_scale: [1.0, 1.0],
    cut: None,
    smaller: None,
    mask: false,
    exposure: false,
};

const LARGE_MOTION: u32 = flag::HDR | flag::DISPLAY_RES_MV | flag::MV_JITTERED | flag::AUTO_EXPOSURE;

pub const SCENARIOS: [Scenario; 11] = [
    Scenario { name: "perf", flags: flag::HDR | flag::DEPTH_INVERTED, quality: quality::PERFORMANCE, sharpness: 0.4, ..PLAIN },
    Scenario { name: "quality", render: [426, 240], color: SCREEN, flags: flag::SHARPEN, api: api::DLSS_DX12, quality: quality::QUALITY, sharpness: 0.8, mv_scale: [-1.0, 1.0], ..PLAIN },
    Scenario {
        name: "displaymv",
        depth: F::R32_SFLOAT,
        motion: HDR,
        flags: LARGE_MOTION,
        api: api::FSR3_DX12,
        quality: quality::PERFORMANCE,
        sharpness: 0.0,
        pre_exposure: 0.5,
        mv_scale: [1.0, -1.0],
        cut: Some(2),
        ..PLAIN
    },
    Scenario { name: "masks", flags: flag::HDR | flag::DEPTH_INVERTED, api: api::DLSS_DX12, sharpness: 1.0, pre_exposure: 2.0, mask: true, exposure: true, ..PLAIN },
    Scenario { name: "resize", api: api::FSR4_VULKAN, quality: quality::BALANCED, sharpness: 0.3, smaller: Some(2), ..PLAIN },
    Scenario { name: "ultra", render: [214, 120], api: api::XESS_VULKAN, quality: quality::ULTRA_PERFORMANCE, cut: Some(0), ..PLAIN },
    Scenario { name: "hd", render: [960, 540], output: [1920, 1080], flags: flag::HDR | flag::DEPTH_INVERTED, quality: quality::PERFORMANCE, sharpness: 0.4, ..PLAIN },
    Scenario {
        name: "hdquality",
        render: [1280, 720],
        output: [1920, 1080],
        color: SCREEN,
        flags: 0,
        api: api::DLSS_DX12,
        quality: quality::QUALITY,
        sharpness: 0.8,
        mv_scale: [-1.0, 1.0],
        cut: Some(2),
        exposure: true,
        ..PLAIN
    },
    Scenario {
        name: "hddisplaymv",
        render: [720, 480],
        output: [1280, 720],
        depth: F::R32_SFLOAT,
        motion: HDR,
        flags: LARGE_MOTION,
        api: api::FSR3_DX12,
        quality: quality::BALANCED,
        sharpness: 0.0,
        pre_exposure: 0.5,
        mv_scale: [1.0, -1.0],
        smaller: Some(2),
        ..PLAIN
    },
    Scenario {
        name: "qhd",
        render: [1280, 720],
        output: [2560, 1440],
        flags: flag::HDR | flag::DEPTH_INVERTED,
        api: api::XESS_DX12,
        quality: quality::PERFORMANCE,
        sharpness: 0.6,
        pre_exposure: 1.5,
        mask: true,
        ..PLAIN
    },
    Scenario { name: "native", render: [640, 360], quality: quality::NATIVE, ..PLAIN },
];

impl Scenario {
    pub fn depth_inverted(&self) -> bool { self.flags & flag::DEPTH_INVERTED != 0 }

    pub fn motion_size(&self) -> [u32; 2] { if self.flags & flag::DISPLAY_RES_MV != 0 { self.output } else { self.render } }

    pub fn render_at(&self, t: u32) -> [u32; 2] { if self.smaller.is_some_and(|from| t >= from) { self.render.map(|s| (s * 3 / 4) & !1) } else { self.render } }

    /// Everything about a frame but its images.
    pub fn frame(&self, t: u32) -> Frame {
        let ([render_w, render_h], [output_w, output_h], [jitter_x, jitter_y]) = (self.render_at(t), self.output, jitter(t));
        Frame {
            render_w,
            render_h,
            output_w,
            output_h,
            jitter_x,
            jitter_y,
            mv_scale_x: self.mv_scale[0],
            mv_scale_y: self.mv_scale[1],
            pre_exposure: self.pre_exposure,
            sharpness: self.sharpness,
            camera_fov_y: 1.05,
            flags: self.flags | if self.cut == Some(t) { flag::RESET } else { 0 },
            api: self.api,
            quality: self.quality,
            ..Default::default()
        }
    }
}

pub fn jitter(t: u32) -> [f32; 2] {
    const X: [f32; 8] = [0.0, -0.25, 0.25, -0.375, 0.125, -0.125, 0.375, -0.4375];
    const Y: [f32; 8] = [-0.1667, 0.1667, -0.3889, -0.0556, 0.2778, -0.2778, 0.0556, 0.3889];
    let i = t as usize % 8;
    [X[i], Y[i]]
}

pub struct Point {
    pub color: [f32; 4],
    /// Where it was a frame ago, in fractions of the picture.
    pub moved: [f32; 2],
    /// 1 is right in front.
    pub near: f32,
    pub bright: f32,
}

/// A striped background sliding right, with a disc in front moving the other way.
pub fn at(x: f32, y: f32, t: u32) -> Point {
    let t = t as f32;
    let behind = x - 0.01 * t;
    let (dx, dy) = ((x - (0.7 - 0.02 * t)) * 1.78, y - (0.5 + 0.01 * t));
    if dx * dx + dy * dy < 0.04 {
        let bright = 0.5 + 0.5 * (60.0 * dx).sin() * (60.0 * dy).sin();
        Point { color: [1.6 * bright, 0.3 * bright, 0.1, 1.0], moved: [0.02, -0.01], near: 0.8, bright }
    } else {
        let bright = 0.5 + 0.5 * (behind * 90.0 + y * 40.0).sin();
        Point { color: [0.2 + 0.6 * bright, 0.3 + 0.3 * y, bright * behind, 1.0], moved: [-0.01, 0.0], near: 0.1 + 0.2 * y, bright }
    }
}

/// How many bytes a pixel takes.
pub fn bytes(format: F) -> usize {
    match format {
        F::R16G16B16A16_SFLOAT => 8,
        F::R8_UNORM => 1,
        _ => 4,
    }
}

pub fn write(format: F, to: &mut [u8], value: [f32; 4]) {
    match format {
        F::R16G16B16A16_SFLOAT | F::R16G16_SFLOAT => to.chunks_exact_mut(2).zip(value).for_each(|(to, v)| to.copy_from_slice(&half(v).to_ne_bytes())),
        F::R8G8B8A8_UNORM | F::R8_UNORM => to.iter_mut().zip(value).for_each(|(to, v)| *to = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8),
        _ => to.copy_from_slice(&value[0].to_ne_bytes()),
    }
}

/// A 16-bit float. What's too small for one becomes 0.
fn half(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16 & 0x8000) as u16;
    match (bits >> 23 & 0xff) as i32 - 112 {
        ..=0 => sign,
        e @ 1..=30 => sign | (e as u16) << 10 | (bits >> 13 & 0x3ff) as u16,
        _ => sign | 0x7bff,
    }
}
