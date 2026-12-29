//! What there is to see, and the kinds of games it can be seen in.

use ash::vk::Format as F;
use neuralscale_proto::{api, flag, quality, Frame};

#[derive(Clone, Copy, PartialEq)]
enum Place {
    /// Just a pattern with a disc in front, which says nothing about how good a picture is.
    Pattern,
    /// Past a wall, at that many pixels of the output a frame.
    Street(f32),
    /// Down a road, that many meters a frame.
    Road(f32),
}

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
    /// Where it is.
    place: Place,
    /// The render's size changes every other frame, as with a dynamic resolution.
    dynamic: bool,
    /// What the game has multiplied its colors by already, and what its exposure says they have to be
    /// multiplied by in all to look right.
    light: Option<[f32; 2]>,
    /// The camera gets used to the light, so everything is to look a bit darker with each frame.
    adapts: bool,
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
    place: Place::Pattern,
    dynamic: false,
    light: None,
    adapts: false,
};

const STREET: Scenario = Scenario { render: [480, 270], output: [960, 540], flags: flag::HDR | flag::DEPTH_INVERTED, quality: quality::PERFORMANCE, sharpness: 0.0, ..PLAIN };

const LARGE_MOTION: u32 = flag::HDR | flag::DISPLAY_RES_MV | flag::MV_JITTERED | flag::AUTO_EXPOSURE;

pub const SCENARIOS: [Scenario; 31] = [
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
    Scenario { name: "still", place: Place::Street(0.0), ..STREET },
    Scenario { name: "stroll", place: Place::Street(1.37), ..STREET },
    Scenario { name: "run", place: Place::Street(13.3), ..STREET },
    Scenario { name: "strolljittered", flags: flag::HDR | flag::DEPTH_INVERTED | flag::MV_JITTERED, place: Place::Street(1.37), ..STREET },
    Scenario { name: "strolllarge", flags: flag::HDR | flag::DEPTH_INVERTED | flag::DISPLAY_RES_MV, place: Place::Street(1.37), ..STREET },
    Scenario { name: "strollquality", render: [640, 360], quality: quality::QUALITY, place: Place::Street(1.37), ..STREET },
    Scenario { name: "dynamic", render: [640, 360], quality: quality::QUALITY, place: Place::Street(1.37), dynamic: true, ..STREET },
    Scenario { name: "strollultra", render: [320, 180], quality: quality::ULTRA_PERFORMANCE, place: Place::Street(1.37), ..STREET },
    Scenario { name: "drive", place: Place::Road(0.11), ..STREET },
    Scenario { name: "drivequality", render: [640, 360], quality: quality::QUALITY, place: Place::Road(0.11), ..STREET },
    Scenario { name: "race", place: Place::Road(0.6), ..STREET },
    // Bright daylight and a dark night, from a game that puts them right before it upscales, one that
    // leaves that to the exposure, and one that doesn't give any.
    Scenario { name: "sunny", place: Place::Street(1.37), light: Some([0.05, 0.05]), exposure: true, ..STREET },
    Scenario { name: "sunnyraw", place: Place::Street(1.37), light: Some([1.0, 0.05]), exposure: true, ..STREET },
    Scenario { name: "night", place: Place::Road(0.11), light: Some([8.0, 8.0]), exposure: true, ..STREET },
    Scenario { name: "nightauto", flags: flag::HDR | flag::DEPTH_INVERTED | flag::AUTO_EXPOSURE, place: Place::Road(0.11), light: Some([8.0, 8.0]), ..STREET },
    // The same from games that neither do it themselves nor give an exposure: the upscaler has to look.
    Scenario { name: "sunnyalone", flags: flag::HDR | flag::DEPTH_INVERTED | flag::AUTO_EXPOSURE, place: Place::Street(1.37), light: Some([1.0, 0.05]), ..STREET },
    Scenario { name: "nightalone", flags: flag::HDR | flag::DEPTH_INVERTED | flag::AUTO_EXPOSURE, place: Place::Road(0.11), light: Some([1.0, 100.0]), ..STREET },
    // Out of a tunnel, by the same three kinds of games.
    Scenario { name: "tunnel", place: Place::Road(0.11), light: Some([1.0, 1.0]), adapts: true, ..STREET },
    Scenario { name: "tunnelraw", place: Place::Road(0.11), light: Some([1.0, 8.0]), exposure: true, adapts: true, ..STREET },
    Scenario { name: "tunnelauto", flags: flag::HDR | flag::DEPTH_INVERTED | flag::AUTO_EXPOSURE, place: Place::Road(0.11), light: Some([1.0, 1.0]), adapts: true, ..STREET },
];

impl Scenario {
    pub fn depth_inverted(&self) -> bool { self.flags & flag::DEPTH_INVERTED != 0 }

    pub fn output_drawable(&self) -> bool { self.place != Place::Pattern || self.mask }

    /// A game draws its motion vectors along with the rest, unless they're as big as the output.
    pub fn motion_with_depth(&self) -> bool { self.place != Place::Pattern && self.flags & flag::DISPLAY_RES_MV == 0 }

    pub fn motion_size(&self) -> [u32; 2] { if self.flags & flag::DISPLAY_RES_MV != 0 { self.output } else { self.render } }

    /// What a frame's motion vectors count in pixels of: the output's, or the render's at the time.
    pub fn motion_in(&self, t: u32) -> [u32; 2] { if self.flags & flag::DISPLAY_RES_MV != 0 { self.output } else { self.render_at(t) } }

    pub fn render_at(&self, t: u32) -> [u32; 2] {
        if self.dynamic {
            // up and down between all of it and 5/8
            let step = (t / 2 % 12).abs_diff(6);
            return self.render.map(|s| (s * (10 + step) / 16) & !1);
        }
        if self.smaller.is_some_and(|from| t >= from) { self.render.map(|s| (s * 3 / 4) & !1) } else { self.render }
    }

    /// What's left of the light once the camera is used to it.
    fn eye(&self, t: u32) -> f32 { if self.adapts { 0.95f32.powi(t as i32) } else { 1.0 } }

    /// What the game has multiplied a frame's colors by. If it does that at all, it does all of it.
    fn done(&self, t: u32) -> Option<f32> { self.light.map(|[done, all]| if done == all { done * self.eye(t) } else { done }) }

    /// How much brighter a frame's colors are than they should look before the camera gets used to them.
    pub fn too_bright(&self, t: u32) -> f32 { self.done(t).zip(self.light).map_or(1.0, |(done, [_, all])| done / all) }

    /// What the exposure image holds.
    pub fn exposure_at(&self, t: u32) -> f32 { self.light.map_or(0.7 + 0.1 * t as f32, |[_, all]| all * self.eye(t)) }

    /// What's at a place in the picture, both from 0 to 1.
    pub fn at(&self, x: f32, y: f32, t: u32) -> Point {
        match self.place {
            Place::Pattern => at(x, y, t),
            Place::Street(speed) => street(x, y, t, speed / self.output[0] as f32),
            Place::Road(speed) => road(x, y, t, speed),
        }
    }

    /// Where in its pixels a frame looks, from the middle of each. A game tells its upscaler which
    /// way it moved the picture, so that's the other way around.
    pub fn looks_at(&self, t: u32) -> [f32; 2] { if self.place != Place::Pattern { self.jitter(t).map(|j| -j) } else { self.jitter(t) } }

    /// How far the jitter alone moved what's seen since the frame before, as a part of the picture.
    /// It's in the motion vectors of the games that say theirs have it.
    pub fn shaken(&self, t: u32) -> [f32; 2] {
        if self.flags & flag::MV_JITTERED == 0 || t == 0 {
            return [0.0; 2];
        }
        let ([now, before], [size, was]) = ([self.looks_at(t), self.looks_at(t - 1)], [self.render_at(t), self.render_at(t - 1)]);
        [0, 1].map(|i| now[i] / size[i] as f32 - before[i] / was[i] as f32)
    }

    /// The pattern has only eight places to look from, the rest as many as a game would.
    fn jitter(&self, t: u32) -> [f32; 2] {
        if self.place == Place::Pattern {
            return jitter(t);
        }
        let ratio = self.output[0] as f32 / self.render[0] as f32;
        let step = t % (8.0 * ratio * ratio) as u32 + 1;
        let halton = |base: u32| {
            let (mut part, mut sum, mut rest) = (1.0, 0.0, step);
            while rest > 0 {
                part /= base as f32;
                sum += part * (rest % base) as f32;
                rest /= base;
            }
            sum - 0.5
        };
        [halton(2), halton(3)]
    }

    /// The picture a frame would be at the output's size with no jagged edges at all.
    pub fn ideal(&self, x: u32, y: u32, t: u32) -> [f32; 3] {
        const N: u32 = 4;
        let mut sum = [0.0; 3];
        for i in 0..N * N {
            let part = |at: u32, of: u32, i: u32| (at as f32 + (i as f32 + 0.5) / N as f32) / of as f32;
            let p = self.at(part(x, self.output[0], i % N), part(y, self.output[1], i / N), t);
            sum.iter_mut().zip(as_seen(&p.color)).for_each(|(s, c)| *s += c / (N * N) as f32);
        }
        sum
    }

    /// Everything about a frame but its images.
    pub fn frame(&self, t: u32) -> Frame {
        let ([render_w, render_h], [output_w, output_h], [jitter_x, jitter_y]) = (self.render_at(t), self.output, self.jitter(t));
        Frame {
            render_w,
            render_h,
            output_w,
            output_h,
            jitter_x,
            jitter_y,
            mv_scale_x: self.mv_scale[0],
            mv_scale_y: self.mv_scale[1],
            pre_exposure: self.done(t).unwrap_or(self.pre_exposure),
            sharpness: self.sharpness,
            camera_fov_y: 1.05,
            flags: self.flags | if self.cut == Some(t) { flag::RESET } else { 0 },
            api: self.api,
            quality: self.quality,
            ..Default::default()
        }
    }
}

fn jitter(t: u32) -> [f32; 2] {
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

/// A color the way a screen would show it, so that a difference counts for as much as it's seen.
pub fn as_seen(c: &[f32]) -> [f32; 3] {
    let most = c[0].max(c[1]).max(c[2]).max(0.0);
    std::array::from_fn(|i| (c[i].max(0.0) / (1.0 + most)).sqrt())
}

/// Any number from 0 to 1, always the same for the same place.
fn any(x: f32, y: f32) -> f32 {
    let n = (x as i32 as u32).wrapping_mul(0x9e37_79b1) ^ (y as i32 as u32).wrapping_mul(0x85eb_ca77);
    let n = (n ^ n >> 15).wrapping_mul(0xc2b2_ae3d);
    ((n ^ n >> 13) & 0xffff) as f32 / 65535.0
}

/// What games are hard on an upscaler with: a wall with hard edges, bright windows, wires thinner
/// than a pixel, leaves, and somebody in stripes who walks past in front of it all.
fn street(x: f32, y: f32, t: u32, speed: f32) -> Point {
    let camera = speed * t as f32;
    // the one who walks, seen from the camera
    let step = 0.004;
    let (px, py) = ((x - 0.25 - step * t as f32) * 1.78, y - 0.62);
    if px.abs() < 0.07 && py.abs() < 0.3 || px * px + (py + 0.36) * (py + 0.36) < 0.0036 {
        let bright = if (py * 60.0).rem_euclid(1.0) < 0.5 { 0.9 } else { 0.12 } * (1.0 - 5.0 * px.abs());
        return Point { color: [bright, 0.35 * bright, 0.2 * bright + 0.05, 1.0], moved: [-step, 0.0], near: 0.5, bright };
    }
    let (wx, wy) = ((x + camera) * 1.78, y);
    let moved = [speed, 0.0];
    // What a game doesn't say anything about: sparks that fly past, a lamp that swings over the wall
    // and a shadow that sweeps across it. The motion there is still the wall's.
    let time = t as f32;
    let from = |cx: f32, cy: f32| (((x - cx) * 1.78).powi(2) + (y - cy).powi(2)).sqrt();
    let spark = (0..4).any(|i| {
        let i = i as f32;
        from((0.4 + 0.13 * i + 0.011 * time).fract(), 0.3 + 0.15 * i + 0.02 * (time * 0.7 + i).sin()) < 0.007
    });
    if spark {
        return Point { color: [6.0, 2.5, 0.6, 1.0], moved, near: 0.06, bright: 1.0 };
    }
    let lamp = 1.0 + 1.6 * (1.0 - from(0.62 + 0.2 * (time * 0.21).sin(), 0.55) / 0.16).clamp(0.0, 0.4);
    let shade = if (x + 0.3 * y - 0.006 * time).rem_euclid(0.9) < 0.12 { 0.45 } else { 1.0 };
    let light = if wy < 0.25 { 1.0 } else { lamp * shade };
    let point = |color: [f32; 3], near| Point { color: [color[0] * light, color[1] * light, color[2] * light, 1.0], moved, near, bright: color[0] };
    // three wires, about a third of a pixel thick at 960 x 540
    if (0..3).any(|i| (wy - 0.07 - 0.035 * i as f32 - 0.05 * wx.sin() * 0.6).abs() < 0.0004) {
        return point([0.02, 0.02, 0.03], 0.08);
    }
    if wy < 0.25 {
        return point([0.35, 0.5 + wy, 0.9 + wy], 0.0);
    }
    // leaves
    if (wx * 0.9).rem_euclid(1.0) < 0.22 && wy > 0.4 && any((wx * 160.0).floor(), (wy * 160.0).floor()) > 0.45 {
        let shade = 0.25 + 0.5 * any((wx * 320.0).floor(), (wy * 320.0).floor());
        return point([0.15 * shade, 0.6 * shade, 0.1 * shade], 0.12);
    }
    let (ux, uy) = ((wx * 3.0).rem_euclid(1.0), (wy * 4.0).rem_euclid(1.0));
    if (0.3..0.62).contains(&ux) && (0.3..0.75).contains(&uy) {
        let bar = (ux - 0.46).abs() < 0.008 || (uy - 0.5).abs() < 0.01;
        return point(if bar { [0.05; 3] } else { [4.0, 3.2, 1.8] }, 0.06);
    }
    // bricks
    let row = (wy * 45.0).floor();
    let along = wx * 22.0 + 0.5 * row.rem_euclid(2.0);
    if (wy * 45.0).rem_euclid(1.0) < 0.12 || along.rem_euclid(1.0) < 0.06 {
        return point([0.55, 0.53, 0.5], 0.06);
    }
    let shade = 0.6 + 0.4 * any(along.floor(), row);
    point([0.42 * shade, 0.16 * shade, 0.12 * shade], 0.06)
}

/// A road between houses, seen from a car that sways a little. Everything moves by its own amount
/// here, the ground gets finer than a pixel far away, and a fence keeps hiding and showing what's
/// behind it. A wheel rolls ahead, and there's rain, which a game says nothing about.
fn road(x: f32, y: f32, t: u32, speed: f32) -> Point {
    const TAN: f32 = 0.6;
    const WIDE: f32 = 16.0 / 9.0;
    let time = t as f32;
    let eye = |t: f32| ([0.5 * (t * 0.02).sin(), 1.6 + 0.03 * (t * 0.3).sin(), speed * t], 0.06 * (t * 0.04).sin());
    let ([ex, ey, ez], turn) = eye(time);
    let (sin, cos) = turn.sin_cos();
    let (rx, ry) = ((x - 0.5) * 2.0 * WIDE * TAN, (0.5 - y) * 2.0 * TAN);
    let ray = [rx * cos + sin, ry, cos - rx * sin];
    // where a place in the world was on the screen a frame ago
    let before = |p: [f32; 3]| {
        let ([ex, ey, ez], turn) = eye(time - 1.0);
        let (sin, cos) = turn.sin_cos();
        let (dx, dy, dz) = (p[0] - ex, p[1] - ey, p[2] - ez);
        let (cx, cz) = (dx * cos - dz * sin, dx * sin + dz * cos);
        [0.5 + cx / cz / (2.0 * WIDE * TAN), 0.5 - dy / cz / (2.0 * TAN)]
    };
    let place = |far: f32| [ex + ray[0] * far, ey + ray[1] * far, ez + ray[2] * far];
    let mut nearest = f32::INFINITY;
    // the sky, with a low sun in it
    let sun = (rx - 0.45) * (rx - 0.45) + (ry - 0.3) * (ry - 0.3);
    let mut color = if sun < 0.002 { [18.0, 14.0, 8.0] } else { [0.5 + 0.3 * ry, 0.6 + 0.4 * ry, 1.1 + 0.3 * ry] };
    let mut was = before(place(1e5));
    let mut hit = |far: f32, c: [f32; 3], w: [f32; 2]| {
        if far < nearest {
            (nearest, color, was) = (far, c, w);
        }
    };
    if ray[1] < -1e-4 {
        let far = -ey / ray[1];
        let p = place(far);
        let c = if p[0].abs() < 0.09 && (p[2] / 6.0).rem_euclid(1.0) < 0.5 {
            [1.1, 1.0, 0.7]
        } else if p[0].abs() < 4.0 {
            [0.1 + 0.08 * any((p[0] * 14.0).floor(), (p[2] * 14.0).floor()); 3]
        } else {
            let g = 0.2 + 0.5 * any((p[0] * 20.0).floor(), (p[2] * 20.0).floor());
            [0.2 * g, 0.5 * g, 0.12 * g]
        };
        hit(far, c, before(p));
    }
    for side in [-1.0f32, 1.0] {
        // houses, some windows lit
        let far = (side * 9.0 - ex) / ray[0];
        if far > 0.0 {
            let p = place(far);
            let (u, v) = ((p[2] / 2.5).rem_euclid(1.0), (p[1] / 2.2).rem_euclid(1.0));
            let house = (p[2] / 15.0).floor();
            if (0.0..5.0 + 5.0 * any(house, side + 3.0)).contains(&p[1]) {
                let lit = any((p[2] / 2.5).floor(), (p[1] / 2.2).floor() + 10.0 * side) > 0.7;
                let c = if (0.25..0.75).contains(&u) && (0.2..0.8).contains(&v) {
                    if (u - 0.5).abs() < 0.015 { [0.7; 3] } else if lit { [5.0, 3.6, 1.6] } else { [0.05, 0.07, 0.1] }
                } else {
                    let plank = if (p[1] * 5.0).rem_euclid(1.0) < 0.1 { 0.6 } else { 1.0 };
                    [(0.4 + 0.4 * any(house, side)) * plank, 0.35 * plank, 0.3 * plank]
                };
                hit(far, c, before(p));
            }
        }
        // the fence: posts and two rails
        let far = (side * 4.6 - ex) / ray[0];
        if far > 0.0 {
            let p = place(far);
            let post = (p[2] / 1.5).rem_euclid(1.0) < 0.05 && p[1] < 1.2;
            if p[1] > 0.0 && (post || (p[1] - 1.1).abs() < 0.02 || (p[1] - 0.6).abs() < 0.02) {
                hit(far, [0.8, 0.78, 0.7], before(p));
            }
        }
    }
    // the wheel, standing across the road
    let wheel = |t: f32| [1.5 * (t * 0.05).sin(), 0.9, speed * t + 7.0 + (t * 0.08).sin()];
    let (now, then, spin) = (wheel(time), wheel(time - 1.0), 0.09f32);
    let far = (now[2] - ez) / ray[2];
    let p = place(far);
    let (dx, dy) = (p[0] - now[0], p[1] - now[1]);
    let from_hub = dx.hypot(dy);
    if far > 0.0 && from_hub < 0.9 {
        let angle = dy.atan2(dx) - spin * time;
        let spoke = (angle * 10.0 / std::f32::consts::TAU).rem_euclid(1.0) < 0.14;
        if !(0.15..=0.75).contains(&from_hub) || spoke {
            let back = dy.atan2(dx) - spin;
            let w = before([then[0] + from_hub * back.cos(), then[1] + from_hub * back.sin(), then[2]]);
            hit(far, if from_hub > 0.75 { [0.7, 0.1, 0.08] } else { [0.9, 0.9, 0.95] }, w);
        }
    }
    // rain, in the way of everything
    let (column, fall) = ((x * 260.0).floor(), y * 9.0 - time * 1.7);
    if any(column, fall.floor() + 7.0 * column) > 0.985 && (x * 260.0).rem_euclid(1.0) < 0.2 {
        color = color.map(|c| 0.6 * c + 0.35);
    }
    Point { color: [color[0], color[1], color[2], 1.0], moved: [was[0] - x, was[1] - y], near: 0.1 / nearest.max(0.1), bright: color[0] }
}

/// A striped background sliding right, with a disc in front moving the other way.
fn at(x: f32, y: f32, t: u32) -> Point {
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

/// The first three numbers of a pixel.
pub fn read(format: F, from: &[u8]) -> [f32; 3] {
    std::array::from_fn(|i| match format {
        F::R16G16B16A16_SFLOAT => whole(u16::from_ne_bytes([from[2 * i], from[2 * i + 1]])),
        _ => f32::from(from[i]) / 255.0,
    })
}

fn whole(half: u16) -> f32 {
    let (e, m) = (i32::from(half >> 10 & 31), f32::from(half & 1023));
    let size = if e == 0 { m * 2f32.powi(-24) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if half >> 15 == 1 { -size } else { size }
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
