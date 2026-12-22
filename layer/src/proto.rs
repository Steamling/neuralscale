//! What the bridge DLLs inside the game and this layer say to each other. The DLLs create two
//! buffers with sizes nothing else uses; the layer recognizes them by that. A frame is described
//! in the mailbox buffer, and a `vkCmdUpdateBuffer` on the marker buffer is the doorbell.
//!
//! The DLLs run as x86-64 and the layer as ARM64 or x86-64, so every struct here has the same
//! fixed layout on both sides.

use ash::vk;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Relaxed, Release}};

/// The sizes the two buffers are recognized by.
pub const MAILBOX_BYTES: u64 = 0x2000;
pub const MARKER_BYTES: u64 = 0x2d0;
const MAILBOX_MAGIC: u64 = 0x3452_5346_4e4c_5755;

pub const FLAG_RESET: u32 = 1 << 0;
pub const FLAG_HDR: u32 = 1 << 1;
pub const FLAG_DEPTH_INVERTED: u32 = 1 << 3;
pub const FLAG_DISPLAY_RES_MV: u32 = 1 << 4;
pub const FLAG_MV_JITTERED: u32 = 1 << 6;
pub const FLAG_AUTO_EXPOSURE: u32 = 1 << 7;
/// The game asked for XeSS, but Intel's library couldn't run.
pub const FLAG_XESS_FAILED: u32 = 1 << 8;

/// One of the game's images. Zero means "not given" for every field.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ImageRef {
    pub image: u64,
    pub view: u64,
    pub format: i32,
    pub layout: i32,
    pub width: u32,
    pub height: u32,
    pub aspect: u32,
    pub x: u16,
    pub y: u16,
}

impl ImageRef {
    /// The layout the game left the image in, or `usual` if it didn't say.
    pub fn layout_or(&self, usual: vk::ImageLayout) -> vk::ImageLayout {
        if self.layout == 0 { usual } else { vk::ImageLayout::from_raw(self.layout) }
    }

    /// Where the picture starts inside the image, packed the way the shaders read it.
    pub fn origin(&self) -> u32 {
        u32::from(self.x) | u32::from(self.y) << 16
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Frame {
    pub seq: u64,
    pub reserved: u64,
    pub color: ImageRef,
    pub depth: ImageRef,
    pub motion: ImageRef,
    pub output: ImageRef,
    pub render_w: u32,
    pub render_h: u32,
    pub output_w: u32,
    pub output_h: u32,
    pub jitter_x: f32,
    pub jitter_y: f32,
    pub mv_scale_x: f32,
    pub mv_scale_y: f32,
    pub pre_exposure: f32,
    pub sharpness: f32,
    pub frame_time_ms: f32,
    pub camera_near: f32,
    pub camera_far: f32,
    pub camera_fov_y: f32,
    pub flags: u32,
    pub api_source: u32,
    pub preset_hint: u32,
    pub quality_mode: u32,
    pub pad: [u32; 2],
    /// Where the game wants less history kept (DLSS calls it the bias mask).
    pub reactive: ImageRef,
    /// The game's own exposure, as a 1x1 image.
    pub exposure: ImageRef,
}

const _: () = assert!(size_of::<ImageRef>() == 40);
const _: () = assert!(size_of::<Frame>() == 336);

/// What a doorbell means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ring {
    /// Is anyone there?
    Hello,
    /// A frame to upscale.
    Frame,
    /// Intel's own XeSS is about to run, or has just run, on the frame with this number.
    XessBegins,
    XessRan,
}

impl Ring {
    /// Reads what's written to the marker buffer: a magic number and the frame's number.
    pub fn parse(data: &[u8]) -> Option<(Self, u64)> {
        let word = |i: usize| Some(u64::from_le_bytes(data.get(i..i + 8)?.try_into().ok()?));
        let seq = word(8)?;
        let ring = match word(0)? {
            0x4442_4653_5234_574c => Self::Frame,
            0x4845_4c4f_4653_5234 => Self::Hello,
            0x5445_4c4d_4653_5234 if seq == 0 => Self::XessBegins,
            0x5445_4c4d_4653_5234 => Self::XessRan,
            _ => return None,
        };
        (data.len() == 16).then_some((ring, seq))
    }
}

/// The mailbox buffer. The DLL fills in a frame, and the layer answers before
/// `vkCmdUpdateBuffer` returns.
#[repr(C)]
pub struct Mailbox {
    magic: AtomicU64,
    version: AtomicU64,
    /// The number of the last frame seen, with the top bit set if something was drawn, and the
    /// next one if the NPU did it.
    ack: AtomicU64,
    ack_count: AtomicU64,
    caps: AtomicU64,
    frames: AtomicU64,
    npu_us: AtomicU32,
    /// 0 is fine, 1 is only stretched, 2 is nothing drawn.
    status: AtomicU32,
    /// The live settings, packed.
    live: AtomicU64,
    gpu_us: AtomicU32,
    /// How long the DLL measured XeSS to take.
    xess_us: AtomicU32,
    reserved: [u64; 6],
    slots: [UnsafeCell<Frame>; 4],
}

const _: () = assert!(size_of::<Mailbox>() == 120 + 4 * 336 && std::mem::offset_of!(Mailbox, gpu_us) == 64);

/// What the DLL hears back.
#[derive(Default)]
pub struct Answer {
    pub drawn: bool,
    pub upscaled: bool,
    pub npu: bool,
    pub frames: u64,
    pub gpu_us: u32,
    pub npu_us: u32,
}

impl Mailbox {
    pub fn is_one(&self) -> bool { self.magic.load(Relaxed) == MAILBOX_MAGIC }

    /// A copy of a frame, since the DLL reuses its place.
    pub fn frame(&self, seq: u64) -> Frame {
        // The DLL wrote it on this same thread, before ringing.
        unsafe { self.slots[(seq % 4) as usize].get().read_volatile() }
    }

    pub fn xess_us(&self) -> u32 { self.xess_us.load(Relaxed) }

    pub fn set_live(&self, packed: u64) { self.live.store(packed, Release) }

    pub fn answer(&self, seq: u64, ready: bool, a: &Answer) {
        self.caps.store(if ready { 0b111 } else { 1 }, Relaxed);
        self.frames.store(a.frames, Relaxed);
        self.npu_us.store(a.npu_us, Relaxed);
        self.gpu_us.store(a.gpu_us, Relaxed);
        self.status.store(if a.upscaled { 0 } else if a.drawn { 1 } else { 2 }, Relaxed);
        let bits = u64::from(a.drawn) << 63 | u64::from(a.npu) << 62;
        self.ack.store(seq & 0xffff_ffff_ffff | bits, Release);
        self.ack_count.fetch_add(1, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings() {
        let ring = |magic: &[u8; 8], seq: u64| Ring::parse(&[magic.as_slice(), &seq.to_le_bytes()].concat());
        assert_eq!(ring(b"LW4RSFBD", 7), Some((Ring::Frame, 7)));
        assert_eq!(ring(b"4RSFMLET", 0), Some((Ring::XessBegins, 0)));
        assert_eq!(ring(b"4RSFMLET", 2), Some((Ring::XessRan, 2)));
        assert_eq!(ring(b"4RSFOLEH", 1), Some((Ring::Hello, 1)));
        assert_eq!(ring(b"whatever", 1), None);
        assert_eq!(Ring::parse(b"short"), None);
    }
}
