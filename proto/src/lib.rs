//! What the bridge DLL inside the game and the Vulkan layer say to each other. The DLL creates a
//! buffer with a mailbox in it, which the layer recognizes by its size and its magic number. A
//! frame is described in the mailbox, and a `vkCmdUpdateBuffer` on it is the doorbell: the layer
//! sees that call, and puts its own work there instead.
//!
//! The DLL runs as x86-64 and the layer as ARM64 or x86-64, so every struct here has the same
//! fixed layout on both sides.

use ash::vk;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Release}};

/// `Frame::flags`
pub mod flag {
    /// Nothing of the last frames is of any use, as after a scene cut.
    pub const RESET: u32 = 1 << 0;
    pub const HDR: u32 = 1 << 1;
    pub const DEPTH_INVERTED: u32 = 1 << 3;
    /// The motion vectors are as big as the output, not the render.
    pub const DISPLAY_RES_MV: u32 = 1 << 4;
    pub const SHARPEN: u32 = 1 << 5;
    /// The motion vectors include the camera's jitter.
    pub const MV_JITTERED: u32 = 1 << 6;
    pub const AUTO_EXPOSURE: u32 = 1 << 7;
    /// The colors still have to be divided by `pre_exposure` to look right, even without an exposure image.
    pub const NOT_EXPOSED: u32 = 1 << 8;
}

/// `Frame::api`: how the game asked.
pub mod api {
    pub const FSR4_VULKAN: u32 = 1;
    pub const FSR4_DX12: u32 = 2;
    pub const DLSS_VULKAN: u32 = 3;
    pub const DLSS_DX12: u32 = 4;
    pub const XESS_VULKAN: u32 = 5;
    pub const XESS_DX12: u32 = 6;
    pub const FSR3_VULKAN: u32 = 7;
    pub const FSR3_DX12: u32 = 8;
    pub const FSR2_VULKAN: u32 = 9;
    pub const FSR2_DX12: u32 = 10;
    pub const DLSS_DX11: u32 = 11;
}

/// `Frame::quality`: the game's own quality setting. 0 is unknown.
pub mod quality {
    pub const NATIVE: u32 = 1;
    pub const QUALITY: u32 = 2;
    pub const BALANCED: u32 = 3;
    pub const PERFORMANCE: u32 = 4;
    pub const ULTRA_PERFORMANCE: u32 = 5;
    pub const ULTRA_QUALITY: u32 = 6;
}

/// One of the game's images. Zero means "not given" for every field.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct ImageRef {
    pub image: u64,
    pub view: u64,
    pub format: i32,
    pub layout: i32,
    /// How big the image is, if the game said.
    pub width: u32,
    pub height: u32,
    /// Where the picture starts in it.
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

/// A frame to upscale.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Frame {
    /// Its number, which `put` fills in.
    pub seq: u64,
    pub color: ImageRef,
    pub depth: ImageRef,
    pub motion: ImageRef,
    pub output: ImageRef,
    /// Where the game wants less history kept (DLSS calls it the bias mask).
    pub reactive: ImageRef,
    /// The game's own exposure, as a 1x1 image.
    pub exposure: ImageRef,
    pub render_w: u32,
    pub render_h: u32,
    pub output_w: u32,
    pub output_h: u32,
    pub jitter_x: f32,
    pub jitter_y: f32,
    pub mv_scale_x: f32,
    pub mv_scale_y: f32,
    /// What the game has multiplied the colors by already. AMD and NVIDIA call it the same.
    pub pre_exposure: f32,
    pub sharpness: f32,
    /// The camera's vertical field of view, or 0 if the game didn't say.
    pub camera_fov_y: f32,
    pub flags: u32,
    pub api: u32,
    pub quality: u32,
}

const _: () = assert!(size_of::<ImageRef>() == 40 && size_of::<Frame>() == 304);

/// What a doorbell means.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ring {
    /// Is anyone there?
    Hello,
    /// A frame to upscale.
    Frame,
}

/// What a doorbell writes: a magic number and the frame's number.
pub type Bell = [u64; 2];

impl Ring {
    const fn magic(self) -> u64 {
        match self {
            Self::Frame => 0x4442_4653_5234_574c,
            Self::Hello => 0x4845_4c4f_4653_5234,
        }
    }

    pub fn bell(self, seq: u64) -> Bell { [self.magic(), seq] }

    pub fn parse([magic, seq]: Bell) -> Option<(Self, u64)> { [Self::Frame, Self::Hello].into_iter().find(|r| r.magic() == magic).map(|r| (r, seq)) }
}

/// How many frames fit in a mailbox. Only the newest is ever read.
const PLACES: u64 = 4;
const MAGIC: u64 = u64::from_le_bytes(*b"nscale01");
const DRAWN: u64 = 1 << 63;

/// The DLL fills in a frame and rings, and the layer answers before `vkCmdUpdateBuffer` returns.
#[repr(C)]
pub struct Mailbox {
    magic: AtomicU64,
    /// The number of the last frame seen, with the top bit set if something was drawn.
    answer: AtomicU64,
    /// Where the doorbell is.
    bell: UnsafeCell<Bell>,
    frames: [UnsafeCell<Frame>; PLACES as usize],
}

impl Mailbox {
    /// The size and use of the buffer.
    pub const BYTES: u64 = size_of::<Self>() as u64;
    pub const USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::TRANSFER_DST;
    pub const BELL_AT: u64 = std::mem::offset_of!(Self, bell) as u64;
}

/// The layer's side.
impl Mailbox {
    pub fn is_one(&self) -> bool { self.magic.load(Acquire) == MAGIC }

    /// A copy of a frame, since the DLL reuses its place.
    pub fn frame(&self, seq: u64) -> Option<Frame> {
        // The DLL wrote it on this same thread, before ringing.
        let frame = unsafe { self.frames[(seq % PLACES) as usize].get().read_volatile() };
        (frame.seq == seq).then_some(frame)
    }

    pub fn answer(&self, seq: u64, drawn: bool) { self.answer.store(seq | if drawn { DRAWN } else { 0 }, Release) }
}

/// The DLL's side.
impl Mailbox {
    /// Makes a zeroed buffer one the layer recognizes.
    pub fn open(&self) { self.magic.store(MAGIC, Release) }

    /// Puts a frame in, before ringing with the same number.
    pub fn put(&self, seq: u64, frame: &Frame) {
        // The layer only reads a frame while this thread is ringing for it.
        unsafe { self.frames[(seq % PLACES) as usize].get().write_volatile(Frame { seq, ..*frame }) }
    }

    /// Whether the layer is there at all, after ringing.
    pub fn answered(&self, seq: u64) -> bool { self.answer.load(Acquire) & !DRAWN == seq }

    /// Whether the layer drew something for this frame.
    pub fn drawn(&self, seq: u64) -> bool { self.answer.load(Acquire) == seq | DRAWN }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rings() {
        let bell = |magic: &[u8; 8], seq: u64| [u64::from_le_bytes(*magic), seq];
        assert_eq!(Ring::parse(bell(b"LW4RSFBD", 7)), Some((Ring::Frame, 7)));
        assert_eq!(Ring::parse(bell(b"4RSFOLEH", 1)), Some((Ring::Hello, 1)));
        assert_eq!(Ring::parse(bell(b"whatever", 1)), None);
        assert_eq!(Ring::parse(Ring::Frame.bell(9)), Some((Ring::Frame, 9)));
    }

    #[test]
    fn there_and_back() {
        let mailbox: Box<Mailbox> = unsafe { Box::new(std::mem::zeroed()) };
        assert!(!mailbox.is_one());
        mailbox.open();
        assert!(mailbox.is_one());
        let frame = Frame { render_w: 1280, api: api::DLSS_DX12, ..Default::default() };
        mailbox.put(6, &frame);
        assert_eq!(mailbox.frame(6), Some(Frame { seq: 6, ..frame }));
        assert_eq!(mailbox.frame(2), None);
        assert!(!mailbox.drawn(6));
        mailbox.answer(6, true);
        assert!(mailbox.drawn(6) && !mailbox.drawn(5));
        mailbox.answer(7, false);
        assert!(mailbox.answered(7) && !mailbox.drawn(7));
    }
}
