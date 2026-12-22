//! What the bridge DLLs inside the game and this layer say to each other. The DLLs create two
//! buffers with sizes nothing else uses; the layer recognizes them by that. A frame is described
//! in the mailbox buffer, and a `vkCmdUpdateBuffer` on the marker buffer is the doorbell.
//!
//! The DLLs run as x86-64 and the layer as ARM64 or x86-64, so every struct here has the same
//! fixed layout on both sides.

use ash::vk;

pub const FLAG_RESET: u32 = 1 << 0;
pub const FLAG_HDR: u32 = 1 << 1;
pub const FLAG_DEPTH_INVERTED: u32 = 1 << 3;
pub const FLAG_DISPLAY_RES_MV: u32 = 1 << 4;
pub const FLAG_MV_JITTERED: u32 = 1 << 6;
pub const FLAG_AUTO_EXPOSURE: u32 = 1 << 7;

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
