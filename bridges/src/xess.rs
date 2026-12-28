//! Intel's XeSS (`libxess.dll`), for Direct3D 12 and Vulkan.

use crate::common::{quality_of, ratio, State, Texture};
use crate::interop::Handles;
use crate::link::Link;
use ash::vk::{self, Handle};
use neuralscale_proto::{api, flag, quality, Frame, ImageRef};
use std::ffi::{c_char, c_void};

type Code = i32;
const OK: Code = 0;
const UNSUPPORTED_DEVICE: Code = -1;
const UNINITIALIZED: Code = -3;
const INVALID_ARGUMENT: Code = -4;
const DEVICE_ERROR: Code = -6;
const NOT_IMPLEMENTED: Code = -7;
const INVALID_CONTEXT: Code = -8;

/// What `Init::flags` can say.
mod init {
    pub const HIGH_RES_MV: u32 = 1 << 0;
    pub const INVERTED_DEPTH: u32 = 1 << 1;
    pub const EXPOSURE_TEXTURE: u32 = 1 << 2;
    pub const RESPONSIVE_MASK: u32 = 1 << 3;
    /// Motion vectors count in halves of the screen, upwards.
    pub const NDC_VELOCITY: u32 = 1 << 4;
    pub const NOT_HDR: u32 = 1 << 6;
    pub const JITTERED_MV: u32 = 1 << 7;
    pub const AUTO_EXPOSURE: u32 = 1 << 8;
}

/// The two APIs' versions differ only in the type of the last field.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Init {
    output: [u32; 2],
    quality: u32,
    flags: u32,
    nodes: [u32; 2],
    buffer_heap: u64,
    buffer_at: u64,
    texture_heap: u64,
    texture_at: u64,
    pipelines: u64,
}

/// A texture on Vulkan. On Direct3D it's only a pointer.
#[repr(C)]
struct VulkanImage {
    view: vk::ImageView,
    image: vk::Image,
    part: vk::ImageSubresourceRange,
    format: vk::Format,
    size: [u32; 2],
}

/// One frame.
#[repr(C)]
struct Execute<T> {
    color: T,
    motion: T,
    depth: T,
    exposure: T,
    responsive: T,
    output: T,
    jitter: [f32; 2],
    exposure_scale: f32,
    reset: u32,
    input: [u32; 2],
    color_at: [u32; 2],
    motion_at: [u32; 2],
    depth_at: [u32; 2],
    responsive_at: [u32; 2],
    reserved: [u32; 2],
    output_at: [u32; 2],
}

trait Image {
    fn texture(&self, state: State) -> Texture;
}

impl Image for *mut c_void {
    fn texture(&self, state: State) -> Texture { Texture::new(*self, state) }
}

impl Image for VulkanImage {
    fn texture(&self, state: State) -> Texture { Texture { object: self.image.as_raw() as *mut c_void, view: self.view.as_raw(), size: self.size, state } }
}

pub struct Context {
    link: Link,
    init: Option<Init>,
    first: bool,
    jitter_scale: [f32; 2],
    velocity_scale: [f32; 2],
    exposure: f32,
    responsive_limit: f32,
}

fn quality(setting: u32) -> Option<u32> {
    use neuralscale_proto::quality::*;
    // ultra quality has two steps with Intel
    [ULTRA_PERFORMANCE, PERFORMANCE, BALANCED, QUALITY, ULTRA_QUALITY, ULTRA_QUALITY, NATIVE].get(setting.checked_sub(100)? as usize).copied()
}

impl Context {
    unsafe fn execute<T: Image>(&mut self, commands: *mut c_void, e: &Execute<T>, api: u32) -> Code {
        let Some(init) = self.init else { return UNINITIALIZED };
        let has = |flag| init.flags & flag != 0;
        let render = if e.input.contains(&0) { init.output } else { e.input };
        let velocity = if has(init::NDC_VELOCITY) {
            let [w, h] = if has(init::HIGH_RES_MV) { init.output } else { render };
            [w as f32 * 0.5, h as f32 * -0.5]
        } else {
            [1.0; 2]
        };
        let mut flags = [(init::INVERTED_DEPTH, flag::DEPTH_INVERTED), (init::HIGH_RES_MV, flag::DISPLAY_RES_MV), (init::JITTERED_MV, flag::MV_JITTERED), (init::AUTO_EXPOSURE, flag::AUTO_EXPOSURE)]
            .into_iter()
            .filter(|(given, _)| has(*given))
            .fold(0, |all, (_, f)| all | f);
        flags |= flag::NOT_EXPOSED;
        if !has(init::NOT_HDR) {
            flags |= flag::HDR;
        }
        if e.reset != 0 || std::mem::take(&mut self.first) {
            flags |= flag::RESET;
        }
        let mut picture = |image: &T, state, [x, y]: [u32; 2]| ImageRef { x: x as u16, y: y as u16, ..self.link.picture(image.texture(state)) };
        let start = [0; 2];
        let frame = Frame {
            color: picture(&e.color, State::Read, e.color_at),
            motion: picture(&e.motion, State::Read, e.motion_at),
            depth: picture(&e.depth, State::Read, e.depth_at),
            output: picture(&e.output, State::Write, e.output_at),
            exposure: if has(init::EXPOSURE_TEXTURE) { picture(&e.exposure, State::Read, start) } else { ImageRef::default() },
            reactive: if has(init::RESPONSIVE_MASK) { picture(&e.responsive, State::Read, e.responsive_at) } else { ImageRef::default() },
            render_w: render[0],
            render_h: render[1],
            output_w: init.output[0],
            output_h: init.output[1],
            jitter_x: e.jitter[0] * self.jitter_scale[0],
            jitter_y: e.jitter[1] * self.jitter_scale[1],
            mv_scale_x: velocity[0] * self.velocity_scale[0],
            mv_scale_y: velocity[1] * self.velocity_scale[1],
            // what the colors are still to be multiplied by, where the others say what they were
            pre_exposure: 1.0 / (if e.exposure_scale > 0.0 { e.exposure_scale } else { 1.0 } * self.exposure),
            flags,
            api,
            quality: quality(init.quality).unwrap_or_else(|| quality_of(render[0], init.output[0])),
            ..Default::default()
        };
        if self.link.upscale(commands, &frame) { OK } else { DEVICE_ERROR }
    }
}

unsafe fn create(link: Option<Link>, out: *mut *mut Context) -> Code {
    if out.is_null() {
        return INVALID_ARGUMENT;
    }
    let Some(link) = link else { return UNSUPPORTED_DEVICE };
    let context = Context { link, init: None, first: true, jitter_scale: [1.0; 2], velocity_scale: [1.0; 2], exposure: 1.0, responsive_limit: 1.0 };
    out.write(Box::into_raw(Box::new(context)));
    OK
}

unsafe fn init(context: *mut Context, with: *const Init) -> Code {
    let Some(context) = context.as_mut() else { return INVALID_CONTEXT };
    let Some(with) = with.as_ref() else { return INVALID_ARGUMENT };
    context.init = Some(*with);
    context.first = true;
    OK
}

unsafe fn get_init(context: *mut Context, out: *mut Init) -> Code {
    let Some(context) = context.as_ref() else { return INVALID_CONTEXT };
    match context.init {
        None => UNINITIALIZED,
        Some(_) if out.is_null() => INVALID_ARGUMENT,
        Some(init) => {
            out.write(init);
            OK
        }
    }
}

unsafe fn execute<T: Image>(context: *mut Context, commands: *mut c_void, frame: *const Execute<T>, api: u32) -> Code {
    let Some(context) = context.as_mut() else { return INVALID_CONTEXT };
    match frame.as_ref() {
        Some(frame) if !commands.is_null() => context.execute(commands, frame, api),
        _ => INVALID_ARGUMENT,
    }
}

/// The two numbers a game can set and get back.
unsafe fn get2(context: *mut Context, x: *mut f32, y: *mut f32, which: impl FnOnce(&Context) -> [f32; 2]) -> Code {
    let Some(context) = context.as_ref() else { return INVALID_CONTEXT };
    if x.is_null() || y.is_null() {
        return INVALID_ARGUMENT;
    }
    let [a, b] = which(context);
    x.write(a);
    y.write(b);
    OK
}

unsafe fn set(context: *mut Context, change: impl FnOnce(&mut Context)) -> Code { context.as_mut().map_or(INVALID_CONTEXT, |c| { change(c); OK }) }

unsafe fn give<T>(out: *mut T, value: T) -> Code {
    if out.is_null() {
        return INVALID_ARGUMENT;
    }
    out.write(value);
    OK
}

// ---- for both APIs

#[no_mangle]
unsafe extern "system" fn xessGetVersion(out: *mut [u16; 4]) -> Code { give(out, [1, 3, 1, 0]) }

#[no_mangle]
unsafe extern "system" fn xessGetIntelXeFXVersion(_: *mut Context, out: *mut [u16; 4]) -> Code { give(out, [0; 4]) }

#[repr(C)]
struct Properties {
    descriptors: u32,
    buffer_heap: u64,
    texture_heap: u64,
}

#[no_mangle]
unsafe extern "system" fn xessGetProperties(_: *mut Context, _output: *const [u32; 2], out: *mut Properties) -> Code {
    // nothing uses these, but a game may not expect 0
    give(out, Properties { descriptors: 1, buffer_heap: 1 << 16, texture_heap: 1 << 16 })
}

/// Always Intel's older steps, which render a little more than its newer ones and are the same
/// as everyone else's.
unsafe fn render_size(output: *const [u32; 2], setting: u32, out: *mut [u32; 2]) -> Code {
    let Some(output) = output.as_ref() else { return INVALID_ARGUMENT };
    let ratio = ratio(quality(setting).unwrap_or(quality::BALANCED));
    give(out, output.map(|size| (size as f32 / ratio) as u32))
}

#[no_mangle]
unsafe extern "system" fn xessGetInputResolution(_: *mut Context, output: *const [u32; 2], setting: u32, out: *mut [u32; 2]) -> Code { render_size(output, setting, out) }

#[no_mangle]
unsafe extern "system" fn xessGetOptimalInputResolution(_: *mut Context, output: *const [u32; 2], setting: u32, best: *mut [u32; 2], least: *mut [u32; 2], most: *mut [u32; 2]) -> Code {
    let code = render_size(output, setting, best);
    if code == OK {
        const ULTRA_PERFORMANCE: u32 = 100;
        render_size(output, ULTRA_PERFORMANCE, least);
        const NATIVE: u32 = 106;
        render_size(output, NATIVE, most);
    }
    code
}

#[no_mangle]
unsafe extern "system" fn xessGetJitterScale(context: *mut Context, x: *mut f32, y: *mut f32) -> Code { get2(context, x, y, |c| c.jitter_scale) }

#[no_mangle]
unsafe extern "system" fn xessSetJitterScale(context: *mut Context, x: f32, y: f32) -> Code { set(context, |c| c.jitter_scale = [x, y]) }

#[no_mangle]
unsafe extern "system" fn xessGetVelocityScale(context: *mut Context, x: *mut f32, y: *mut f32) -> Code { get2(context, x, y, |c| c.velocity_scale) }

#[no_mangle]
unsafe extern "system" fn xessSetVelocityScale(context: *mut Context, x: f32, y: f32) -> Code { set(context, |c| c.velocity_scale = [x, y]) }

#[no_mangle]
unsafe extern "system" fn xessGetExposureMultiplier(context: *mut Context, out: *mut f32) -> Code { context.as_ref().map_or(INVALID_CONTEXT, |c| give(out, c.exposure)) }

#[no_mangle]
unsafe extern "system" fn xessSetExposureMultiplier(context: *mut Context, scale: f32) -> Code { set(context, |c| c.exposure = if scale > 0.0 { scale } else { 1.0 }) }

#[no_mangle]
unsafe extern "system" fn xessGetMaxResponsiveMaskValue(context: *mut Context, out: *mut f32) -> Code { context.as_ref().map_or(INVALID_CONTEXT, |c| give(out, c.responsive_limit)) }

#[no_mangle]
unsafe extern "system" fn xessSetMaxResponsiveMaskValue(context: *mut Context, value: f32) -> Code {
    if !(0.0..=1.0).contains(&value) {
        return INVALID_ARGUMENT;
    }
    set(context, |c| c.responsive_limit = value)
}

#[no_mangle]
unsafe extern "system" fn xessDestroyContext(context: *mut Context) -> Code {
    if context.is_null() {
        return INVALID_CONTEXT;
    }
    drop(Box::from_raw(context));
    OK
}

/// Things that are always fine and change nothing.
macro_rules! accept {
    ($($name:ident($($arg:ty),*);)*) => { $(#[no_mangle] extern "system" fn $name($(_: $arg),*) -> Code { OK })* };
}

accept! {
    xessIsOptimalDriver(*mut Context);
    xessSetLoggingCallback(*mut Context, u32, *const c_void);
    xessForceLegacyScaleFactors(*mut Context, bool);
    xessGetPipelineBuildStatus(*mut Context);
    xessSelectNetworkModel(*mut Context, u32);
    xessStartDump(*mut Context, *const c_void);
    xessSetContextParameterF(*mut Context, *const c_char, f32);
    xessD3D12BuildPipelines(*mut Context, *mut c_void, bool, u32);
    xessVKBuildPipelines(*mut Context, u64, bool, u32);
    xessVKGetRequiredDeviceFeatures(vk::Instance, vk::PhysicalDevice, *mut *mut c_void);
}

/// Things there are none of.
macro_rules! nothing {
    ($($name:ident => $code:expr;)*) => { $(#[no_mangle] unsafe extern "system" fn $name(_: *mut Context, out: *mut *mut c_void) -> Code { give(out, std::ptr::null_mut()); $code })* };
}

nothing! {
    xessGetProfilingData => OK;
    xessD3D12GetProfilingData => OK;
    xessD3D12GetResourcesToDump => NOT_IMPLEMENTED;
    xessVKGetResourcesToDump => NOT_IMPLEMENTED;
}

// ---- Direct3D 12

#[no_mangle]
unsafe extern "system" fn xessD3D12CreateContext(device: *mut c_void, out: *mut *mut Context) -> Code { create(Link::dx12(device), out) }

#[no_mangle]
unsafe extern "system" fn xessD3D12Init(context: *mut Context, with: *const Init) -> Code { init(context, with) }

#[no_mangle]
unsafe extern "system" fn xessD3D12GetInitParams(context: *mut Context, out: *mut Init) -> Code { get_init(context, out) }

#[no_mangle]
unsafe extern "system" fn xessD3D12Execute(context: *mut Context, list: *mut c_void, frame: *const Execute<*mut c_void>) -> Code { execute(context, list, frame, api::XESS_DX12) }

// ---- Vulkan

#[no_mangle]
unsafe extern "system" fn xessVKGetRequiredInstanceExtensions(count: *mut u32, names: *mut *const *const c_char, version: *mut u32) -> Code {
    give(count, 0);
    give(names, std::ptr::null());
    give(version, vk::API_VERSION_1_1);
    OK
}

#[no_mangle]
unsafe extern "system" fn xessVKGetRequiredDeviceExtensions(_: vk::Instance, _: vk::PhysicalDevice, count: *mut u32, names: *mut *const *const c_char) -> Code {
    give(count, 0);
    give(names, std::ptr::null());
    OK
}

#[no_mangle]
unsafe extern "system" fn xessVKCreateContext(instance: vk::Instance, physical: vk::PhysicalDevice, device: vk::Device, out: *mut *mut Context) -> Code {
    create(Link::vulkan(Handles { instance, physical, device }), out)
}

#[no_mangle]
unsafe extern "system" fn xessVKInit(context: *mut Context, with: *const Init) -> Code { init(context, with) }

#[no_mangle]
unsafe extern "system" fn xessVKGetInitParams(context: *mut Context, out: *mut Init) -> Code { get_init(context, out) }

#[no_mangle]
unsafe extern "system" fn xessVKExecute(context: *mut Context, commands: *mut c_void, frame: *const Execute<VulkanImage>) -> Code { execute(context, commands, frame, api::XESS_VULKAN) }

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Init>() == 64 && offset_of!(Init, buffer_heap) == 24);
    assert!(size_of::<VulkanImage>() == 48 && offset_of!(VulkanImage, format) == 36);
    assert!(size_of::<Properties>() == 24);
    type Dx12 = Execute<*mut c_void>;
    assert!(offset_of!(Dx12, jitter) == 48 && offset_of!(Dx12, color_at) == 72 && offset_of!(Dx12, output_at) == 112);
    type Vulkan = Execute<VulkanImage>;
    assert!(offset_of!(Vulkan, jitter) == 288 && offset_of!(Vulkan, output_at) == 352 && size_of::<Vulkan>() == 360);
};
