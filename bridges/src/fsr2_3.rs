//! AMD's FSR 2 (`ffx_fsr2_api_x64.dll`) and FSR 3 (`ffx_fsr3upscaler_x64.dll`).
//!
//! The structs changed between versions without a version number in them, and a game brings any of
//! them. The sizes at the bottom are what AMD's own headers come to, for FSR 2.0 to 2.2 and for
//! the FidelityFX SDK 1.0 to 1.1.4.

use crate::common::{self, put, ratio, State, Texture};
use crate::fsr::{self, Context, Description, Dispatch, MaskRequest, Resource, TEXTURE_2D};
use crate::interop::Handles;
use crate::link::Link;
use crate::win;
use ash::vk;
use neuralscale_proto::{api, quality};
use std::ffi::c_void;

type Code = i32;
const OK: Code = 0;
const INVALID_POINTER: Code = 0x8000_0000_u32 as i32;
const INVALID_ENUM: Code = 0x8000_0009_u32 as i32;
const INVALID_ARGUMENT: Code = 0x8000_000a_u32 as i32;
const NULL_DEVICE: Code = 0x8000_000c_u32 as i32;
const BACKEND_API_ERROR: Code = 0x8000_000d_u32 as i32;

// ---- how each version hands over a texture

/// FSR 2.0
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource20 {
    object: *mut c_void,
    about: Description,
    state: u32,
    is_depth: u32,
    view: u64,
}

/// FSR 2.1 and 2.2
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource21 {
    object: *mut c_void,
    name: [u16; 64],
    about: Description,
    state: u32,
    is_depth: u32,
    view: u64,
}

/// FSR 3
#[repr(C)]
#[derive(Clone, Copy)]
struct Resource3 {
    object: *mut c_void,
    about: Description,
    usage: u32,
    state: u32,
    name: [u16; 64],
}

/// FSR 2 numbers the states of a texture one less than FSR 3 does, having fewer.
fn state2(bits: u32) -> State {
    const NAMES: [(u32, State); 4] = [(1 << 0, State::Write), (1 << 1, State::Read), (1 << 2, State::CopyFrom), (1 << 3, State::CopyTo)];
    NAMES.into_iter().find(|(bit, _)| bits & bit != 0).map_or(State::Any, |(_, s)| s)
}

impl Resource for Resource20 {
    fn texture(&self) -> Texture { Texture { object: self.object, view: 0, size: self.about.size, state: state2(self.state) } }
}

impl Resource for Resource21 {
    fn texture(&self) -> Texture { Texture { object: self.object, view: 0, size: self.about.size, state: state2(self.state) } }
}

impl Resource for Resource3 {
    fn texture(&self) -> Texture { Texture { object: self.object, view: 0, size: self.about.size, state: fsr::state(self.state) } }
}

type Dispatch20 = Dispatch<Resource20, 0, 1>;
type Dispatch21 = Dispatch<Resource21, 0, 1>;
type Dispatch30 = Dispatch<Resource3, 3, 1>;
type Dispatch310 = Dispatch<Resource3, 0, 2>;
type Dispatch31 = Dispatch<Resource3, 3, 2>;

// ---- what a context is made from

#[repr(C)]
struct Sizes {
    flags: u32,
    render: [u32; 2],
    output: [u32; 2],
}

/// AMD's list of functions that do the work, none of which we need, and the game's device.
#[repr(C)]
struct Backend<const FUNCTIONS: usize> {
    functions: [*const c_void; FUNCTIONS],
    scratch: *mut c_void,
    scratch_bytes: usize,
    device: *mut c_void,
}

/// FSR 2 and 3.0
#[repr(C)]
struct Create<const FUNCTIONS: usize> {
    sizes: Sizes,
    backend: Backend<FUNCTIONS>,
}

/// FSR 3.1
#[repr(C)]
struct Create31 {
    sizes: Sizes,
    on_message: *const c_void,
    backend: Backend<26>,
}

/// What FSR 3 on Vulkan passes as the device.
#[repr(C)]
struct VulkanDevice {
    device: vk::Device,
    physical: vk::PhysicalDevice,
    get: *const c_void,
}

/// Our part of the memory a game sets aside for a context.
#[repr(C)]
struct Slot {
    magic: u64,
    context: *mut Made,
}

const MAGIC: u64 = u64::from_le_bytes(*b"nscale23");

struct Made {
    context: Context,
    /// Whether it's FSR 3.1 rather than 3.0.
    v31: bool,
}

/// Whether something is a Direct3D object. Those start with a pointer to a table of functions, and
/// both the table and the functions are part of a program or DLL. Vulkan's devices have neither.
unsafe fn is_direct3d(device: *mut c_void) -> bool {
    let table = *device.cast::<*const *const c_void>();
    win::module_of(table.cast()).is_some() && win::module_of(*table).is_some()
}

unsafe fn create(slot: *mut Slot, sizes: &Sizes, device: *mut c_void, v31: bool, vulkan: impl FnOnce(*mut c_void) -> Handles) -> Code {
    if slot.is_null() || device.is_null() {
        return INVALID_POINTER;
    }
    let link = if is_direct3d(device) { Link::dx12(device) } else { Link::vulkan(vulkan(device)) };
    let Some(link) = link else { return NULL_DEVICE };
    let context = Context::new(link, sizes.flags, sizes.render, sizes.output);
    slot.write(Slot { magic: MAGIC, context: Box::into_raw(Box::new(Made { context, v31 })) });
    OK
}

unsafe fn made<'a>(slot: *mut Slot) -> Option<&'a mut Made> { slot.as_ref().filter(|s| s.magic == MAGIC)?.context.as_mut() }

unsafe fn destroy(slot: *mut Slot) -> Code {
    if slot.is_null() {
        return INVALID_POINTER;
    }
    if let Some(made) = made(slot) {
        slot.write(Slot { magic: 0, context: std::ptr::null_mut() });
        drop(Box::from_raw(made));
    }
    OK
}

fn result(done: bool) -> Code { if done { OK } else { BACKEND_API_ERROR } }

/// The quality modes, as every version of FSR numbers them.
pub fn mode(mode: u32) -> Option<u32> {
    [quality::NATIVE, quality::QUALITY, quality::BALANCED, quality::PERFORMANCE, quality::ULTRA_PERFORMANCE].get(mode as usize).copied()
}

unsafe fn render_size(w: *mut u32, h: *mut u32, output_w: u32, output_h: u32, mode_given: u32) -> Code {
    let Some(ratio) = mode(mode_given).map(ratio) else { return INVALID_ENUM };
    if w.is_null() || h.is_null() {
        return INVALID_POINTER;
    }
    w.write((output_w as f32 / ratio) as u32);
    h.write((output_h as f32 / ratio) as u32);
    OK
}

unsafe fn jitter(x: *mut f32, y: *mut f32, index: i32, phases: i32) -> Code {
    if x.is_null() || y.is_null() {
        return INVALID_POINTER;
    }
    if phases <= 0 {
        return INVALID_ARGUMENT;
    }
    let (jx, jy) = common::jitter(index, phases);
    x.write(jx);
    y.write(jy);
    OK
}

// ---- FSR 2

#[no_mangle]
unsafe extern "system" fn ffxFsr2ContextCreate(slot: *mut Slot, from: *const Create<12>) -> Code {
    let Some(from) = from.as_ref() else { return INVALID_POINTER };
    let device = |device| Handles { device: vk::Handle::from_raw(device as u64), instance: Default::default(), physical: Default::default() };
    create(slot, &from.sizes, from.backend.device, false, device)
}

#[no_mangle]
unsafe extern "system" fn ffxFsr2ContextDispatch(slot: *mut Slot, frame: *const c_void) -> Code {
    let (Some(made), false) = (made(slot), frame.is_null()) else { return INVALID_POINTER };
    let context = &mut made.context;
    let api = context.api([api::FSR2_VULKAN, api::FSR2_DX12]);
    let v20 = frame.cast::<Dispatch20>();
    // where 2.1 has a name, 2.0 says what kind of texture it is
    result(if (*v20).color.about.kind == TEXTURE_2D { context.upscale(&*v20, api) } else { context.upscale(&*frame.cast::<Dispatch21>(), api) })
}

#[no_mangle]
unsafe extern "system" fn ffxFsr2ContextGenerateReactiveMask(slot: *mut Slot, request: *const c_void) -> Code {
    let (Some(made), false) = (made(slot), request.is_null()) else { return INVALID_POINTER };
    let v20 = request.cast::<MaskRequest<Resource20>>();
    let mask = if (*v20).opaque.about.kind == TEXTURE_2D { (*v20).mask.object } else { (*request.cast::<MaskRequest<Resource21>>()).mask.object };
    made.context.skip_mask(mask);
    OK
}

#[no_mangle]
unsafe extern "system" fn ffxFsr2ContextDestroy(slot: *mut Slot) -> Code { destroy(slot) }

#[no_mangle]
extern "system" fn ffxFsr2GetUpscaleRatioFromQualityMode(given: u32) -> f32 { mode(given).map_or(0.0, ratio) }

#[no_mangle]
unsafe extern "system" fn ffxFsr2GetRenderResolutionFromQualityMode(w: *mut u32, h: *mut u32, output_w: u32, output_h: u32, mode: u32) -> Code {
    render_size(w, h, output_w, output_h, mode)
}

#[no_mangle]
extern "system" fn ffxFsr2GetJitterPhaseCount(render_w: i32, output_w: i32) -> i32 { common::jitter_phases(render_w, output_w) }

#[no_mangle]
unsafe extern "system" fn ffxFsr2GetJitterOffset(x: *mut f32, y: *mut f32, index: i32, phases: i32) -> Code { jitter(x, y, index, phases) }

/// The game passes the whole struct, which Windows does by its address.
#[no_mangle]
unsafe extern "system" fn ffxFsr2ResourceIsNull(resource: *const *mut c_void) -> bool { (*resource).is_null() }

// ---- FSR 3

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerContextCreate(slot: *mut Slot, from: *const c_void) -> Code {
    if from.is_null() {
        return INVALID_POINTER;
    }
    let device = |device: *mut c_void| {
        let given = &*device.cast::<VulkanDevice>();
        Handles { device: given.device, physical: given.physical, instance: Default::default() }
    };
    let v30 = &*from.cast::<Create<16>>();
    // 3.0 has a size here, of a few MB, and 3.1 one of the functions
    const SIZE: std::ops::Range<usize> = 1..1 << 30;
    if SIZE.contains(&v30.backend.scratch_bytes) {
        create(slot, &v30.sizes, v30.backend.device, false, device)
    } else {
        let v31 = &*from.cast::<Create31>();
        create(slot, &v31.sizes, v31.backend.device, true, device)
    }
}

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerContextDispatch(slot: *mut Slot, frame: *const c_void) -> Code {
    let (Some(made), false) = (made(slot), frame.is_null()) else { return INVALID_POINTER };
    let context = &mut made.context;
    let api = context.api([api::FSR3_VULKAN, api::FSR3_DX12]);
    if !made.v31 {
        return result(context.upscale(&*frame.cast::<Dispatch30>(), api));
    }
    // where 3.1.0 has the scale of the motion vectors, later ones say what kind of texture one is
    let v310 = frame.cast::<Dispatch310>();
    const FEW: u32 = 0xffff;
    result(if (*v310).mv_scale[0].to_bits() > FEW { context.upscale(&*v310, api) } else { context.upscale(&*frame.cast::<Dispatch31>(), api) })
}

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerContextGenerateReactiveMask(slot: *mut Slot, request: *const MaskRequest<Resource3>) -> Code {
    let (Some(made), Some(request)) = (made(slot), request.as_ref()) else { return INVALID_POINTER };
    made.context.skip_mask(request.mask.object);
    OK
}

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerContextDestroy(slot: *mut Slot) -> Code { destroy(slot) }

/// A texture the game should make, to share between FSR 3 and frame generation.
#[repr(C)]
#[derive(Clone, Copy)]
struct Wanted<Rest> {
    heap: u32,
    about: Description,
    usage: u32,
    state: u32,
    rest: Rest,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rest30 {
    data_bytes: u32,
    data: *const c_void,
    name: *const u16,
    id: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Rest31 {
    name: *const u16,
    id: u32,
    data: [u64; 3],
}

/// A name the way Windows writes it.
const fn wide(name: &str) -> [u16; 32] {
    let mut out = [0; 32];
    let mut i = 0;
    while i < name.len() {
        out[i] = name.as_bytes()[i] as u16;
        i += 1;
    }
    out
}

static NAMES: [[u16; 32]; 3] = [wide("ReconstructedPrevNearestDepth"), wide("DilatedDepth"), wide("DilatedMotionVectors")];

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerGetSharedResourceDescriptions(slot: *mut Slot, out: *mut c_void) -> Code {
    let (Some(made), false) = (made(slot), out.is_null()) else { return INVALID_POINTER };
    let size = made.context.largest_render();
    // a 32-bit integer, a float and two half floats, which got new numbers in 3.1
    let formats = if made.v31 { [8, 28, 18] } else { [7, 24, 14] };
    const WRITABLE: u32 = 2;
    fn wanted<Rest>(format: u32, size: [u32; 2], rest: Rest) -> Wanted<Rest> {
        Wanted { heap: 0, about: Description { kind: TEXTURE_2D, format, size, depth: 1, mips: 1, flags: 0 }, usage: WRITABLE, state: WRITABLE, rest }
    }
    for i in 0..3 {
        if made.v31 {
            out.cast::<Wanted<Rest31>>().add(i).write(wanted(formats[i], size, Rest31 { name: NAMES[i].as_ptr(), id: 0, data: [0; 3] }));
        } else {
            out.cast::<Wanted<Rest30>>().add(i).write(wanted(formats[i], size, Rest30 { data_bytes: 0, data: std::ptr::null(), name: NAMES[i].as_ptr(), id: 0 }));
        }
    }
    OK
}

#[no_mangle]
extern "system" fn ffxFsr3UpscalerGetUpscaleRatioFromQualityMode(given: u32) -> f32 { mode(given).map_or(0.0, ratio) }

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerGetRenderResolutionFromQualityMode(w: *mut u32, h: *mut u32, output_w: u32, output_h: u32, mode: u32) -> Code {
    render_size(w, h, output_w, output_h, mode)
}

#[no_mangle]
extern "system" fn ffxFsr3UpscalerGetJitterPhaseCount(render_w: i32, output_w: i32) -> i32 { common::jitter_phases(render_w, output_w) }

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerGetJitterOffset(x: *mut f32, y: *mut f32, index: i32, phases: i32) -> Code { jitter(x, y, index, phases) }

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerResourceIsNull(resource: *const *mut c_void) -> bool { (*resource).is_null() }

#[no_mangle]
extern "system" fn ffxFsr3UpscalerSetConstant(_: *mut Slot, _key: u32, _value: *const c_void) -> Code { OK }

#[no_mangle]
unsafe extern "system" fn ffxFsr3UpscalerContextGetGpuMemoryUsage(_: *mut Slot, usage: *mut [u64; 2]) -> Code {
    put(usage, fsr::MEMORY_USAGE);
    OK
}

#[no_mangle]
extern "system" fn ffxFsr3UpscalerSetGlobalDebugMessage(_: *const c_void, _level: u32) -> Code { OK }

#[no_mangle]
extern "system" fn ffxFsr3UpscalerGetEffectVersion() -> u32 { 3 << 22 | 1 << 12 | 4 }

// ---- AMD's helpers, which are in the same DLLs

#[no_mangle]
extern "system" fn ffxAssertReport(_file: *const u8, _line: i32, _condition: *const u8, _message: *const u8) -> bool { false }

#[no_mangle]
extern "system" fn ffxAssertSetPrintingCallback(_: *const c_void) {}

#[no_mangle]
extern "system" fn ffxPrintMessage(_kind: u32, _message: *const u16) {}

#[no_mangle]
extern "system" fn ffxSetPrintMessageCallback(_: *const c_void, _level: u32) {}

// ---- the sizes and places AMD's headers give

macro_rules! check {
    ($($t:ty = $size:literal $(, $f:ident $at:literal)*;)*) => { $(const _: () = assert!(size_of::<$t>() == $size $(&& std::mem::offset_of!($t, $f) == $at)*);)* };
}

check! {
    Resource20 = 56, about 8, state 36, view 48;
    Resource21 = 184, about 136, state 164, view 176;
    Resource3 = 176, about 8, state 40, name 44;
    Dispatch20 = 456, color 8, output 344, jitter 400, sizes 416, sharpness 428, reset 440, fov 452;
    Dispatch21 = 1352, color 8, output 1112, jitter 1296, sizes 1312, sharpness 1324, reset 1336, fov 1348;
    Dispatch30 = 1824, color 8, shared 1064, output 1592, jitter 1768, sizes 1784, sharpen 1792, sharpness 1796, reset 1808, fov 1820;
    Dispatch310 = 1304, output 1064, jitter 1240, sizes 1256, sharpen 1272, sharpness 1276, reset 1288, fov 1300;
    Dispatch31 = 1832, shared 1064, output 1592, jitter 1768, sizes 1784, sharpen 1800, sharpness 1804, reset 1816, fov 1828;
    Create<12> = 144, backend 24;
    Create<16> = 176, backend 24;
    Create31 = 264, on_message 24, backend 32;
    Backend<12> = 120, scratch 96, device 112;
    Backend<16> = 152, scratch 128, scratch_bytes 136, device 144;
    Backend<26> = 232, scratch 208, scratch_bytes 216, device 224;
    Wanted<Rest30> = 72, about 4;
    Wanted<Rest31> = 80, about 4;
}
