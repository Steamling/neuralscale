//! AMD's FidelityFX API, which games use for FSR 3.1 and FSR 4 (`amd_fidelityfx_dx12.dll`,
//! `amd_fidelityfx_vk.dll` and a few more names). It has five functions, and everything else is in
//! the structs passed to them, each of which begins with its type and may lead to another.

use crate::common::{self, put, ratio, Texture};
use crate::fsr::{self, Context, Description, Dispatch, MaskRequest, Resource};
use crate::fsr2_3::mode;
use crate::interop::Handles;
use crate::link::Link;
use crate::original;
use ash::vk;
use neuralscale_proto::{api, quality};
use std::ffi::{c_char, c_void};

type Code = u32;
const OK: Code = 0;
const UNKNOWN_TYPE: Code = 2;
const RUNTIME_ERROR: Code = 3;
const NO_PROVIDER: Code = 4;
const BAD_PARAMETER: Code = 6;

#[repr(C)]
pub struct Header {
    kind: u64,
    next: *mut Header,
}

mod kind {
    /// The part that says which effect it belongs to: 0 for what isn't an effect's.
    pub const EFFECT: u64 = 0xff_0000;
    pub const BACKEND_DX12: u64 = 2;
    pub const BACKEND_VULKAN: u64 = 0x100_0003;
    pub const BACKEND_VULKAN_OLD: u64 = 3;
    pub const VERSIONS: u64 = 4;
    pub const VERSION: u64 = 6;
    pub const UPSCALE: u64 = 0x1_0000;
    pub const FRAME: u64 = 0x1_0001;
    pub const RATIO: u64 = 0x1_0002;
    pub const RENDER_SIZE: u64 = 0x1_0003;
    pub const JITTER_PHASES: u64 = 0x1_0004;
    pub const JITTER: u64 = 0x1_0005;
    pub const MASK: u64 = 0x1_0006;
    pub const MEMORY: u64 = 0x1_0008;
    pub const MEMORY_BEFORE: u64 = 0x1_0009;
    pub const TEXTURES: u64 = 0x1_000a;
}

#[repr(C)]
struct Upscale {
    header: Header,
    flags: u32,
    render: [u32; 2],
    output: [u32; 2],
    on_message: *const c_void,
}

#[repr(C)]
struct BackendVulkan {
    header: Header,
    device: vk::Device,
    physical: vk::PhysicalDevice,
    get: *const c_void,
}

#[repr(C)]
struct BackendDx12 {
    header: Header,
    device: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Resource4 {
    object: *mut c_void,
    about: Description,
    usage: u32,
    state: u32,
}

impl Resource for Resource4 {
    fn texture(&self) -> Texture { Texture { object: self.object, view: 0, size: self.about.size, state: fsr::state(self.state) } }
}

#[repr(C)]
struct FrameToDo {
    header: Header,
    frame: Dispatch<Resource4, 0, 2>,
    meters: f32,
    flags: u32,
}

#[repr(C)]
struct MaskToDo {
    header: Header,
    request: MaskRequest<Resource4>,
}

#[repr(C)]
struct Versions {
    header: Header,
    /// What the versions are of.
    of: u64,
    device: *mut c_void,
    count: *mut u64,
    ids: *mut u64,
    names: *mut *const c_char,
}

#[repr(C)]
struct Version {
    header: Header,
    id: u64,
    name: *const c_char,
}

#[repr(C)]
struct Ratio {
    header: Header,
    mode: u32,
    ratio: *mut f32,
}

#[repr(C)]
struct RenderSize {
    header: Header,
    output: [u32; 2],
    mode: u32,
    w: *mut u32,
    h: *mut u32,
}

#[repr(C)]
struct JitterPhases {
    header: Header,
    render_w: u32,
    output_w: u32,
    phases: *mut i32,
}

#[repr(C)]
struct Jitter {
    header: Header,
    index: i32,
    phases: i32,
    x: *mut f32,
    y: *mut f32,
}

#[repr(C)]
struct MemoryUsage {
    header: Header,
    usage: *mut [u64; 2],
}

#[repr(C)]
struct MemoryUsageBefore {
    header: Header,
    device: *mut c_void,
    render: [u32; 2],
    output: [u32; 2],
    flags: u32,
    usage: *mut [u64; 2],
}

#[repr(C)]
struct Textures {
    header: Header,
    needed: u64,
    useful: u64,
}

const fn version(major: u64, minor: u64, patch: u64) -> u64 { major << 22 | minor << 12 | patch }
/// The versions a game can choose from. All are the same here, and the first is the default.
const VERSIONS: [(u64, &std::ffi::CStr); 2] = [(version(4, 1, 1), c"4.1.1"), (version(3, 1, 4), c"3.1.4")];

/// The structs a game passed, one after the other.
unsafe fn chain<'a>(first: *const Header) -> impl Iterator<Item = &'a Header> { std::iter::successors(first.as_ref(), |h| h.next.as_ref()) }

unsafe fn as_<T>(header: &Header) -> &T { &*std::ptr::from_ref(header).cast() }

#[no_mangle]
pub unsafe extern "system" fn ffxCreateContext(out: *mut *mut Context, first: *const Header, memory: *const c_void) -> Code {
    if out.is_null() || first.is_null() {
        return BAD_PARAMETER;
    }
    let find = |kinds: &[u64]| chain(first).find(|h| kinds.contains(&h.kind));
    // Frame generation and its swapchain go through here too, and those stay AMD's.
    let Some(about) = find(&[kind::UPSCALE]).map(|h| as_::<Upscale>(h)) else {
        return original::ffx().map_or(NO_PROVIDER, |amd| amd.create(out.cast(), first.cast(), memory));
    };
    let link = if let Some(h) = find(&[kind::BACKEND_VULKAN, kind::BACKEND_VULKAN_OLD]) {
        let given: &BackendVulkan = as_(h);
        Link::vulkan(Handles { device: given.device, physical: given.physical, instance: Default::default() })
    } else {
        find(&[kind::BACKEND_DX12]).and_then(|h| Link::dx12(as_::<BackendDx12>(h).device))
    };
    let Some(link) = link else { return NO_PROVIDER };
    let mut context = Context::new(link, about.flags, about.render, about.output);
    const NOT_LINEAR: u32 = 1 << 8;
    if about.flags & NOT_LINEAR != 0 {
        context.not_linear();
    }
    out.write(Box::into_raw(Box::new(context)));
    OK
}

#[no_mangle]
unsafe extern "system" fn ffxDestroyContext(context: *mut *mut Context, memory: *const c_void) -> Code {
    if let Some(amd) = original::owner(context.cast()) {
        return amd.destroy(context.cast(), memory);
    }
    if !context.is_null() && !(*context).is_null() {
        drop(Box::from_raw(context.replace(std::ptr::null_mut())));
    }
    OK
}

/// Settings for AMD's own upscaler and its debug output mean nothing here.
#[no_mangle]
unsafe extern "system" fn ffxConfigure(context: *mut *mut Context, first: *const Header) -> Code {
    original::owner(context.cast()).map_or(OK, |amd| amd.configure(context.cast(), first.cast()))
}

/// Whether a question is about something other than upscaling.
unsafe fn is_for_amd(question: *const Header) -> bool {
    let of = if (*question).kind == kind::VERSIONS { (*question.cast::<Versions>()).of } else { (*question).kind };
    !matches!(of & kind::EFFECT, 0 | kind::UPSCALE)
}

#[no_mangle]
unsafe extern "system" fn ffxQuery(context: *mut *mut Context, first: *mut Header) -> Code {
    if first.is_null() {
        return BAD_PARAMETER;
    }
    if let Some(amd) = original::owner(context.cast()).or_else(|| is_for_amd(first).then(original::ffx).flatten()) {
        return amd.query(context.cast(), first.cast());
    }
    let mut at = first;
    let mut code = UNKNOWN_TYPE;
    while !at.is_null() {
        match answer(at) {
            UNKNOWN_TYPE => {}
            OK => code = OK,
            wrong => return wrong,
        }
        at = (*at).next;
    }
    code
}

unsafe fn answer(question: *mut Header) -> Code {
    // a mode it doesn't know gets the size of the performance one
    let ratio_of = |given: u32| ratio(mode(given).unwrap_or(quality::PERFORMANCE));
    match (*question).kind {
        kind::VERSIONS => {
            let q = &*question.cast::<Versions>();
            if q.count.is_null() {
                return BAD_PARAMETER;
            }
            let known = if q.of & kind::EFFECT == kind::UPSCALE { &VERSIONS[..] } else { &[] };
            let room = q.count.read() as usize;
            if room == 0 || (q.ids.is_null() && q.names.is_null()) {
                q.count.write(known.len() as u64);
                return OK;
            }
            for (i, (id, name)) in known.iter().take(room).enumerate() {
                if !q.ids.is_null() {
                    q.ids.add(i).write(*id);
                }
                if !q.names.is_null() {
                    q.names.add(i).write(name.as_ptr());
                }
            }
            q.count.write(known.len().min(room) as u64);
        }
        kind::VERSION => {
            let q = &mut *question.cast::<Version>();
            (q.id, q.name) = (VERSIONS[0].0, VERSIONS[0].1.as_ptr());
        }
        kind::RATIO => {
            let q = &*question.cast::<Ratio>();
            put(q.ratio, ratio_of(q.mode));
        }
        kind::RENDER_SIZE => {
            let q = &*question.cast::<RenderSize>();
            let [w, h] = q.output.map(|size| (size as f32 / ratio_of(q.mode)) as u32);
            put(q.w, w);
            put(q.h, h);
        }
        kind::JITTER_PHASES => {
            let q = &*question.cast::<JitterPhases>();
            put(q.phases, common::jitter_phases(q.render_w as i32, q.output_w as i32));
        }
        kind::JITTER => {
            let q = &*question.cast::<Jitter>();
            let (x, y) = common::jitter(q.index, q.phases);
            put(q.x, x);
            put(q.y, y);
        }
        kind::MEMORY => put((*question.cast::<MemoryUsage>()).usage, fsr::MEMORY_USAGE),
        kind::MEMORY_BEFORE => put((*question.cast::<MemoryUsageBefore>()).usage, fsr::MEMORY_USAGE),
        kind::TEXTURES => {
            let q = &mut *question.cast::<Textures>();
            const COLOR_DEPTH_MOTION: u64 = 0b111;
            const EXPOSURE_AND_MASKS: u64 = 0b11_1000;
            (q.needed, q.useful) = (COLOR_DEPTH_MOTION, EXPOSURE_AND_MASKS);
        }
        _ => return UNKNOWN_TYPE,
    }
    OK
}

#[no_mangle]
unsafe extern "system" fn ffxDispatch(context: *mut *mut Context, first: *const Header) -> Code {
    if let Some(amd) = original::owner(context.cast()) {
        return amd.dispatch(context.cast(), first.cast());
    }
    let Some(context) = context.as_ref().and_then(|c| c.as_mut()) else { return BAD_PARAMETER };
    let mut code = UNKNOWN_TYPE;
    for work in chain(first) {
        match work.kind {
            kind::FRAME => {
                let work: &FrameToDo = as_(work);
                const SRGB_OR_PQ: u32 = 1 << 1 | 1 << 2;
                if work.flags & SRGB_OR_PQ != 0 {
                    context.not_linear();
                }
                if work.frame.commands.is_null() || !context.upscale(&work.frame, context.api([api::FSR4_VULKAN, api::FSR4_DX12])) {
                    return RUNTIME_ERROR;
                }
            }
            kind::MASK => context.skip_mask(as_::<MaskToDo>(work).request.mask.object),
            _ => continue,
        }
        code = OK;
    }
    code
}

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Resource4>() == 48 && offset_of!(Resource4, state) == 40);
    assert!(size_of::<Upscale>() == 48 && offset_of!(Upscale, output) == 28);
    assert!(size_of::<FrameToDo>() == 432 && offset_of!(FrameToDo, frame) == 16 && offset_of!(FrameToDo, flags) == 428);
    type Frame = Dispatch<Resource4, 0, 2>;
    assert!(offset_of!(Frame, output) == 312 - 16 && offset_of!(Frame, jitter) == 360 - 16 && offset_of!(Frame, sharpen) == 392 - 16);
    assert!(offset_of!(Frame, sharpness) == 396 - 16 && offset_of!(Frame, reset) == 408 - 16 && offset_of!(Frame, fov) == 420 - 16);
};
