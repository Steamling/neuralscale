//! Lets the parts still in C call the ones that are done. It goes away with the last C file.

use crate::fsr3::Fsr3;
use crate::fsr4::{Fsr4, Network};
use crate::fsr4_full::Full;
use crate::fsr4_lite::Lite;
use crate::gpu::{Gpu, Has};
use crate::inputs::{Done, Job, Picture, Reason};
use crate::proto::{Frame, ImageRef};
use crate::sgsr2::Sgsr2;
use ash::vk;
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;
use std::sync::Arc;

/// The start of the C side's `WlVkDispatch`.
#[repr(C)]
pub struct Dispatch {
    instance: vk::Instance,
    physical: vk::PhysicalDevice,
    device: vk::Device,
    queue_family: u32,
    /// desc_buf, mut_desc, ext_ahb, bda, f16, i8, int_dot, sync2, qf_foreign, compute_derivs,
    /// 8bit_storage, 16bit_storage, timestamps
    has: [i32; 13],
    timestamp_period: f32,
    subgroups: [u32; 3],
    properties: *const c_void,
    properties2: *const c_void,
    memory_properties: vk::PFN_vkGetPhysicalDeviceMemoryProperties,
    format_properties: *const c_void,
    queue_properties: *const c_void,
    get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
}

extern "C" {
    fn wl_fsr4_lookup_image_info(device: vk::Device, image: vk::Image, format: *mut vk::Format, w: *mut u32, h: *mut u32, usage: *mut vk::ImageUsageFlags) -> i32;
}

unsafe fn gpu(d: &Dispatch) -> Arc<Gpu> {
    let mut memory = Default::default();
    (d.memory_properties)(d.physical, &mut memory);
    let load = |name: &CStr| (d.get_device_proc_addr)(d.device, name.as_ptr()).map_or(std::ptr::null(), |f| f as *const c_void);
    let on = |i: usize| d.has[i] != 0;
    let has = Has { f16: on(4), dot: on(6), quads: on(9), i8: on(5), mutable: on(1), address: on(3) };
    Gpu::new(ash::Device::load_with(load, d.device), has, memory, on(12).then_some(d.timestamp_period))
}

unsafe fn create<T>(d: *const Dispatch, dir: *const c_char, make: impl Fn(&Arc<Gpu>, &Path) -> Option<T>) -> *mut (T, vk::Device) {
    let (Some(d), false) = (d.as_ref(), dir.is_null()) else { return std::ptr::null_mut() };
    let Ok(dir) = CStr::from_ptr(dir).to_str() else { return std::ptr::null_mut() };
    make(&gpu(d), Path::new(dir)).map_or(std::ptr::null_mut(), |t| Box::into_raw(Box::new((t, d.device))))
}

macro_rules! exports {
    ($ty:ty, $create:ident, $destroy:ident, $reset:ident, $ready:ident, $dispatch:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $create(d: *const Dispatch, dir: *const c_char) -> *mut ($ty, vk::Device) { create(d, dir, <$ty>::new) }
        #[no_mangle]
        pub unsafe extern "C" fn $destroy(g: *mut ($ty, vk::Device)) { if !g.is_null() { drop(Box::from_raw(g)) } }
        #[no_mangle]
        pub unsafe extern "C" fn $reset(g: *mut ($ty, vk::Device)) { if let Some(g) = g.as_mut() { g.0.reset() } }
        #[no_mangle]
        pub unsafe extern "C" fn $ready(g: *const ($ty, vk::Device)) -> i32 { i32::from(!g.is_null()) }
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $dispatch(
            g: *mut ($ty, vk::Device), cb: vk::CommandBuffer, frame: *const Frame,
            color: vk::Image, color_format: vk::Format, color_w: u32, color_h: u32,
            depth: vk::Image, depth_format: vk::Format, motion: vk::Image, motion_format: vk::Format,
            output: vk::Image, out_w: u32, out_h: u32, sharpness: f32,
            out_us: *mut u32, out_frames: *mut u64, out_reason: *mut *const c_char,
        ) -> i32 {
            let (Some((g, device)), Some(frame)) = (g.as_mut(), frame.as_ref()) else { return 0 };
            let given = |r: &ImageRef| picture(*device, vk::Handle::from_raw(r.image), vk::Format::from_raw(r.format));
            let job = Job {
                frame, color: Picture { image: color, format: color_format }, color_w, color_h,
                depth: Picture { image: depth, format: depth_format }, motion: Picture { image: motion, format: motion_format },
                reactive: given(&frame.reactive), exposure: given(&frame.exposure),
                output: Picture { image: output, format: vk::Format::UNDEFINED }, output_writable: false, out_w, out_h, sharpness,
            };
            finish(g.upscale(cb, &job), out_us, out_frames, out_reason)
        }
    };
}

unsafe fn picture(device: vk::Device, image: vk::Image, mut format: vk::Format) -> Picture {
    if image != vk::Image::null() && format == vk::Format::UNDEFINED {
        let null = std::ptr::null_mut();
        wl_fsr4_lookup_image_info(device, image, &mut format, null, null, std::ptr::null_mut());
    }
    Picture { image, format }
}

/// The C side keeps the pointer, so the few names there are get leaked once each.
fn c_name(text: &str) -> *const c_char {
    static NAMES: std::sync::Mutex<Vec<&CStr>> = std::sync::Mutex::new(Vec::new());
    let mut names = NAMES.lock().unwrap();
    if let Some(n) = names.iter().find(|n| n.to_bytes() == text.as_bytes()) { return n.as_ptr() }
    names.push(Box::leak(std::ffi::CString::new(text).unwrap().into_boxed_c_str()));
    names[names.len() - 1].as_ptr()
}

unsafe fn finish(done: Result<Done, Reason>, out_us: *mut u32, out_frames: *mut u64, out_reason: *mut *const c_char) -> i32 {
    if let Some(r) = out_reason.as_mut() { *r = c_name(match &done { Ok(d) => d.how, Err(e) => e }) }
    let Ok(d) = done else { return 0 };
    if let Some(u) = out_us.as_mut() { *u = d.gpu_us }
    if let Some(n) = out_frames.as_mut() { *n = d.frames }
    2
}

exports!(Sgsr2, wl_sgsr2_gpu_create, wl_sgsr2_gpu_destroy, wl_sgsr2_gpu_reset, wl_sgsr2_gpu_is_ready, wl_sgsr2_gpu_dispatch);
exports!(Fsr3, wl_fsr3_gpu_create, wl_fsr3_gpu_destroy, wl_fsr3_gpu_reset, wl_fsr3_gpu_is_ready, wl_fsr3_gpu_dispatch);

macro_rules! fsr4_exports {
    ($ty:ty, $create:ident, $destroy:ident, $reset:ident, $events:ident, $ready:ident, $npu_ready:ident, $npu_state:ident, $why:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $create(d: *const Dispatch, dir: *const c_char, _power: *const c_char) -> *mut Fsr4Box<$ty> { fsr4_create(d, dir) }
        #[no_mangle]
        pub unsafe extern "C" fn $destroy(g: *mut Fsr4Box<$ty>) { if !g.is_null() { drop(Box::from_raw(g)) } }
        #[no_mangle]
        pub unsafe extern "C" fn $reset(g: *mut Fsr4Box<$ty>) { if let Some(Ok(g)) = g.as_mut() { g.0.reset() } }
        #[no_mangle]
        pub unsafe extern "C" fn $events(_: *mut Fsr4Box<$ty>) {}
        #[no_mangle]
        pub unsafe extern "C" fn $ready(g: *const Fsr4Box<$ty>) -> i32 { i32::from(matches!(g.as_ref(), Some(Ok(_)))) }
        #[no_mangle]
        pub unsafe extern "C" fn $npu_ready(_: *const Fsr4Box<$ty>) -> i32 { 0 }
        #[no_mangle]
        pub unsafe extern "C" fn $npu_state(_: *const Fsr4Box<$ty>) -> *const c_char { c"standby".as_ptr() }
        #[no_mangle]
        pub unsafe extern "C" fn $why(g: *const Fsr4Box<$ty>) -> *const c_char { c_name(match g.as_ref() { Some(Err(e)) => e, _ => "ok" }) }
    };
}

type Fsr4Box<N> = Result<(Fsr4<N>, vk::Device), Reason>;

unsafe fn fsr4_create<N: Network>(d: *const Dispatch, dir: *const c_char) -> *mut Fsr4Box<N> {
    let dir = Path::new(CStr::from_ptr(dir).to_str().unwrap());
    Box::into_raw(Box::new(Fsr4::new(&gpu(&*d), dir).map(|f| (f, (*d).device))))
}

#[allow(clippy::too_many_arguments)]
unsafe fn fsr4_dispatch<N: Network>(
    g: *mut Fsr4Box<N>, cb: vk::CommandBuffer, frame: *const Frame, color: Picture, depth: Picture, motion: Picture, exposure: Picture,
    output: Picture, usage: vk::ImageUsageFlags, out_w: u32, out_h: u32, out: (*mut i32, *mut u32, *mut u32, *mut u64, *mut *const c_char),
) -> i32 {
    let done = match g.as_mut() {
        Some(Ok((g, _))) => {
            let frame = &*frame;
            let none = Picture { image: vk::Image::null(), format: vk::Format::UNDEFINED };
            g.upscale(cb, &Job { frame, color, color_w: 0, color_h: 0, depth, motion, reactive: none, exposure, output, output_writable: usage.contains(vk::ImageUsageFlags::STORAGE), out_w, out_h, sharpness: 0.0 })
        }
        Some(Err(e)) => Err(e.clone()),
        None => Err("missing".into()),
    };
    *out.0 = 0;
    *out.2 = 0;
    finish(done, out.1, out.3, out.4)
}

fsr4_exports!(Lite, wl_fsr412_lite_create, wl_fsr412_lite_destroy, wl_fsr412_lite_reset, wl_fsr412_lite_release_sync_events, wl_fsr412_lite_is_gpu_ready, wl_fsr412_lite_is_npu_ready, wl_fsr412_lite_npu_state, wl_fsr412_lite_fail_reason);
fsr4_exports!(Full, wl_fsr411_full_gpu_create, wl_fsr411_full_gpu_destroy, wl_fsr411_full_gpu_reset, wl_fsr411_full_gpu_release_sync_events, wl_fsr411_full_gpu_is_ready, wl_fsr411_full_gpu_is_npu_ready, wl_fsr411_full_gpu_npu_state, wl_fsr411_full_gpu_fail_reason);

macro_rules! fsr4_dispatch {
    ($name:ident, $ty:ty $(, $unused:ident)*) => {
        #[no_mangle]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "C" fn $name(
            g: *mut Fsr4Box<$ty>, cb: vk::CommandBuffer, frame: *const Frame,
            color: vk::Image, color_format: vk::Format, $($unused: u32,)* depth: vk::Image, depth_format: vk::Format,
            motion: vk::Image, motion_format: vk::Format, exposure: vk::Image, exposure_format: vk::Format,
            output: vk::Image, output_format: vk::Format, usage: vk::ImageUsageFlags, out_w: u32, out_h: u32, _npu: i32, _sync: i32, _sharpness: f32,
            out_npu: *mut i32, out_us: *mut u32, out_htp: *mut u32, out_frames: *mut u64, out_reason: *mut *const c_char,
        ) -> i32 {
            let p = |image, format| Picture { image, format };
            fsr4_dispatch(g, cb, frame, p(color, color_format), p(depth, depth_format), p(motion, motion_format), p(exposure, exposure_format), p(output, output_format), usage, out_w, out_h, (out_npu, out_us, out_htp, out_frames, out_reason))
        }
    };
}

fsr4_dispatch!(wl_fsr412_lite_dispatch, Lite, _cw, _ch);
fsr4_dispatch!(wl_fsr411_full_gpu_dispatch, Full);
