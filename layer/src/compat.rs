//! Lets the parts still in C call the ones that are done. It goes away with the last C file.

use crate::fsr3::Fsr3;
use crate::gpu::Gpu;
use crate::inputs::{Done, Job, Picture};
use crate::proto::Frame;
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
    let timestamps = d.has[12] != 0;
    Gpu::new(ash::Device::load_with(load, d.device), memory, timestamps.then_some(d.timestamp_period))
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
            let device = *device;
            let format_of = |image| {
                let mut format = vk::Format::UNDEFINED;
                let null = std::ptr::null_mut();
                wl_fsr4_lookup_image_info(device, image, &mut format, null, null, std::ptr::null_mut());
                format
            };
            let job = Job {
                frame, color: Picture { image: color, format: color_format }, color_w, color_h,
                depth: Picture { image: depth, format: depth_format }, motion: Picture { image: motion, format: motion_format },
                output, out_w, out_h, sharpness, format_of: &format_of,
            };
            finish(g.upscale(cb, &job), out_us, out_frames, out_reason)
        }
    };
}

unsafe fn finish(done: Result<Done, &'static str>, out_us: *mut u32, out_frames: *mut u64, out_reason: *mut *const c_char) -> i32 {
    // the C side keeps the pointer, so the few reasons there are get leaked once each
    static NAMES: std::sync::Mutex<Vec<(&str, &CStr)>> = std::sync::Mutex::new(Vec::new());
    let text = match &done { Ok(d) => d.how, Err(e) => e };
    let mut names = NAMES.lock().unwrap();
    let at = names.iter().position(|(n, _)| *n == text).unwrap_or_else(|| {
        names.push((text, Box::leak(std::ffi::CString::new(text).unwrap().into_boxed_c_str())));
        names.len() - 1
    });
    if let Some(r) = out_reason.as_mut() { *r = names[at].1.as_ptr() }
    let Ok(d) = done else { return 0 };
    if let Some(u) = out_us.as_mut() { *u = d.gpu_us }
    if let Some(n) = out_frames.as_mut() { *n = d.frames }
    2
}

exports!(Sgsr2, wl_sgsr2_gpu_create, wl_sgsr2_gpu_destroy, wl_sgsr2_gpu_reset, wl_sgsr2_gpu_is_ready, wl_sgsr2_gpu_dispatch);
exports!(Fsr3, wl_fsr3_gpu_create, wl_fsr3_gpu_destroy, wl_fsr3_gpu_reset, wl_fsr3_gpu_is_ready, wl_fsr3_gpu_dispatch);
