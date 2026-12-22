//! Tells the game its graphics card is an RTX card. Games only offer DLSS on one, and DLSS is what
//! they hand their frames over with. Nothing here makes a game run NVIDIA's code: the few NVIDIA
//! functions it may call do nothing.

use crate::settings::var;
use ash::vk::{self, StructureType as S};
use std::ffi::{c_char, c_void, CStr};

const NVIDIA: u32 = 0x10de;
const RTX_2060: u32 = 0x1f08;
/// 570.00, the way NVIDIA packs it.
const DRIVER_VERSION: u32 = 570 << 22;

fn copy<const N: usize>(to: &mut [c_char; N], text: &CStr) {
    to.fill(0);
    for (to, from) in to.iter_mut().zip(text.to_bytes().iter().take(N - 1)) {
        *to = *from as c_char;
    }
}

pub fn properties(p: &mut vk::PhysicalDeviceProperties) {
    p.vendor_id = NVIDIA;
    p.device_id = RTX_2060;
    p.driver_version = DRIVER_VERSION;
    p.device_type = vk::PhysicalDeviceType::DISCRETE_GPU;
    copy(&mut p.device_name, c"NVIDIA GeForce RTX 2060");
}

pub unsafe fn properties2(p: &mut vk::PhysicalDeviceProperties2) {
    properties(&mut p.properties);
    let mut next = p.p_next.cast::<vk::BaseOutStructure>();
    while let Some(s) = next.as_mut() {
        let id = vk::DriverId::NVIDIA_PROPRIETARY;
        let (name, info) = (c"NVIDIA", c"570.00");
        if s.s_type == S::PHYSICAL_DEVICE_DRIVER_PROPERTIES {
            let d = &mut *next.cast::<vk::PhysicalDeviceDriverProperties>();
            d.driver_id = id;
            copy(&mut d.driver_name, name);
            copy(&mut d.driver_info, info);
        } else if s.s_type == S::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES {
            let d = &mut *next.cast::<vk::PhysicalDeviceVulkan12Properties>();
            d.driver_id = id;
            copy(&mut d.driver_name, name);
            copy(&mut d.driver_info, info);
        }
        next = s.p_next;
    }
}

/// How much memory the user wants the game to think the card has.
fn memory_wanted() -> Option<u64> { var("VRAM_MB")?.trim().parse::<u64>().ok().filter(|mb| (512..=65536).contains(mb)).map(|mb| mb << 20) }

pub fn memory(p: &mut vk::PhysicalDeviceMemoryProperties, mut budget: Option<&mut vk::PhysicalDeviceMemoryBudgetPropertiesEXT>) {
    let Some(wanted) = memory_wanted() else { return };
    for (i, heap) in p.memory_heaps.iter_mut().enumerate().take(p.memory_heap_count as usize) {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            heap.size = wanted;
            if let Some(b) = &mut budget {
                b.heap_budget[i] = wanted;
                if b.heap_usage[i] > wanted {
                    b.heap_usage[i] = wanted / 2;
                }
            }
        }
    }
}

pub unsafe fn memory2(p: &mut vk::PhysicalDeviceMemoryProperties2) {
    let mut next = p.p_next.cast::<vk::BaseOutStructure>();
    let mut budget = None;
    while let Some(s) = next.as_ref() {
        if s.s_type == S::PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT {
            budget = next.cast::<vk::PhysicalDeviceMemoryBudgetPropertiesEXT>().as_mut();
        }
        next = s.p_next;
    }
    memory(&mut p.memory_properties, budget);
}

/// Extensions DLSS looks for. The driver doesn't have them, so they never reach it.
pub const EXTENSIONS: [&CStr; 2] = [c"VK_NVX_binary_import", c"VK_NVX_image_view_handle"];

// What those extensions' functions do here: nothing, successfully.
unsafe extern "system" fn create(_: vk::Device, _: *const c_void, _: *const c_void, made: *mut u64) -> vk::Result {
    if let Some(m) = made.as_mut() {
        *m = 1;
    }
    vk::Result::SUCCESS
}
unsafe extern "system" fn destroy(_: vk::Device, _: u64, _: *const c_void) {}
unsafe extern "system" fn launch(_: vk::CommandBuffer, _: *const c_void) {}
unsafe extern "system" fn handle(_: vk::Device, _: *const c_void) -> u32 { 1 }
unsafe extern "system" fn address(_: vk::Device, _: vk::ImageView, _: *mut c_void) -> vk::Result { vk::Result::SUCCESS }

pub fn function(name: &CStr) -> vk::PFN_vkVoidFunction {
    let f = match name.to_bytes() {
        b"vkCreateCuModuleNVX" | b"vkCreateCuFunctionNVX" => create as *const c_void,
        b"vkDestroyCuModuleNVX" | b"vkDestroyCuFunctionNVX" => destroy as *const c_void,
        b"vkCmdCuLaunchKernelNVX" => launch as *const c_void,
        b"vkGetImageViewHandleNVX" => handle as *const c_void,
        b"vkGetImageViewAddressNVX" => address as *const c_void,
        _ => return None,
    };
    unsafe { std::mem::transmute::<*const c_void, vk::PFN_vkVoidFunction>(f) }
}
