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

/// Who made the Vulkan instance: a game, or the library that runs a DirectX game on Vulkan.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Caller {
    Game,
    /// Direct3D 8 to 11, and the list of graphics cards every DirectX game sees.
    Dxvk,
    /// Direct3D 12.
    Vkd3d,
}

impl Caller {
    pub unsafe fn of(info: &vk::InstanceCreateInfo) -> Caller {
        let engine = info.p_application_info.as_ref().map(|a| a.p_engine_name).filter(|n| !n.is_null());
        match engine.map(|n| CStr::from_ptr(n).to_bytes()) {
            Some(b"DXVK") => Caller::Dxvk,
            Some(b"vkd3d") => Caller::Vkd3d,
            _ => Caller::Game,
        }
    }
}

/// DXVK and vkd3d draw differently on a graphics card that works in tiles, as the Adreno does, and
/// go by the driver to know. So they hear the truth about it, and only the game is told a story:
/// the card's name comes to it through DXVK, and the driver's through DXVK-NVAPI. That one asks
/// with DXVK's instance, but for the driver alone, where the other two ask for all of Vulkan 1.2.
pub unsafe fn properties2(p: &mut vk::PhysicalDeviceProperties2, caller: Caller) {
    let find = |kind: S| {
        let mut next = p.p_next.cast::<vk::BaseOutStructure>();
        while !next.is_null() && (*next).s_type != kind {
            next = (*next).p_next;
        }
        next
    };
    let vulkan12 = find(S::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES).cast::<vk::PhysicalDeviceVulkan12Properties>();
    let driver = find(S::PHYSICAL_DEVICE_DRIVER_PROPERTIES).cast::<vk::PhysicalDeviceDriverProperties>();
    let (name, info) = (c"NVIDIA", c"570.00");
    match vulkan12.as_mut() {
        Some(_) if caller == Caller::Vkd3d => return,
        Some(_) if caller == Caller::Dxvk => {
            let real = p.properties.driver_version;
            properties(&mut p.properties);
            p.properties.driver_version = real;
            return;
        }
        Some(d) => {
            d.driver_id = vk::DriverId::NVIDIA_PROPRIETARY;
            copy(&mut d.driver_name, name);
            copy(&mut d.driver_info, info);
        }
        None => {}
    }
    if let Some(d) = driver.as_mut() {
        d.driver_id = vk::DriverId::NVIDIA_PROPRIETARY;
        copy(&mut d.driver_name, name);
        copy(&mut d.driver_info, info);
    }
    properties(&mut p.properties);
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

#[cfg(test)]
mod tests {
    use super::*;

    const TURNIP: vk::DriverId = vk::DriverId::MESA_TURNIP;

    /// What a caller is told: vendor, driver version, and the driver by both ways to ask for it.
    fn told(caller: Caller, vulkan12: bool, driver: bool) -> (u32, u32, i32, i32) {
        let mut v = vk::PhysicalDeviceVulkan12Properties { driver_id: TURNIP, ..Default::default() };
        let mut d = vk::PhysicalDeviceDriverProperties { driver_id: TURNIP, ..Default::default() };
        let mut other = vk::PhysicalDeviceIDProperties::default();
        let mut p = vk::PhysicalDeviceProperties2::default();
        (p.properties.vendor_id, p.properties.driver_version) = (0x5143, 26);
        p.p_next = (&raw mut other).cast();
        if vulkan12 {
            v.p_next = p.p_next;
            p.p_next = (&raw mut v).cast();
        }
        if driver {
            d.p_next = p.p_next;
            p.p_next = (&raw mut d).cast();
        }
        unsafe { properties2(&mut p, caller) };
        (p.properties.vendor_id, p.properties.driver_version, v.driver_id.as_raw(), d.driver_id.as_raw())
    }

    #[test]
    fn only_the_game_is_told_a_story() {
        let (nvidia, turnip) = (vk::DriverId::NVIDIA_PROPRIETARY.as_raw(), TURNIP.as_raw());
        assert_eq!(told(Caller::Game, true, false), (NVIDIA, DRIVER_VERSION, nvidia, turnip));
        assert_eq!(told(Caller::Game, false, true), (NVIDIA, DRIVER_VERSION, turnip, nvidia));
        // DXVK gives the vendor to the game, and needs the driver for itself
        assert_eq!(told(Caller::Dxvk, true, false), (NVIDIA, 26, turnip, turnip));
        // DXVK-NVAPI, with DXVK's instance
        assert_eq!(told(Caller::Dxvk, false, true), (NVIDIA, DRIVER_VERSION, turnip, nvidia));
        assert_eq!(told(Caller::Vkd3d, true, false), (0x5143, 26, turnip, turnip));
        // vkd3d looks for the card DXVK named
        assert_eq!(told(Caller::Vkd3d, false, false), (NVIDIA, DRIVER_VERSION, turnip, turnip));
    }

    #[test]
    fn callers_are_known_by_their_engine() {
        let of = |engine: Option<&CStr>| {
            let app = vk::ApplicationInfo { p_engine_name: engine.map_or(std::ptr::null(), CStr::as_ptr), ..Default::default() };
            unsafe { Caller::of(&vk::InstanceCreateInfo { p_application_info: &app, ..Default::default() }) }
        };
        assert_eq!(of(Some(c"DXVK")), Caller::Dxvk);
        assert_eq!(of(Some(c"vkd3d")), Caller::Vkd3d);
        assert_eq!(of(Some(c"idTech")), Caller::Game);
        assert_eq!(of(None), Caller::Game);
        assert_eq!(unsafe { Caller::of(&vk::InstanceCreateInfo::default()) }, Caller::Game);
    }
}
