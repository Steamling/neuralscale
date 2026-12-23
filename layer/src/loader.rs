//! The part of the Vulkan loader's interface for layers that isn't in Vulkan itself. The loader
//! calls the first layer, each layer calls the next, and the last one is the driver.

use ash::vk;
use std::ffi::{c_void, CStr};

#[repr(C)]
pub struct Negotiate {
    kind: i32,
    next: *mut c_void,
    version: u32,
    instance_proc: Option<vk::PFN_vkGetInstanceProcAddr>,
    device_proc: Option<vk::PFN_vkGetDeviceProcAddr>,
    physical_device_proc: Option<vk::PFN_vkGetInstanceProcAddr>,
}

impl Negotiate {
    pub fn answer(&mut self, instance_proc: vk::PFN_vkGetInstanceProcAddr, device_proc: vk::PFN_vkGetDeviceProcAddr) {
        self.version = self.version.min(2);
        self.instance_proc = Some(instance_proc);
        self.device_proc = Some(device_proc);
        self.physical_device_proc = None;
    }
}

#[repr(C)]
struct Link {
    next: *mut Link,
    instance_proc: vk::PFN_vkGetInstanceProcAddr,
    /// For a device, its vkGetDeviceProcAddr.
    second: *const c_void,
}

/// The struct the loader adds to a VkInstanceCreateInfo or VkDeviceCreateInfo.
#[repr(C)]
struct Chain {
    kind: vk::StructureType,
    next: *mut Chain,
    function: i32,
    link: *mut Link,
}

/// Where the layer after us starts on the chain. Each one takes its own link off as it's called, so
/// calling them a second time takes putting it back.
pub struct Rest {
    chain: *mut Chain,
    link: *mut Link,
}

impl Rest {
    /// # Safety
    /// Only while the struct the chain is on is still there.
    pub unsafe fn rewind(&self) { (*self.chain).link = self.link }
}

/// Takes our link off the chain, so the next layer finds its own.
unsafe fn take_link(mut at: *mut Chain, kind: vk::StructureType) -> Option<(&'static Link, Rest)> {
    const LINK: i32 = 0;
    while let Some(c) = at.as_mut() {
        if c.kind == kind && c.function == LINK {
            let link = c.link.as_ref()?;
            c.link = link.next;
            return Some((link, Rest { chain: c, link: link.next }));
        }
        at = c.next;
    }
    None
}

/// How to reach the next layer.
pub unsafe fn for_instance(info: &vk::InstanceCreateInfo) -> Option<vk::PFN_vkGetInstanceProcAddr> {
    take_link(info.p_next as *mut Chain, vk::StructureType::LOADER_INSTANCE_CREATE_INFO).map(|(l, _)| l.instance_proc)
}

pub unsafe fn for_device(info: &vk::DeviceCreateInfo) -> Option<(vk::PFN_vkGetInstanceProcAddr, vk::PFN_vkGetDeviceProcAddr, Rest)> {
    let (link, rest) = take_link(info.p_next as *mut Chain, vk::StructureType::LOADER_DEVICE_CREATE_INFO)?;
    Some((link.instance_proc, std::mem::transmute::<*const c_void, Option<vk::PFN_vkGetDeviceProcAddr>>(link.second)?, rest))
}

/// Which instance or device something belongs to. An instance and its physical devices start with
/// the same pointer, and so do a device, its queues and its command buffers.
pub unsafe fn owner<T: vk::Handle>(object: T) -> usize { *(object.as_raw() as *const usize) }

/// Looks a function up, also under the name it had while it was still an extension.
pub fn find(name: &CStr, get: impl Fn(&CStr) -> vk::PFN_vkVoidFunction) -> vk::PFN_vkVoidFunction {
    get(name).or_else(|| {
        let khr = [name.to_bytes(), b"KHR\0"].concat();
        get(CStr::from_bytes_with_nul(&khr).ok()?)
    })
}
