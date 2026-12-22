//! What DXVK and vkd3d-proton offer to programs that want to reach the Vulkan underneath their
//! Direct3D: a COM interface each, declared here as far as it's needed.

use ash::vk::{self, Handle};
use std::ffi::c_void;

type Result = i32;
const OK: Result = 0;

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

/// Declares a COM interface: its ID, and its functions in the order of its table.
macro_rules! interface {
    ($(#[$doc:meta])* $name:ident, $table:ident, $id:expr, { $($f:ident($($arg:ty),*) $(-> $ret:ty)?;)* }) => {
        #[repr(C)]
        struct $table {
            query: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> Result,
            retain: unsafe extern "system" fn(*mut c_void) -> u32,
            release: unsafe extern "system" fn(*mut c_void) -> u32,
            $($f: unsafe extern "system" fn(*mut c_void $(, $arg)*) $(-> $ret)?,)*
        }

        $(#[$doc])*
        pub struct $name(*mut c_void);

        // These interfaces may be used from any thread.
        unsafe impl Send for $name {}

        impl $name {
            /// Asks a Direct3D object for the interface.
            pub unsafe fn of(object: *mut c_void) -> Option<Self> {
                let mut out = std::ptr::null_mut();
                // every COM object starts with a pointer to its table, whose first function is this
                let table = *(object as *const *const $table).as_ref()?;
                (((*table).query)(object, &$id, &mut out) == OK && !out.is_null()).then_some(Self(out))
            }

            fn table(&self) -> &$table { unsafe { &**(self.0 as *const *const $table) } }
        }

        impl Drop for $name {
            fn drop(&mut self) { unsafe { (self.table().release)(self.0); } }
        }
    };
}

interface! {
    /// vkd3d-proton's, for Direct3D 12.
    Dx12, Dx12Table, Guid(0x902d8115, 0x59eb, 0x4406, [0x95, 0x18, 0xfe, 0x00, 0xf9, 0x91, 0xee, 0x65]), {
        adapter(*const Guid, *mut *mut c_void) -> Result;
        instance_extensions(*mut u32, *mut *const u8) -> Result;
        device_extensions(*mut u32, *mut *const u8) -> Result;
        features(*mut *const c_void) -> Result;
        handles(*mut vk::Instance, *mut vk::PhysicalDevice, *mut vk::Device) -> Result;
        queue_info(*mut c_void, *mut vk::Queue, *mut u32) -> Result;
        layout(*mut c_void, u32, *mut vk::ImageLayout);
        resource_info(*mut c_void, *mut u64, *mut u64) -> Result;
        lock_queue(*mut c_void) -> Result;
        unlock_queue(*mut c_void) -> Result;
        resource_info1(*mut c_void, *mut u64, *mut u64, *mut vk::Format) -> Result;
        create_queue(*const c_void, u32, *mut *mut c_void) -> Result;
        create_allocator(u32, u32, *mut *mut c_void) -> Result;
        begin(*mut c_void, *mut vk::CommandBuffer) -> Result;
        end(*mut c_void) -> Result;
    }
}

/// The Vulkan objects behind a Direct3D device.
#[derive(Clone, Copy)]
pub struct Handles {
    pub instance: vk::Instance,
    pub physical: vk::PhysicalDevice,
    pub device: vk::Device,
}

impl Handles {
    const NONE: Self = Self { instance: vk::Instance::null(), physical: vk::PhysicalDevice::null(), device: vk::Device::null() };
    fn some(self) -> Option<Self> { (self.device != vk::Device::null()).then_some(self) }
}

impl Dx12 {
    pub fn vulkan(&self) -> Option<Handles> {
        let mut h = Handles::NONE;
        let result = unsafe { (self.table().handles)(self.0, &mut h.instance, &mut h.physical, &mut h.device) };
        h.some().filter(|_| result == OK)
    }

    /// The Vulkan image behind a texture, and its format.
    pub fn image(&self, texture: *mut c_void) -> Option<(vk::Image, vk::Format)> {
        let (mut image, mut offset, mut format) = (0, 0, vk::Format::UNDEFINED);
        let ok = !texture.is_null() && unsafe { (self.table().resource_info1)(self.0, texture, &mut image, &mut offset, &mut format) } == OK;
        (ok && image != 0).then_some((vk::Image::from_raw(image), format))
    }

    /// The layout a texture has in a Direct3D state.
    pub fn layout(&self, texture: *mut c_void, state: u32) -> Option<vk::ImageLayout> {
        let mut layout = vk::ImageLayout::UNDEFINED;
        unsafe { (self.table().layout)(self.0, texture, state, &mut layout) }
        (layout != vk::ImageLayout::UNDEFINED).then_some(layout)
    }

    /// Lets `record` add Vulkan commands to a Direct3D command list.
    pub fn record(&self, list: *mut c_void, record: impl FnOnce(vk::CommandBuffer) -> bool) -> bool {
        let mut commands = vk::CommandBuffer::null();
        unsafe {
            if (self.table().begin)(self.0, list, &mut commands) != OK || commands == vk::CommandBuffer::null() {
                return false;
            }
            let done = record(commands);
            (self.table().end)(self.0, list);
            done
        }
    }
}

interface! {
    /// DXVK's, for a Direct3D 11 device.
    Dx11, Dx11Table, Guid(0xe2ef5fa5, 0xdc21, 0x4af7, [0x90, 0xc4, 0xf6, 0x7e, 0xf6, 0xa0, 0x93, 0x23]), {
        handles(*mut vk::Instance, *mut vk::PhysicalDevice, *mut vk::Device);
        queue(*mut vk::Queue, *mut u32, *mut u32);
        transition(*mut c_void, *const c_void, u32, u32);
        flush();
        lock_queue();
        unlock_queue();
    }
}

impl Dx11 {
    pub fn vulkan(&self) -> Option<Handles> {
        let mut h = Handles::NONE;
        unsafe { (self.table().handles)(self.0, &mut h.instance, &mut h.physical, &mut h.device) };
        h.some()
    }

    /// The queue DXVK draws on, and its family.
    pub fn queue(&self) -> Option<(vk::Queue, u32)> {
        let (mut queue, mut index, mut family) = (vk::Queue::null(), 0, 0);
        unsafe { (self.table().queue)(self.0, &mut queue, &mut index, &mut family) };
        (queue != vk::Queue::null()).then_some((queue, family))
    }

    /// Sends off everything the game has drawn so far, then lets `submit` use the queue.
    pub fn after_drawing<T>(&self, submit: impl FnOnce() -> T) -> T {
        unsafe {
            (self.table().flush)(self.0);
            (self.table().lock_queue)(self.0);
            let done = submit();
            (self.table().unlock_queue)(self.0);
            done
        }
    }
}

interface! {
    /// DXVK's, for a Direct3D 11 texture.
    Dx11Texture, Dx11TextureTable, Guid(0x5546cf8c, 0x77e7, 0x4341, [0xb0, 0x5d, 0x8d, 0x4d, 0x50, 0x00, 0xe7, 0x7d]), {
        device(*mut *mut c_void) -> Result;
        image_info(*mut u64, *mut vk::ImageLayout, *mut vk::ImageCreateInfo) -> Result;
    }
}

impl Dx11Texture {
    pub fn image(&self) -> Option<(vk::Image, vk::ImageLayout, vk::ImageCreateInfo<'_>)> {
        let (mut image, mut layout) = (0, vk::ImageLayout::UNDEFINED);
        // DXVK only fills this in if its type is set
        let mut info = vk::ImageCreateInfo::default();
        let ok = unsafe { (self.table().image_info)(self.0, &mut image, &mut layout, &mut info) } == OK;
        (ok && image != 0).then_some((vk::Image::from_raw(image), layout, info))
    }
}
