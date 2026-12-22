//! Turns on what FSR 4 needs when a game creates its Vulkan device, on top of what the game asks
//! for itself.

use crate::gpu::Has;
use ash::vk::{self, StructureType as S};
use std::ffi::{c_char, c_void, CStr};
use std::mem::offset_of;

type Next = *mut vk::BaseOutStructure<'static>;

/// Every struct a feature can be switched on in: the ones for a whole Vulkan version, and the ones
/// of the extensions it used to be in.
#[repr(C)]
#[derive(Default)]
struct Own {
    address: vk::PhysicalDeviceBufferDeviceAddressFeatures<'static>,
    small: vk::PhysicalDeviceShaderFloat16Int8Features<'static>,
    arrays: vk::PhysicalDeviceDescriptorIndexingFeatures<'static>,
    dot: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    quads: vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static>,
    mutable: vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'static>,
}

/// One feature: where it is in a Vulkan version's struct, and where in its extension's.
struct Feature {
    whole: Option<(S, usize)>,
    own: (S, usize),
}

macro_rules! feature {
    ($whole:ident::$a:ident, $own:ident::$b:ident) => {
        Feature { whole: Some((<vk::$whole as vk::TaggedStructure>::STRUCTURE_TYPE, offset_of!(vk::$whole, $a))), own: (<vk::$own as vk::TaggedStructure>::STRUCTURE_TYPE, offset_of!(vk::$own, $b)) }
    };
    ($own:ident::$b:ident) => {
        Feature { whole: None, own: (<vk::$own as vk::TaggedStructure>::STRUCTURE_TYPE, offset_of!(vk::$own, $b)) }
    };
}

const F16: Feature = feature!(PhysicalDeviceVulkan12Features::shader_float16, PhysicalDeviceShaderFloat16Int8Features::shader_float16);
const I8: Feature = feature!(PhysicalDeviceVulkan12Features::shader_int8, PhysicalDeviceShaderFloat16Int8Features::shader_int8);
const ADDRESS: Feature = feature!(PhysicalDeviceVulkan12Features::buffer_device_address, PhysicalDeviceBufferDeviceAddressFeatures::buffer_device_address);
const ARRAYS: Feature = feature!(PhysicalDeviceVulkan12Features::runtime_descriptor_array, PhysicalDeviceDescriptorIndexingFeatures::runtime_descriptor_array);
const PARTLY: Feature = feature!(PhysicalDeviceVulkan12Features::descriptor_binding_partially_bound, PhysicalDeviceDescriptorIndexingFeatures::descriptor_binding_partially_bound);
const DOT: Feature = feature!(PhysicalDeviceVulkan13Features::shader_integer_dot_product, PhysicalDeviceShaderIntegerDotProductFeatures::shader_integer_dot_product);
const QUADS: Feature = feature!(PhysicalDeviceComputeShaderDerivativesFeaturesNV::compute_derivative_group_linear);
const MUTABLE: Feature = feature!(PhysicalDeviceMutableDescriptorTypeFeaturesEXT::mutable_descriptor_type);

/// Features from Vulkan 1.0, which all shaders here want.
const FIRST: [usize; 5] = [
    offset_of!(vk::PhysicalDeviceFeatures, shader_image_gather_extended),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_extended_formats),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_read_without_format),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_write_without_format),
    offset_of!(vk::PhysicalDeviceFeatures, shader_int16),
];

const QUADS_KHR: &CStr = c"VK_KHR_compute_shader_derivatives";
const QUADS_NV: &CStr = c"VK_NV_compute_shader_derivatives";
const MUTABLE_EXT: &CStr = c"VK_EXT_mutable_descriptor_type";
/// For memory shared with the NPU, which only one of the upscalers wants.
const DMA_BUF: [&CStr; 2] = [c"VK_KHR_external_memory_fd", c"VK_EXT_external_memory_dma_buf"];
/// Part of Vulkan by now, but a game that asks for an older version still has to name them.
const OLDER: [&CStr; 4] = [c"VK_KHR_shader_float16_int8", c"VK_KHR_buffer_device_address", c"VK_KHR_shader_integer_dot_product", c"VK_EXT_descriptor_indexing"];

unsafe fn find(mut chain: Next, kind: S) -> Option<*mut u8> {
    while let Some(s) = chain.as_ref() {
        if s.s_type == kind {
            return Some(chain.cast());
        }
        chain = s.p_next;
    }
    None
}

unsafe fn flag(at: *mut u8, offset: usize) -> *mut vk::Bool32 { at.add(offset).cast() }

/// What the driver can do.
pub struct Support {
    first: vk::PhysicalDeviceFeatures,
    has: Has,
    /// The extensions to turn on.
    names: Vec<&'static CStr>,
}

impl Support {
    pub fn ask(instance: &ash::Instance, physical: vk::PhysicalDevice, extensions: &[vk::ExtensionProperties]) -> Self {
        let offered = |name: &CStr| extensions.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
        let quads_name = if offered(QUADS_KHR) { QUADS_KHR } else { QUADS_NV };
        let (can_quads, can_mutable) = (offered(quads_name), offered(MUTABLE_EXT));
        let mut own = Own::default();
        let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut own.address).push_next(&mut own.small).push_next(&mut own.arrays).push_next(&mut own.dot);
        if can_quads {
            query = query.push_next(&mut own.quads);
        }
        if can_mutable {
            query = query.push_next(&mut own.mutable);
        }
        unsafe { instance.get_physical_device_features2(physical, &mut query) }
        let first = query.features;
        let yes = |b: vk::Bool32| b != 0;
        let arrays = yes(own.arrays.runtime_descriptor_array) && yes(own.arrays.descriptor_binding_partially_bound);
        let has = Has {
            f16: yes(own.small.shader_float16),
            dot: yes(own.dot.shader_integer_dot_product),
            quads: yes(own.quads.compute_derivative_group_linear),
            i8: yes(own.small.shader_int8),
            mutable: yes(own.mutable.mutable_descriptor_type) && arrays,
            address: yes(own.address.buffer_device_address),
            dma_buf: DMA_BUF.into_iter().all(offered),
        };
        let mut names: Vec<_> = OLDER.into_iter().filter(|n| offered(n)).collect();
        names.extend(has.quads.then_some(quads_name));
        names.extend(has.mutable.then_some(MUTABLE_EXT));
        names.extend(DMA_BUF.into_iter().filter(|_| has.dma_buf));
        Self { first, has, names }
    }

    /// Creates the device with everything the driver can do of what's needed. The game's own
    /// structs are changed for as long as that takes, and put back after.
    pub unsafe fn create(&self, info: &vk::DeviceCreateInfo, names: &[*const c_char], create: impl FnOnce(&vk::DeviceCreateInfo) -> vk::Result) -> (vk::Result, Has) {
        let has = self.has;
        let mut own = Own::default();
        let mut wanted: Vec<&Feature> = Vec::new();
        let mut names = names.to_vec();
        let mut need = |yes: bool, feature: &'static Feature| if yes { wanted.push(feature) };
        need(has.f16, &F16);
        need(has.i8, &I8);
        need(has.address, &ADDRESS);
        need(has.dot, &DOT);
        need(has.quads, &QUADS);
        need(has.mutable, &MUTABLE);
        need(has.mutable, &ARRAYS);
        need(has.mutable, &PARTLY);
        for name in &self.names {
            if !names.iter().any(|n| CStr::from_ptr(*n) == *name) {
                names.push(name.as_ptr());
            }
        }

        // Structs of our own go in front, for what the game has no struct for yet.
        let mut chain = info.p_next as Next;
        let mut undo: Vec<(*mut vk::Bool32, vk::Bool32)> = Vec::new();
        let mine: [Next; 6] = [
            std::ptr::from_mut(&mut own.address).cast(),
            std::ptr::from_mut(&mut own.small).cast(),
            std::ptr::from_mut(&mut own.arrays).cast(),
            std::ptr::from_mut(&mut own.dot).cast(),
            std::ptr::from_mut(&mut own.quads).cast(),
            std::ptr::from_mut(&mut own.mutable).cast(),
        ];
        let place = |chain: Next, f: &Feature| f.whole.and_then(|(kind, at)| Some((find(chain, kind)?, at))).or_else(|| Some((find(chain, f.own.0)?, f.own.1)));
        for f in &wanted {
            if place(chain, f).is_none() {
                if let Some(s) = mine.iter().find(|s| (***s).s_type == f.own.0) {
                    (**s).p_next = chain;
                    chain = *s;
                }
            }
            if let Some((at, offset)) = place(chain, f) {
                let flag = flag(at, offset);
                undo.push((flag, *flag));
                *flag = vk::TRUE;
            }
        }

        // The first version's features are in a struct on the chain or pointed at directly.
        let mut first = info.p_enabled_features.as_ref().copied().unwrap_or_default();
        let mut with = *info;
        let at = match find(chain, S::PHYSICAL_DEVICE_FEATURES_2) {
            Some(at) => at.add(offset_of!(vk::PhysicalDeviceFeatures2, features)),
            None => {
                with.p_enabled_features = &first;
                std::ptr::from_mut(&mut first).cast()
            }
        };
        for offset in FIRST {
            if *flag(std::ptr::from_ref(&self.first).cast_mut().cast(), offset) != 0 {
                let flag = flag(at, offset);
                undo.push((flag, *flag));
                *flag = vk::TRUE;
            }
        }
        with.p_next = chain as *const c_void;
        with.enabled_extension_count = names.len() as u32;
        with.pp_enabled_extension_names = names.as_ptr();
        let result = create(&with);
        for (flag, before) in undo.into_iter().rev() {
            *flag = before;
        }
        (result, has)
    }
}
