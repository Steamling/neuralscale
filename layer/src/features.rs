//! Turns on what the upscalers need when a game creates its Vulkan device, on top of what the game asks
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
    small: vk::PhysicalDeviceShaderFloat16Int8Features<'static>,
    dot: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>,
    quads: vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV<'static>,
    draw: vk::PhysicalDeviceDynamicRenderingFeatures<'static>,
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
const DOT: Feature = feature!(PhysicalDeviceVulkan13Features::shader_integer_dot_product, PhysicalDeviceShaderIntegerDotProductFeatures::shader_integer_dot_product);
const QUADS: Feature = feature!(PhysicalDeviceComputeShaderDerivativesFeaturesNV::compute_derivative_group_linear);

const DRAW: Feature = feature!(PhysicalDeviceVulkan13Features::dynamic_rendering, PhysicalDeviceDynamicRenderingFeatures::dynamic_rendering);

/// Features from Vulkan 1.0 that one shader or another here wants.
const FIRST: [usize; 3] = [
    offset_of!(vk::PhysicalDeviceFeatures, shader_image_gather_extended),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_extended_formats),
    offset_of!(vk::PhysicalDeviceFeatures, shader_storage_image_write_without_format),
];

const QUADS_KHR: &CStr = c"VK_KHR_compute_shader_derivatives";
const QUADS_NV: &CStr = c"VK_NV_compute_shader_derivatives";
/// For memory shared with the NPU, which only one of the upscalers wants.
const DMA_BUF: [&CStr; 2] = [c"VK_KHR_external_memory_fd", c"VK_EXT_external_memory_dma_buf"];
/// Part of Vulkan by now, but a game that asks for an older version still has to name them.
const OLDER: [&CStr; 3] = [c"VK_KHR_shader_float16_int8", c"VK_KHR_shader_integer_dot_product", c"VK_KHR_dynamic_rendering"];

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
        let mut own = Own::default();
        let mut query = vk::PhysicalDeviceFeatures2::default().push_next(&mut own.small).push_next(&mut own.dot).push_next(&mut own.draw);
        if offered(quads_name) {
            query = query.push_next(&mut own.quads);
        }
        unsafe { instance.get_physical_device_features2(physical, &mut query) }
        let first = query.features;
        let yes = |b: vk::Bool32| b != 0;
        let has = Has {
            f16: yes(own.small.shader_float16),
            dot: yes(own.dot.shader_integer_dot_product),
            quads: yes(own.quads.compute_derivative_group_linear),
            draw: yes(own.draw.dynamic_rendering),
            dma_buf: DMA_BUF.into_iter().all(offered),
        };
        let mut names: Vec<_> = OLDER.into_iter().filter(|n| offered(n)).collect();
        names.extend(has.quads.then_some(quads_name));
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
        need(has.dot, &DOT);
        need(has.quads, &QUADS);
        need(has.draw, &DRAW);
        for name in &self.names {
            if !names.iter().any(|n| CStr::from_ptr(*n) == *name) {
                names.push(name.as_ptr());
            }
        }

        // Structs of our own go in front, for what the game has no struct for yet.
        let mut chain = info.p_next as Next;
        let mut undo: Vec<(*mut vk::Bool32, vk::Bool32)> = Vec::new();
        let mine: [Next; 4] = [
            std::ptr::from_mut(&mut own.small).cast(),
            std::ptr::from_mut(&mut own.dot).cast(),
            std::ptr::from_mut(&mut own.quads).cast(),
            std::ptr::from_mut(&mut own.draw).cast(),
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
