//! NVIDIA's DLSS, as a game sees it: `nvngx.dll`, for Vulkan and Direct3D 11 and 12. NVIDIA calls
//! the whole of it NGX.
//!
//! A game asks for the capabilities, works out how big to render from the callback among them,
//! creates a feature for a certain size, and has it evaluated every frame. All of what it says
//! goes through `Params`.

mod params;

use crate::common::{self, put, quality_of, ratio, scale, State, Texture};
use crate::interop::Handles;
use crate::link::Link;
use ash::vk::{self, Handle};
use neuralscale_proto::{api, flag, quality, Frame, ImageRef};
use params::{Params, Status, FAIL, INVALID_PARAMETER, SUCCESS, UNSUPPORTED};
use std::ffi::{c_char, c_void};
use std::sync::{Mutex, MutexGuard};

/// The graphics APIs, in the order of `Ngx::links`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Api {
    Vulkan,
    Dx11,
    Dx12,
}

/// What a game creates to upscale with. It gets the address as its handle, and may read the number.
#[repr(C)]
struct Feature {
    id: u32,
    /// The size it's drawn at, and the output's.
    render: [u32; 2],
    output: [u32; 2],
    flags: u32,
    quality: Option<u32>,
    first: bool,
}

/// Everything there is. NGX has no context a game would pass along, so it's global.
struct Ngx {
    links: [Option<Link>; 3],
    /// Boxed so that they stay where they are.
    #[allow(clippy::vec_box)]
    features: Vec<Box<Feature>>,
    /// The capabilities, which every caller shares.
    capabilities: Option<Box<Params>>,
    last_id: u32,
}

static NGX: Mutex<Ngx> = Mutex::new(Ngx { links: [None, None, None], features: Vec::new(), capabilities: None, last_id: 0 });

fn ngx() -> MutexGuard<'static, Ngx> { NGX.lock().unwrap_or_else(|e| e.into_inner()) }

// ---- what there is, and how big to render

/// NVIDIA's numbers for the quality settings.
fn quality(setting: u32) -> Option<u32> {
    use neuralscale_proto::quality::*;
    [PERFORMANCE, BALANCED, QUALITY, ULTRA_PERFORMANCE, ULTRA_QUALITY, NATIVE].get(setting as usize).copied()
}

/// Roughly what DLSS takes for an output of this size.
fn memory(w: u32, h: u32) -> f64 { f64::from(w) * f64::from(h) * 31.0 }

/// The game asks what to render at for an output size and quality.
unsafe extern "system" fn optimal_settings(params: *const Params) -> Status {
    let Some(p) = params.as_ref() else { return INVALID_PARAMETER };
    let output = [p.whole("Width").unwrap_or(1920), p.whole("Height").unwrap_or(1080)];
    let ratio = ratio(p.whole("PerfQualityValue").and_then(quality).unwrap_or(quality::PERFORMANCE));
    let even = |size: f32| size as u32 & !1;
    let render = [even(output[0] as f32 / ratio).max(320), even(output[1] as f32 / ratio).max(180)];
    let half = output.map(|size| even(size as f32 * 0.5));
    // the least it can go down to while playing, for games that change it to keep up
    let least = if ratio == 1.0 || render[0] < half[0] || render[1] < half[1] { render } else { half };
    let size = render[0] as f32 / output[0].max(1) as f32;
    p.set_float("Scale", size);
    p.set_float("SuperSampling.ScaleFactor", size);
    p.set_whole("OutWidth", render[0]);
    p.set_whole("OutHeight", render[1]);
    let most: [u32; 2] = std::array::from_fn(|i| ((output[i] as f32 / common::ratio(quality::NATIVE)) as u32).max(render[i]));
    p.set_whole("DLSS.Get.Dynamic.Max.Render.Width", most[0]);
    p.set_whole("DLSS.Get.Dynamic.Max.Render.Height", most[1]);
    p.set_whole("DLSS.Get.Dynamic.Min.Render.Width", least[0]);
    p.set_whole("DLSS.Get.Dynamic.Min.Render.Height", least[1]);
    p.set_float("Sharpness", 0.0);
    p.set_double("SizeInBytes", memory(output[0], output[1]));
    p.set_whole("DLSSMode", 1);
    SUCCESS
}

unsafe extern "system" fn stats(params: *const Params) -> Status {
    let Some(p) = params.as_ref() else { return INVALID_PARAMETER };
    p.set_double("SizeInBytes", memory(p.whole("Width").unwrap_or(1920), p.whole("Height").unwrap_or(1080)));
    SUCCESS
}

/// Says that DLSS works, and that ray reconstruction and frame generation don't.
fn fill_in(p: &Params) {
    for (name, value) in [
        ("SuperSampling.Available", 1),
        ("SuperSampling.NeedsUpdatedDriver", 0),
        ("SuperSampling.MinDriverVersionMajor", 0),
        ("SuperSampling.MinDriverVersionMinor", 0),
        ("SuperSampling.FeatureInitResult", SUCCESS),
        ("SuperSampling.Allow", 1),
        ("DLSS.Available", 1),
        ("Snippet.OptIn", 1),
        ("Snippet.OptLevel", 0),
        ("Snippet.IsDevBranch", 0),
        ("FreeMemOnReleaseFeature", 0),
        ("CreationNodeMask", 1),
        ("VisibilityNodeMask", 1),
        ("DLSS.Enable.Output.Subrects", 1),
        ("RTXValue", 0),
        ("SuperSamplingDenoising.Available", 0),
        ("SuperSamplingDenoising.NeedsUpdatedDriver", 0),
        ("SuperSamplingDenoising.MinDriverVersionMajor", 0),
        ("SuperSamplingDenoising.MinDriverVersionMinor", 0),
        ("SuperSamplingDenoising.FeatureInitResult", 0),
        ("FrameGeneration.Available", 0),
        ("FrameInterpolation.Available", 0),
        ("DLSS.Hint.Render.Preset.DLAA", 0),
        ("DLSS.Hint.Render.Preset.UltraQuality", 0),
        ("DLSS.Hint.Render.Preset.Quality", 0),
        ("DLSS.Hint.Render.Preset.Balanced", 0),
        ("DLSS.Hint.Render.Preset.Performance", 0),
        ("DLSS.Hint.Render.Preset.UltraPerformance", 0),
    ] {
        p.set_whole(name, value);
    }
    for (name, value) in [("Sharpness", 0.0), ("MV.Scale.X", 1.0), ("MV.Scale.Y", 1.0), ("MV.Offset.X", 0.0), ("MV.Offset.Y", 0.0), ("DLSS.Exposure.Scale", 1.0)] {
        p.set_float(name, value);
    }
    p.set_double("SizeInBytes", memory(1920, 1080));
    for (name, f) in [("DLSSOptimalSettingsCallback", optimal_settings as *mut c_void), ("DLSSDOptimalSettingsCallback", optimal_settings as *mut c_void), ("DLSSGetStatsCallback", stats as *mut c_void)] {
        p.set_pointer(name, f);
    }
}

/// `NVSDK_NGX_Feature`: DLSS itself, and an older name for something close to it.
const DLSS: [u32; 2] = [1, 3];

#[repr(C)]
struct Question {
    sdk_version: u32,
    feature: u32,
}

#[repr(C)]
struct Requirement {
    /// 0 if it works.
    missing: u32,
    architecture: u32,
    windows: [u8; 255],
}

unsafe fn requirements(about: *const Question, out: *mut Requirement) -> Status {
    if out.is_null() {
        return INVALID_PARAMETER;
    }
    const WINDOWS_10: &[u8] = b"10.0.10240.16384";
    const NOT_THIS_GPU: u32 = 4;
    const RTX_40: u32 = 0x190;
    let works = about.as_ref().is_none_or(|q| DLSS.contains(&q.feature));
    let mut windows = [0; 255];
    windows[..WINDOWS_10.len()].copy_from_slice(WINDOWS_10);
    let (missing, architecture) = if works { (0, 0) } else { (NOT_THIS_GPU, RTX_40) };
    out.write(Requirement { missing, architecture, windows });
    SUCCESS
}

// ---- the game's device

/// Called once for a device, and again if the game starts over with a new one.
unsafe fn attach(api: Api, make: impl FnOnce() -> Option<Link>) -> Status {
    let old = std::mem::replace(&mut ngx().links[api as usize], make());
    if api == Api::Vulkan {
        // a game that starts over may have destroyed its device without telling us, and there's no way to ask
        std::mem::forget(old);
    }
    SUCCESS
}

unsafe fn attach_vulkan(instance: vk::Instance, physical: vk::PhysicalDevice, device: vk::Device) -> Status {
    attach(Api::Vulkan, || Link::vulkan(Handles { instance, physical, device }))
}

// ---- features

unsafe fn create(api: Api, kind: u32, params: *const Params, out: *mut *const Feature) -> Status {
    let (Some(p), false) = (params.as_ref(), out.is_null()) else { return INVALID_PARAMETER };
    let mut ngx = ngx();
    if !DLSS.contains(&kind) || ngx.links[api as usize].is_none() {
        return UNSUPPORTED;
    }
    let size = |w, h| [p.whole(w).unwrap_or(0), p.whole(h).unwrap_or(0)];
    ngx.last_id += 1;
    let feature = Box::new(Feature {
        id: ngx.last_id,
        render: size("Width", "Height"),
        output: size("OutWidth", "OutHeight"),
        flags: p.whole("DLSS.Feature.Create.Flags").map_or(0, flags),
        quality: p.whole("PerfQualityValue").and_then(quality),
        first: true,
    });
    out.write(&*feature);
    ngx.features.push(feature);
    SUCCESS
}

/// The game's flags as `Frame::flags`.
fn flags(given: u32) -> u32 {
    const LOW_RES_MV: u32 = 1 << 1;
    const NAMES: [(u32, u32); 5] = [(1 << 0, flag::HDR), (1 << 2, flag::MV_JITTERED), (1 << 3, flag::DEPTH_INVERTED), (1 << 5, flag::SHARPEN), (1 << 6, flag::AUTO_EXPOSURE)];
    let flags = NAMES.into_iter().filter(|(bit, _)| given & bit != 0).fold(0, |all, (_, f)| all | f);
    // no flags at all is a game that didn't bother
    if given != 0 && given & LOW_RES_MV == 0 { flags | flag::DISPLAY_RES_MV } else { flags }
}

unsafe fn release(feature: *const Feature) -> Status {
    ngx().features.retain(|f| !std::ptr::eq(&**f, feature));
    SUCCESS
}

/// A texture on Vulkan, which a game wraps in this.
#[repr(C)]
struct VulkanResource {
    view: vk::ImageView,
    image: vk::Image,
    part: vk::ImageSubresourceRange,
    format: vk::Format,
    size: [u32; 2],
    /// 1 for a buffer.
    kind: u32,
    writable: u8,
}

unsafe fn picture(link: &mut Link, object: *mut c_void, state: State) -> ImageRef {
    if !link.is_vulkan() {
        return link.picture(Texture::new(object, state));
    }
    let r = &*object.cast::<VulkanResource>();
    if r.kind != 0 {
        return ImageRef::default();
    }
    let state = if r.writable != 0 { State::Write } else { state };
    let texture = Texture { object: r.image.as_raw() as *mut c_void, view: r.view.as_raw(), size: r.size, state };
    ImageRef { format: r.format.as_raw(), ..link.picture(texture) }
}

unsafe fn evaluate(api: Api, commands: *mut c_void, feature: *const Feature, params: *const Params) -> Status {
    let Some(p) = params.as_ref() else { return INVALID_PARAMETER };
    let Ngx { links, features, .. } = &mut *ngx();
    let Some(link) = &mut links[api as usize] else { return FAIL };
    let Some(feature) = features.iter_mut().find(|f| std::ptr::eq(&***f, feature)) else { return INVALID_PARAMETER };
    if commands.is_null() && api != Api::Dx11 {
        return INVALID_PARAMETER;
    }

    let mut image = |names: &[&str], state, corner: &str| {
        let Some(object) = p.pointer(names) else { return ImageRef::default() };
        let at = |axis: &str| p.whole(&format!("DLSS.{corner}.Subrect.Base.{axis}")).unwrap_or(0) as u16;
        let (x, y) = if corner.is_empty() { (0, 0) } else { (at("X"), at("Y")) };
        ImageRef { x, y, ..picture(link, object, state) }
    };
    let color = image(&["Color", "__ColorInput"], State::Read, "Input.Color");
    let output = image(&["Output", "__Output"], State::Write, "Output");
    let depth = image(&["Depth"], State::Read, "Input.Depth");
    let motion = image(&["MotionVectors", "__MVecInput"], State::Read, "Input.MV");
    let exposure = image(&["ExposureTexture"], State::Read, "");
    let reactive = image(&["DLSS.Input.Bias.Current.Color.Mask", "FSR.reactive"], State::Read, "Input.Bias.Current.Color");

    let first = |sizes: [Option<u32>; 4]| sizes.into_iter().flatten().find(|s| *s != 0).unwrap_or(0);
    let number = |name| p.float(name).unwrap_or(0.0);
    // 1 where it says nothing that makes sense
    let factor = |name| p.float(name).filter(|e| *e > 0.0).unwrap_or(1.0);
    let sharpness = number("Sharpness");
    let mut flags = feature.flags;
    if sharpness > 0.01 {
        flags |= flag::SHARPEN;
    }
    if p.whole("Reset").is_some_and(|r| r != 0) || std::mem::take(&mut feature.first) {
        flags |= flag::RESET;
    }
    let render_w = first([p.whole("DLSS.Render.Subrect.Dimensions.Width"), p.whole("Rect.W"), Some(feature.render[0]), Some(color.width)]);
    let output_w = first([Some(feature.output[0]), Some(output.width), None, None]);
    let frame = Frame {
        color,
        depth,
        motion,
        output,
        exposure,
        reactive,
        render_w,
        render_h: first([p.whole("DLSS.Render.Subrect.Dimensions.Height"), p.whole("Rect.H"), Some(feature.render[1]), Some(color.height)]),
        output_w,
        output_h: first([Some(feature.output[1]), Some(output.height), None, None]),
        jitter_x: number("Jitter.Offset.X"),
        jitter_y: number("Jitter.Offset.Y"),
        mv_scale_x: scale(number("MV.Scale.X")),
        mv_scale_y: scale(number("MV.Scale.Y")),
        // the second makes up for an exposure image that's off by as much
        pre_exposure: factor("DLSS.Pre.Exposure") / factor("DLSS.Exposure.Scale"),
        sharpness,
        flags,
        api: match api {
            Api::Vulkan => api::DLSS_VULKAN,
            Api::Dx11 => api::DLSS_DX11,
            Api::Dx12 => api::DLSS_DX12,
        },
        quality: p.whole("PerfQualityValue").and_then(quality).or(feature.quality).unwrap_or_else(|| quality_of(render_w, output_w)),
        ..Default::default()
    };
    if link.upscale(commands, &frame) { SUCCESS } else { FAIL }
}

// ---- what the DLL offers for each of the APIs

macro_rules! for_each_api {
    ($($module:ident $name:literal $api:expr;)*) => { $(
        mod $module {
            use super::*;
            const API: Api = $api;

            #[export_name = concat!("NVSDK_NGX_", $name, "_Shutdown")]
            unsafe extern "system" fn shutdown() -> Status {
                ngx().links[API as usize] = None;
                SUCCESS
            }

            #[export_name = concat!("NVSDK_NGX_", $name, "_Shutdown1")]
            unsafe extern "system" fn shutdown1(_device: *mut c_void) -> Status { shutdown() }

            #[export_name = concat!("NVSDK_NGX_", $name, "_GetCapabilityParameters")]
            unsafe extern "system" fn capabilities(out: *mut *const Params) -> Status {
                let mut ngx = ngx();
                let all = ngx.capabilities.get_or_insert_with(|| {
                    let all = Box::new(Params::new(false));
                    fill_in(&all);
                    all
                });
                put(out, &**all);
                SUCCESS
            }

            /// The older name.
            #[export_name = concat!("NVSDK_NGX_", $name, "_GetParameters")]
            unsafe extern "system" fn parameters(out: *mut *const Params) -> Status { capabilities(out) }

            #[export_name = concat!("NVSDK_NGX_", $name, "_AllocateParameters")]
            unsafe extern "system" fn allocate(out: *mut *mut Params) -> Status {
                if out.is_null() {
                    return INVALID_PARAMETER;
                }
                out.write(Box::into_raw(Box::new(Params::new(true))));
                SUCCESS
            }

            #[export_name = concat!("NVSDK_NGX_", $name, "_DestroyParameters")]
            unsafe extern "system" fn destroy(params: *mut Params) -> Status {
                if params.as_ref().is_some_and(|p| p.owned) {
                    drop(Box::from_raw(params));
                }
                SUCCESS
            }

            #[export_name = concat!("NVSDK_NGX_", $name, "_PopulateParameters_Impl")]
            unsafe extern "system" fn populate(params: *const Params) -> Status { params.as_ref().map_or(INVALID_PARAMETER, |p| { fill_in(p); SUCCESS }) }

            /// Memory the game would have to set aside, of which we need none.
            #[export_name = concat!("NVSDK_NGX_", $name, "_GetScratchBufferSize")]
            unsafe extern "system" fn scratch_size(_feature: u32, _: *const Params, out: *mut usize) -> Status {
                put(out, 1 << 20);
                SUCCESS
            }

            #[export_name = concat!("NVSDK_NGX_", $name, "_CreateFeature")]
            unsafe extern "system" fn create_feature(_commands: *mut c_void, feature: u32, params: *const Params, out: *mut *const Feature) -> Status { create(API, feature, params, out) }

            #[export_name = concat!("NVSDK_NGX_", $name, "_ReleaseFeature")]
            unsafe extern "system" fn release_feature(feature: *const Feature) -> Status { release(feature) }

            #[export_name = concat!("NVSDK_NGX_", $name, "_EvaluateFeature")]
            unsafe extern "system" fn evaluate_feature(commands: *mut c_void, feature: *const Feature, params: *const Params, _progress: *const c_void) -> Status { evaluate(API, commands, feature, params) }

            #[export_name = concat!("NVSDK_NGX_", $name, "_EvaluateFeature_C")]
            unsafe extern "system" fn evaluate_feature_c(commands: *mut c_void, feature: *const Feature, params: *const Params, _progress: *const c_void) -> Status { evaluate(API, commands, feature, params) }
        }
    )* };
}

for_each_api! {
    vulkan "VULKAN" Api::Vulkan;
    dx11 "D3D11" Api::Dx11;
    dx12 "D3D12" Api::Dx12;
}

type Text = *const c_char;
type WideText = *const u16;

/// The ways to start on Direct3D. Only the device matters to us, and it's always in one of two places.
macro_rules! direct3d {
    ($($link:ident $api:expr, $init:ident $init_ext:ident $init_project:ident $init_with_project:ident $requirements:ident;)*) => { $(
        #[no_mangle]
        unsafe extern "system" fn $init(_app: u64, _folder: WideText, device: *mut c_void) -> Status { attach($api, || Link::$link(device)) }
        #[no_mangle]
        unsafe extern "system" fn $init_ext(_app: u64, _folder: WideText, device: *mut c_void) -> Status { attach($api, || Link::$link(device)) }
        #[no_mangle]
        unsafe extern "system" fn $init_project(_project: Text, _engine: u32, _version: Text, _folder: WideText, device: *mut c_void) -> Status { attach($api, || Link::$link(device)) }
        #[no_mangle]
        unsafe extern "system" fn $init_with_project(_project: Text, _engine: u32, _version: Text, _folder: WideText, device: *mut c_void) -> Status { attach($api, || Link::$link(device)) }
        #[no_mangle]
        unsafe extern "system" fn $requirements(_adapter: *mut c_void, about: *const Question, out: *mut Requirement) -> Status { requirements(about, out) }
    )* };
}

direct3d! {
    dx11 Api::Dx11, NVSDK_NGX_D3D11_Init NVSDK_NGX_D3D11_Init_Ext NVSDK_NGX_D3D11_Init_ProjectID NVSDK_NGX_D3D11_Init_with_ProjectID NVSDK_NGX_D3D11_GetFeatureRequirements;
    dx12 Api::Dx12, NVSDK_NGX_D3D12_Init NVSDK_NGX_D3D12_Init_Ext NVSDK_NGX_D3D12_Init_ProjectID NVSDK_NGX_D3D12_Init_with_ProjectID NVSDK_NGX_D3D12_GetFeatureRequirements;
}

/// The same for Vulkan.
macro_rules! vulkan {
    ($($init:ident)*; $($init_project:ident)*) => {
        $(#[no_mangle]
        unsafe extern "system" fn $init(_app: u64, _folder: WideText, instance: vk::Instance, physical: vk::PhysicalDevice, device: vk::Device) -> Status { attach_vulkan(instance, physical, device) })*
        $(#[no_mangle]
        unsafe extern "system" fn $init_project(_project: Text, _engine: u32, _version: Text, _folder: WideText, instance: vk::Instance, physical: vk::PhysicalDevice, device: vk::Device) -> Status { attach_vulkan(instance, physical, device) })*
    };
}

vulkan! {
    NVSDK_NGX_VULKAN_Init NVSDK_NGX_VULKAN_Init_Ext NVSDK_NGX_VULKAN_Init_Ext2;
    NVSDK_NGX_VULKAN_Init_ProjectID NVSDK_NGX_VULKAN_Init_with_ProjectID NVSDK_NGX_VULKAN_Init_ProjectID_Ext
}

#[no_mangle]
unsafe extern "system" fn NVSDK_NGX_VULKAN_CreateFeature1(device: vk::Device, _commands: *mut c_void, feature: u32, params: *const Params, out: *mut *const Feature) -> Status {
    if ngx().links[Api::Vulkan as usize].is_none() {
        attach_vulkan(vk::Instance::null(), vk::PhysicalDevice::null(), device);
    }
    create(Api::Vulkan, feature, params, out)
}

#[no_mangle]
unsafe extern "system" fn NVSDK_NGX_VULKAN_GetFeatureRequirements(_: vk::Instance, _: vk::PhysicalDevice, about: *const Question, out: *mut Requirement) -> Status { requirements(about, out) }

// ---- the Vulkan extensions it needs, which are none

unsafe fn no_extensions(count: *mut u32, names: *mut *const c_void) {
    put(count, 0);
    put(names, std::ptr::null());
}

#[no_mangle]
unsafe extern "system" fn NVSDK_NGX_VULKAN_RequiredExtensions(instance_count: *mut u32, instance: *mut *const c_void, device_count: *mut u32, device: *mut *const c_void) -> Status {
    no_extensions(instance_count, instance);
    no_extensions(device_count, device);
    SUCCESS
}

#[no_mangle]
unsafe extern "system" fn NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(_about: *const Question, count: *mut u32, names: *mut *const c_void) -> Status {
    no_extensions(count, names);
    SUCCESS
}

#[no_mangle]
unsafe extern "system" fn NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(_: vk::Instance, _: vk::PhysicalDevice, _about: *const Question, count: *mut u32, names: *mut *const c_void) -> Status {
    no_extensions(count, names);
    SUCCESS
}

// ---- for all of them

#[no_mangle]
extern "system" fn GetNGXResultAsString(result: Status) -> *const u16 {
    const fn wide<const N: usize>(name: &str) -> [u16; N] {
        let mut out = [0; N];
        let mut i = 0;
        while i < name.len() {
            out[i] = name.as_bytes()[i] as u16;
            i += 1;
        }
        out
    }
    static NAMES: [[u16; 32]; 2] = [wide("NVSDK_NGX_Result_Fail"), wide("NVSDK_NGX_Result_Success")];
    NAMES[usize::from(result == SUCCESS)].as_ptr()
}

/// The version of DLSS: 3.7.0.
#[no_mangle]
extern "system" fn NVSDK_NGX_GetSnippetVersion() -> u32 { 0x0003_0700 }

#[no_mangle]
extern "system" fn NVSDK_NGX_UpdateFeature(_app: *const c_void, _feature: u32) -> Status { SUCCESS }

const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<Requirement>() == 264);
    assert!(size_of::<VulkanResource>() == 56 && offset_of!(VulkanResource, kind) == 48);
};
