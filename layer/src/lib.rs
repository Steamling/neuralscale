//! NeuralScale's Vulkan layer. It sits between a game and the driver, waits for the bridge DLLs
//! inside the game to hand it a frame (`neuralscale_proto`), and upscales it on the GPU.

mod features;
mod fsr3;
mod fsr4;
mod fsr4_lite;
mod fsr4_npu;
mod governor;
mod gpu;
mod inputs;
mod layer;
mod loader;
pub mod log;
mod npu;
mod rdr2;
mod settings;
mod sgsr2;
mod spoof;
mod steamling;
mod status;
mod upscaler;

/// Where the Vulkan loader starts. Nothing else is exported: a program that's linked to Vulkan
/// would find our functions in place of the loader's.
///
/// # Safety
/// The loader has to pass its own struct, or null.
#[no_mangle]
pub unsafe extern "system" fn vkNegotiateLoaderLayerInterfaceVersion(with: *mut loader::Negotiate) -> ash::vk::Result {
    let Some(with) = with.as_mut() else { return ash::vk::Result::ERROR_INITIALIZATION_FAILED };
    with.answer(layer::get_instance_proc_addr, layer::get_device_proc_addr);
    ash::vk::Result::SUCCESS
}
