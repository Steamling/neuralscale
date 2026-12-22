//! NeuralScale's Vulkan layer. It sits between a game and the driver, waits for the bridge DLLs
//! inside the game to hand it a frame (`proto`), and upscales it on the GPU.

pub mod compat;
mod fsr3;
mod fsr4;
mod fsr4_full;
mod fsr4_lite;
mod gpu;
mod inputs;
pub mod log;
mod proto;
mod sgsr2;
