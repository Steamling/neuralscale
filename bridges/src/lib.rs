//! The DLL a game loads in place of its upscaler's own. It has the functions of NVIDIA's DLSS
//! (`nvngx.dll`), AMD's FSR 2, 3 and 4 and Intel's XeSS, all in one, and is installed once under
//! each of their names. None of them upscale anything here: they gather what the game says about
//! its frame into a `Frame`, and `Link` hands that to the Vulkan layer. What isn't upscaling goes
//! on to the game's own copy of the library (`original`).
//!
//! Games on Direct3D run on Vulkan underneath, through DXVK or vkd3d-proton, and those can say
//! which Vulkan image is behind a Direct3D texture (`interop`).

#![cfg(windows)]
#![allow(non_snake_case, clippy::missing_safety_doc, clippy::too_many_arguments)]

mod common;
mod fsr;
mod fsr2_3;
mod fsr4;
mod interop;
mod link;
mod ngx;
mod original;
mod win;
mod xess;
