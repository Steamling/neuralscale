//! Stands in for `vulkan-1.dll` and for NeuralScale's layer behind it. It has no more than the
//! bridge DLL needs, gives out plain memory, and prints every frame it's handed. With
//! `FAKE_LAYER=0` it doesn't answer, as if the layer wasn't there.

#![cfg(windows)]
#![allow(non_snake_case, clippy::missing_safety_doc)]

use ash::vk::{self, Handle};
use neuralscale_proto::{Bell, Mailbox, Ring};
use std::ffi::{c_char, c_void, CStr};
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering::Relaxed};

static MAILBOX: AtomicPtr<Mailbox> = AtomicPtr::new(std::ptr::null_mut());
static ALIVE: AtomicUsize = AtomicUsize::new(0);
static NEXT: AtomicU64 = AtomicU64::new(0x1000);

/// The only buffer is the mailbox.
const MAILBOX_BUFFER: u64 = 0xb0f;

unsafe extern "system" fn create_buffer(_: vk::Device, info: *const vk::BufferCreateInfo, _: *const c_void, out: *mut vk::Buffer) -> vk::Result {
    assert!((*info).size == Mailbox::BYTES && (*info).usage == Mailbox::USAGE);
    out.write(vk::Buffer::from_raw(MAILBOX_BUFFER));
    ALIVE.fetch_add(1, Relaxed);
    vk::Result::SUCCESS
}

unsafe extern "system" fn destroy(_: vk::Device, object: u64, _: *const c_void) {
    if object != 0 {
        println!("  {} left", ALIVE.fetch_sub(1, Relaxed) - 1);
    }
}

unsafe extern "system" fn buffer_needs(_: vk::Device, _: vk::Buffer, out: *mut vk::MemoryRequirements) {
    out.write(vk::MemoryRequirements { size: Mailbox::BYTES, alignment: 64, memory_type_bits: 0b110 });
}

unsafe extern "system" fn allocate(_: vk::Device, info: *const vk::MemoryAllocateInfo, _: *const c_void, out: *mut vk::DeviceMemory) -> vk::Result {
    println!("  memory of type {}", (*info).memory_type_index);
    let memory = Box::leak(vec![0x55_u8; (*info).allocation_size as usize].into_boxed_slice());
    out.write(vk::DeviceMemory::from_raw(memory.as_mut_ptr() as u64));
    ALIVE.fetch_add(1, Relaxed);
    vk::Result::SUCCESS
}

unsafe extern "system" fn bind(_: vk::Device, buffer: vk::Buffer, memory: vk::DeviceMemory, _: u64) -> vk::Result {
    assert!(buffer.as_raw() == MAILBOX_BUFFER);
    MAILBOX.store(memory.as_raw() as *mut Mailbox, Relaxed);
    vk::Result::SUCCESS
}

unsafe extern "system" fn map(_: vk::Device, memory: vk::DeviceMemory, _: u64, _: u64, _: u32, out: *mut *mut c_void) -> vk::Result {
    out.write(memory.as_raw() as *mut c_void);
    vk::Result::SUCCESS
}

unsafe extern "system" fn unmap(_: vk::Device, _: vk::DeviceMemory) {}

unsafe extern "system" fn memory_types(_: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) {
    let mut all = vk::PhysicalDeviceMemoryProperties { memory_type_count: 3, memory_heap_count: 1, ..Default::default() };
    all.memory_types[1].property_flags = vk::MemoryPropertyFlags::DEVICE_LOCAL;
    all.memory_types[2].property_flags = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    out.write(all);
}

unsafe extern "system" fn update_buffer(commands: vk::CommandBuffer, buffer: vk::Buffer, at: u64, size: u64, data: *const Bell) {
    assert!(buffer.as_raw() == MAILBOX_BUFFER && at == Mailbox::BELL_AT && size == size_of::<Bell>() as u64);
    let mailbox = &*MAILBOX.load(Relaxed);
    let Some((Ring::Frame, seq)) = Ring::parse(data.read_unaligned()) else { return println!("  an unknown ring") };
    let Some(f) = mailbox.frame(seq).filter(|_| mailbox.is_one()) else { return println!("  a broken mailbox") };
    println!("  a frame in {:x}", commands.as_raw());
    for (name, i) in [("color", f.color), ("depth", f.depth), ("motion", f.motion), ("output", f.output), ("reactive", f.reactive), ("exposure", f.exposure)] {
        if i.image != 0 {
            println!("    {name} {:x} view {:x} format {} layout {} size {}x{} at {},{}", i.image, i.view, i.format, i.layout, i.width, i.height, i.x, i.y);
        }
    }
    println!("    {}x{} to {}x{}, flags {:#x}, api {}, quality {}", f.render_w, f.render_h, f.output_w, f.output_h, f.flags, f.api, f.quality);
    println!("    jitter {} {}, motion x{} x{}, exposure {}, sharpness {}, view {}", f.jitter_x, f.jitter_y, f.mv_scale_x, f.mv_scale_y, f.pre_exposure, f.sharpness, f.camera_fov_y);
    if std::env::var("FAKE_LAYER").as_deref() != Ok("0") {
        mailbox.answer(seq, true);
    }
}

unsafe extern "system" fn barrier(
    _: vk::CommandBuffer,
    from: vk::PipelineStageFlags,
    to: vk::PipelineStageFlags,
    _: u32,
    _: u32,
    _: *const c_void,
    _: u32,
    _: *const c_void,
    count: u32,
    images: *const vk::ImageMemoryBarrier,
) {
    for i in std::slice::from_raw_parts(images, count as usize) {
        println!("  barrier {:x}: stage {:#x} to {:#x}, layout {} to {}, access {:#x} to {:#x}", i.image.as_raw(), from.as_raw(), to.as_raw(), i.old_layout.as_raw(), i.new_layout.as_raw(), i.src_access_mask.as_raw(), i.dst_access_mask.as_raw());
    }
}

unsafe extern "system" fn blit(_: vk::CommandBuffer, from: vk::Image, _: vk::ImageLayout, to: vk::Image, _: vk::ImageLayout, _: u32, areas: *const vk::ImageBlit, _: vk::Filter) {
    let [a, b] = [(*areas).src_offsets, (*areas).dst_offsets].map(|o| format!("{},{} to {},{}", o[0].x, o[0].y, o[1].x, o[1].y));
    println!("  stretch {:x} {a} into {:x} {b}", from.as_raw(), to.as_raw());
}

unsafe extern "system" fn create_object(_: vk::Device, _: *const c_void, _: *const c_void, out: *mut u64) -> vk::Result {
    out.write(NEXT.fetch_add(1, Relaxed));
    ALIVE.fetch_add(1, Relaxed);
    vk::Result::SUCCESS
}

unsafe extern "system" fn allocate_commands(_: vk::Device, info: *const vk::CommandBufferAllocateInfo, out: *mut u64) -> vk::Result {
    for i in 0..(*info).command_buffer_count {
        out.add(i as usize).write(0xc0 + u64::from(i));
    }
    vk::Result::SUCCESS
}

unsafe extern "system" fn begin(_: vk::CommandBuffer, _: *const c_void) -> vk::Result { vk::Result::SUCCESS }
unsafe extern "system" fn end(_: vk::CommandBuffer) -> vk::Result { vk::Result::SUCCESS }
unsafe extern "system" fn reset_commands(_: vk::CommandBuffer, _: u32) -> vk::Result { vk::Result::SUCCESS }
unsafe extern "system" fn reset_fences(_: vk::Device, _: u32, _: *const vk::Fence) -> vk::Result { vk::Result::SUCCESS }
/// The GPU never gets anything done by itself, only when waited for.
unsafe extern "system" fn fence_status(_: vk::Device, _: vk::Fence) -> vk::Result { vk::Result::NOT_READY }

unsafe extern "system" fn wait(_: vk::Device, _: u32, _: *const vk::Fence, _: u32, _: u64) -> vk::Result {
    println!("  wait");
    vk::Result::SUCCESS
}

unsafe extern "system" fn submit(queue: vk::Queue, count: u32, work: *const vk::SubmitInfo, fence: vk::Fence) -> vk::Result {
    println!("  submit {count} with {} to queue {:x}, fence {}", (*work).command_buffer_count, queue.as_raw(), fence != vk::Fence::null());
    vk::Result::SUCCESS
}

#[no_mangle]
unsafe extern "system" fn vkGetDeviceProcAddr(device: vk::Device, name: *const c_char) -> *const c_void {
    assert!(device != vk::Device::null());
    match CStr::from_ptr(name).to_bytes() {
        b"vkCreateBuffer" => create_buffer as *const c_void,
        b"vkDestroyBuffer" | b"vkFreeMemory" | b"vkDestroyFence" | b"vkDestroyCommandPool" => destroy as *const c_void,
        b"vkGetBufferMemoryRequirements" => buffer_needs as *const c_void,
        b"vkAllocateMemory" => allocate as *const c_void,
        b"vkBindBufferMemory" => bind as *const c_void,
        b"vkMapMemory" => map as *const c_void,
        b"vkUnmapMemory" => unmap as *const c_void,
        b"vkCmdUpdateBuffer" => update_buffer as *const c_void,
        b"vkCmdPipelineBarrier" => barrier as *const c_void,
        b"vkCmdBlitImage" => blit as *const c_void,
        b"vkCreateCommandPool" | b"vkCreateFence" => create_object as *const c_void,
        b"vkAllocateCommandBuffers" => allocate_commands as *const c_void,
        b"vkBeginCommandBuffer" => begin as *const c_void,
        b"vkEndCommandBuffer" => end as *const c_void,
        b"vkResetCommandBuffer" => reset_commands as *const c_void,
        b"vkResetFences" => reset_fences as *const c_void,
        b"vkGetFenceStatus" => fence_status as *const c_void,
        b"vkWaitForFences" => wait as *const c_void,
        b"vkQueueSubmit" => submit as *const c_void,
        _ => std::ptr::null(),
    }
}

#[no_mangle]
unsafe extern "system" fn vkGetInstanceProcAddr(_: vk::Instance, name: *const c_char) -> *const c_void {
    if CStr::from_ptr(name) == c"vkGetPhysicalDeviceMemoryProperties" { memory_types as *const c_void } else { std::ptr::null() }
}

#[no_mangle]
unsafe extern "system" fn vkGetPhysicalDeviceMemoryProperties(gpu: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceMemoryProperties) { memory_types(gpu, out) }
