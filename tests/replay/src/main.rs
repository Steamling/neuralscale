//! Acts like a game with an upscaler on, for testing the layer without one. It draws a small
//! moving scene on the CPU, hands each frame to the layer the way the bridge DLL does, and prints
//! a checksum of every upscaled picture.
//!
//!     replay SCENARIO [FRAMES] [DUMP_PREFIX]
//!
//! The Vulkan loader loads the layer as usual (`VK_INSTANCE_LAYERS`, `VK_LAYER_PATH`), and
//! `NEURALSCALE` says what it upscales with. `compare.sh` runs two builds of the layer on the same
//! frames. With `REPLAY_DRY=1` the frames are recorded but never run on the GPU. With
//! `REPLAY_SCORE=1` it says how close the pictures come to ones drawn at full size, which only
//! means something for the scenarios on a street or a road: `still`, `stroll`, `drive` and so on.
//! `REPLAY_IDEAL` is a folder to keep those in, so that they're only drawn once.
//! `REPLAY_DRAWABLE=1` or `0` says whether the game's output can be drawn into, and `REPLAY_MAP2=1`
//! has memory mapped with `vkMapMemory2KHR`, as Wine does for a game that turned that on. With
//! `REPLAY_HURT=NUMBER` the first half of the frames say things about themselves that can't be true,
//! and have pixels that aren't even numbers, differently for each `NUMBER`. The rest show how well it
//! got over that. `REPLAY_OFF=FROM-TO` switches the upscaler off for those frames, through the file in
//! `NEURALSCALE_CTRL_FILE`.

mod hurt;
mod scene;

use ash::vk::{self, Handle};
use neuralscale_proto::{flag, Bell, Frame, ImageRef, Mailbox, Ring};
use scene::{Scenario, SCENARIOS};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Gpu {
    device: ash::Device,
    memory: vk::PhysicalDeviceMemoryProperties,
    /// The newer way to map memory, which Wine uses if it can.
    map2: Option<ash::khr::map_memory2::Device>,
}

struct Buffer {
    raw: vk::Buffer,
    at: *mut u8,
    size: usize,
}

struct Image {
    raw: vk::Image,
    format: vk::Format,
    w: u32,
    h: u32,
    aspect: vk::ImageAspectFlags,
    layout: vk::ImageLayout,
    /// Its pixels, on their way there or back.
    pixels: Buffer,
}

impl Gpu {
    fn allocate(&self, needs: vk::MemoryRequirements, want: vk::MemoryPropertyFlags) -> Result<vk::DeviceMemory> {
        let types = self.memory.memory_types_as_slice();
        let fits = |i: &usize| needs.memory_type_bits & 1 << i != 0 && types[*i].property_flags.contains(want);
        let index = (0..types.len()).find(fits).ok_or("no such memory")? as u32;
        Ok(unsafe { self.device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(needs.size).memory_type_index(index), None) }?)
    }

    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags) -> Result<Buffer> {
        let d = &self.device;
        unsafe {
            let raw = d.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?;
            let memory = self.allocate(d.get_buffer_memory_requirements(raw), vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)?;
            d.bind_buffer_memory(raw, memory, 0)?;
            let at = match &self.map2 {
                Some(newer) => {
                    let mut at = std::ptr::null_mut();
                    (newer.fp().map_memory2_khr)(d.handle(), &vk::MemoryMapInfoKHR::default().memory(memory).size(size), &mut at).result()?;
                    at
                }
                None => d.map_memory(memory, 0, size, Default::default())?,
            };
            let at = at.cast::<u8>();
            at.write_bytes(0, size as usize);
            Ok(Buffer { raw, at, size: size as usize })
        }
    }

    fn image(&self, format: vk::Format, [w, h]: [u32; 2], usage: vk::ImageUsageFlags) -> Result<Image> {
        let d = &self.device;
        let depth = format == vk::Format::D32_SFLOAT;
        let usage = usage | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC;
        let info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(usage);
        let raw = unsafe { d.create_image(&info, None) }?;
        unsafe { d.bind_image_memory(raw, self.allocate(d.get_image_memory_requirements(raw), vk::MemoryPropertyFlags::empty())?, 0) }?;
        let bytes = u64::from(w) * u64::from(h) * scene::bytes(format) as u64;
        let aspect = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let pixels = self.buffer(bytes, vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)?;
        Ok(Image { raw, format, w, h, aspect, layout: vk::ImageLayout::UNDEFINED, pixels })
    }

    /// Waits for everything before, too.
    fn change(&self, commands: vk::CommandBuffer, image: &mut Image, to: vk::ImageLayout) {
        let any = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let barrier = vk::ImageMemoryBarrier::default()
            .src_access_mask(any)
            .dst_access_mask(any)
            .old_layout(image.layout)
            .new_layout(to)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image.raw)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: image.aspect, level_count: 1, layer_count: 1, ..Default::default() });
        let all = vk::PipelineStageFlags::ALL_COMMANDS;
        unsafe { self.device.cmd_pipeline_barrier(commands, all, all, Default::default(), &[], &[], &[barrier]) };
        image.layout = to;
    }

    fn upload(&self, commands: vk::CommandBuffer, image: &mut Image) {
        self.change(commands, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
        unsafe { self.device.cmd_copy_buffer_to_image(commands, image.pixels.raw, image.raw, image.layout, &[image.whole()]) };
        self.change(commands, image, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    }

    fn download(&self, commands: vk::CommandBuffer, image: &mut Image) {
        self.change(commands, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
        unsafe { self.device.cmd_copy_image_to_buffer(commands, image.raw, image.layout, image.pixels.raw, &[image.whole()]) };
    }

    fn ring(&self, commands: vk::CommandBuffer, mailbox: &Buffer, ring: Ring, seq: u64) {
        let bell: Bell = ring.bell(seq);
        unsafe { self.device.cmd_update_buffer(commands, mailbox.raw, Mailbox::BELL_AT, std::slice::from_raw_parts(bell.as_ptr().cast(), size_of::<Bell>())) };
    }
}

impl Buffer {
    fn bytes(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.at, self.size) } }
}

impl Image {
    fn whole(&self) -> vk::BufferImageCopy {
        let part = vk::ImageSubresourceLayers { aspect_mask: self.aspect, layer_count: 1, ..Default::default() };
        vk::BufferImageCopy { image_subresource: part, image_extent: vk::Extent3D { width: self.w, height: self.h, depth: 1 }, ..Default::default() }
    }

    fn put(&mut self, x: u32, y: u32, value: [f32; 4]) {
        let (format, size) = (self.format, scene::bytes(self.format));
        let at = (y as usize * self.w as usize + x as usize) * size;
        scene::write(format, &mut self.pixels.bytes()[at..at + size], value);
    }

    fn give(&self) -> ImageRef {
        ImageRef { image: self.raw.as_raw(), format: self.format.as_raw(), layout: self.layout.as_raw(), width: self.w, height: self.h, ..Default::default() }
    }
}

/// How close the pictures come to what the game would have drawn at full size.
#[derive(Default)]
struct Score {
    /// The last picture's difference from the ideal one.
    last: Vec<f32>,
    /// The mean square of that for each frame, and of how much it changed since the one before.
    wrong: Vec<f32>,
    restless: Vec<f32>,
    /// Where the ideal pictures are kept, since they take longer than all the rest.
    kept: Option<std::path::PathBuf>,
}

impl Score {
    /// The ideal picture, from 0 to 65535.
    fn ideal(&self, s: &Scenario, t: u32) -> Vec<u16> {
        let file = self.kept.as_ref().map(|folder| folder.join(format!("{}-{t}.ideal", s.name)));
        let [w, h] = s.output;
        if let Some(bytes) = file.as_ref().and_then(|f| std::fs::read(f).ok()).filter(|b| b.len() == (w * h * 6) as usize) {
            return bytes.chunks_exact(2).map(|b| u16::from_ne_bytes([b[0], b[1]])).collect();
        }
        let rows: Vec<u32> = (0..h).collect();
        let share = rows.len().div_ceil(std::thread::available_parallelism().map_or(1, usize::from));
        let row = |y: u32| (0..w).flat_map(move |x| s.ideal(x, y, t).map(|c| (c.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16));
        let all: Vec<u16> = std::thread::scope(|scope| {
            let parts: Vec<_> = rows.chunks(share).map(|part| scope.spawn(move || part.iter().copied().flat_map(row).collect::<Vec<_>>())).collect();
            parts.into_iter().flat_map(|p| p.join().unwrap_or_default()).collect()
        });
        if let Some(file) = file {
            let _ = std::fs::write(file, all.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>());
        }
        all
    }

    fn add(&mut self, s: &Scenario, t: u32, picture: &[u8]) {
        let seen = picture.chunks_exact(scene::bytes(s.color)).flat_map(|pixel| scene::as_seen(&scene::read(s.color, pixel).map(|c| c / s.too_bright(t))));
        let now: Vec<f32> = seen.zip(self.ideal(s, t)).map(|(is, ideal)| is - f32::from(ideal) / 65535.0).collect();
        let mean = |sum: f32| sum / now.len() as f32;
        self.wrong.push(mean(now.iter().map(|d| d * d).sum()));
        if !self.last.is_empty() {
            self.restless.push(mean(now.iter().zip(&self.last).map(|(a, b)| (a - b) * (a - b)).sum()));
        }
        self.last = now;
    }
}

impl std::fmt::Display for Score {
    /// In decibels, where more is better: how close, once it has settled, and how steady.
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let decibels = |all: &[f32]| {
            let settled = &all[all.len() / 2..];
            -10.0 * (settled.iter().sum::<f32>() / settled.len().max(1) as f32).max(1e-10).log10()
        };
        let first = self.wrong.first().map_or(0.0, |w| -10.0 * w.log10());
        write!(f, "score: close {:.2} dB, steady {:.2} dB, first frame {first:.2} dB", decibels(&self.wrong), decibels(&self.restless))
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(!0, |c, b| (0..8).fold(c ^ u32::from(*b), |c, _| c >> 1 ^ (0xedb8_8320 & (c & 1).wrapping_neg())))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(s) = args.first().and_then(|name| SCENARIOS.iter().find(|s| s.name == name)) else {
        SCENARIOS.iter().for_each(|s| println!("{}", s.name));
        std::process::exit(2);
    };
    let frames = args.get(1).map_or(Ok(5), |n| n.parse())?;
    // a game goes on while an upscaler is being set up, but these pictures should be the same every time
    if std::env::var_os("NEURALSCALE_SET_UP_WAIT_MS").is_none() {
        std::env::set_var("NEURALSCALE_SET_UP_WAIT_MS", "600000");
    }
    play(s, frames, args.get(2).map(String::as_str))
}

fn play(s: &Scenario, frames: u32, dump: Option<&str>) -> Result<()> {
    let entry = unsafe { ash::Entry::load() }?;
    let app = vk::ApplicationInfo::default().application_name(c"replay").api_version(vk::API_VERSION_1_3);
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }?;
    let physical = *unsafe { instance.enumerate_physical_devices() }?.first().ok_or("no GPU")?;
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let family = families.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).ok_or("no queue")? as u32;
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&[1.0])];
    let map2 = std::env::var_os("REPLAY_MAP2").is_some();
    let names = [ash::khr::map_memory2::NAME.as_ptr()];
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(if map2 { &names } else { &[] });
    let device = unsafe { instance.create_device(physical, &info, None) }?;
    let map2 = map2.then(|| ash::khr::map_memory2::Device::new(&instance, &device));
    let gpu = Gpu { device, memory: unsafe { instance.get_physical_device_memory_properties(physical) }, map2 };
    let d = &gpu.device;
    let queue = unsafe { d.get_device_queue(family, 0) };

    let mail = gpu.buffer(Mailbox::BYTES, Mailbox::USAGE)?;
    let mailbox = unsafe { &*mail.at.cast::<Mailbox>() };
    mailbox.open();

    let motion_size = s.motion_size();
    let depth_usage = if s.depth == vk::Format::D32_SFLOAT { vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT } else { Default::default() };
    let none = vk::ImageUsageFlags::empty();
    let mut color = gpu.image(s.color, s.render, vk::ImageUsageFlags::COLOR_ATTACHMENT)?;
    let mut depth = gpu.image(s.depth, s.render, depth_usage)?;
    let mut motion = gpu.image(s.motion, motion_size, none)?;
    // some games let their output be drawn into or written by shaders, some don't
    let allowed = |name: &str, usually: bool, usage| if std::env::var(name).map_or(usually, |v| v == "1") { usage } else { none };
    let drawable = allowed("REPLAY_DRAWABLE", s.output_drawable(), vk::ImageUsageFlags::COLOR_ATTACHMENT);
    let writable = allowed("REPLAY_WRITABLE", true, vk::ImageUsageFlags::STORAGE);
    let mut output = gpu.image(s.color, s.output, writable | drawable)?;
    let mut mask = gpu.image(vk::Format::R8_UNORM, s.render, none)?;
    let mut exposure = gpu.image(vk::Format::R32_SFLOAT, [1, 1], none)?;

    let pool = vk::CommandPoolCreateInfo::default().flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER).queue_family_index(family);
    let pool = unsafe { d.create_command_pool(&pool, None) }?;
    let commands = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) }?;
    let once = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    let submit = [vk::SubmitInfo::default().command_buffers(&commands)];
    let c = commands[0];
    let run = || unsafe { d.queue_submit(queue, &submit, vk::Fence::null()).and_then(|()| d.queue_wait_idle(queue)) };

    unsafe { d.begin_command_buffer(c, &once) }?;
    gpu.ring(c, &mail, Ring::Hello, 7);
    unsafe { d.end_command_buffer(c) }?;
    run()?;
    println!("{}: the layer is {}", s.name, if mailbox.answered(7) { "there" } else { "missing" });

    // The NPU takes a while to get ready. Until it is, the first frame is played again and again.
    let status = std::env::var_os("NEURALSCALE_STATUS_FILE").unwrap_or_default();
    let mut waiting = std::env::var("REPLAY_WAIT_FOR").ok();
    let (mut t, mut seq, waited) = (0, 100, waiting.is_some());
    // To see how fast it is, the same picture is played over and over. Making a new one takes so long
    // that the GPU would slow down in between.
    let fast = std::env::var_os("REPLAY_FAST").is_some();
    let mut times = Vec::new();
    let mut score = std::env::var_os("REPLAY_SCORE").map(|_| Score { kept: std::env::var_os("REPLAY_IDEAL").map(Into::into), ..Default::default() });
    let mut hurt = std::env::var("REPLAY_HURT").ok().and_then(|n| n.parse().ok()).map(hurt::Hurt::new);
    let off = std::env::var("REPLAY_OFF").ok().and_then(|r| r.split_once('-').and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))));
    while t < frames {
        if let (Some((from, to)), Some(file)) = (off.filter(|(from, to)| [*from, *to].contains(&t)), std::env::var_os("NEURALSCALE_CTRL_FILE")) {
            // the layer looks at it ten times a second, and only while there are frames
            std::fs::write(file, format!("enabled={}\n", u8::from(!(from..to).contains(&t))))?;
            for _ in 0..3 {
                std::thread::sleep(std::time::Duration::from_millis(150));
                unsafe { d.begin_command_buffer(c, &once) }?;
                gpu.ring(c, &mail, Ring::Hello, 7);
                unsafe { d.end_command_buffer(c) }?;
            }
        }
        let (render, jitter) = (s.render_at(t), s.looks_at(t));
        let again = fast && seq > 100;
        if !again {
            for y in 0..s.render[1] {
                for x in 0..s.render[0] {
                    let p = s.at((x as f32 + 0.5 + jitter[0]) / render[0] as f32, (y as f32 + 0.5 + jitter[1]) / render[1] as f32, t);
                    let [r, g, b, a] = p.color;
                    color.put(x, y, [r * s.too_bright(t), g * s.too_bright(t), b * s.too_bright(t), a]);
                    depth.put(x, y, [if s.depth_inverted() { p.near } else { 1.0 - p.near }; 4]);
                    mask.put(x, y, [f32::from(p.bright > 0.9); 4]);
                }
            }
            // a game draws these along with the rest, so they're of what its depth is of
            let aside = if s.motion_with_depth() { jitter } else { [0.0; 2] };
            let (pixels, shaken) = (s.motion_in(t), s.shaken(t));
            for y in 0..motion_size[1] {
                for x in 0..motion_size[0] {
                    let p = s.at((x as f32 + 0.5 + aside[0]) / motion_size[0] as f32, (y as f32 + 0.5 + aside[1]) / motion_size[1] as f32, t);
                    let moved = [0, 1].map(|i| (p.moved[i] + shaken[i]) * pixels[i] as f32 * s.mv_scale[i]);
                    motion.put(x, y, [moved[0], moved[1], 0.0, 0.0]);
                }
            }
            exposure.put(0, 0, [s.exposure_at(t); 4]);
            if let Some(hurt) = hurt.as_mut().filter(|_| t < frames / 2) {
                hurt.pixels(render).into_iter().for_each(|(x, y, bad)| color.put(x, y, bad));
                hurt.pixels(motion_size).into_iter().for_each(|(x, y, bad)| motion.put(x, y, bad));
                hurt.pixels(render).into_iter().for_each(|(x, y, bad)| depth.put(x, y, bad));
            }
        }

        unsafe { d.begin_command_buffer(c, &once) }?;
        for image in [&mut color, &mut depth, &mut motion, &mut mask, &mut exposure].into_iter().filter(|_| !again) {
            gpu.upload(c, image);
        }
        // pink, to see what was left out
        gpu.change(c, &mut output, vk::ImageLayout::GENERAL);
        let whole = vk::ImageSubresourceRange { aspect_mask: output.aspect, level_count: 1, layer_count: 1, ..Default::default() };
        unsafe { d.cmd_clear_color_image(c, output.raw, output.layout, &vk::ClearColorValue { float32: [1.0, 0.0, 1.0, 1.0] }, &[whole]) };
        gpu.change(c, &mut output, vk::ImageLayout::GENERAL);

        seq += 1;
        let mut frame = Frame {
            color: color.give(),
            depth: depth.give(),
            motion: motion.give(),
            output: output.give(),
            reactive: if s.mask { mask.give() } else { ImageRef::default() },
            exposure: if s.exposure { exposure.give() } else { ImageRef::default() },
            ..s.frame(t)
        };
        if waited && t == 0 {
            frame.flags |= flag::RESET;
        }
        if let Some(hurt) = hurt.as_mut().filter(|_| t < frames / 2) {
            hurt.frame(&mut frame);
        }
        mailbox.put(seq, &frame);
        gpu.ring(c, &mail, Ring::Frame, seq);
        let drawn = if mailbox.drawn(seq) { "drawn" } else { "left alone" };
        if !fast {
            gpu.download(c, &mut output);
        }
        unsafe { d.end_command_buffer(c) }?;
        if std::env::var_os("REPLAY_DRY").is_some() {
            println!("frame {t} {drawn}, not run");
            t += 1;
            continue;
        }
        // a game that has to wait for its drive in the middle of a frame
        if t == 2 && waiting.is_none() {
            if let Some(ms) = std::env::var("REPLAY_STALL_MS").ok().and_then(|n| n.parse().ok()) {
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
        }
        let started = std::time::Instant::now();
        run()?;
        if let Some(line) = &waiting {
            if std::fs::read_to_string(&status).is_ok_and(|s| s.lines().any(|l| l == line)) {
                waiting = None;
            }
            continue;
        }
        if fast {
            times.push(started.elapsed().as_secs_f32() * 1000.0);
            t += 1;
            continue;
        }
        let picture = output.pixels.bytes();
        println!("frame {t} {drawn} {:08x}", crc32(picture));
        if let Some(score) = &mut score {
            score.add(s, t, picture);
        }
        if let Some(prefix) = dump {
            std::fs::write(format!("{prefix}-{t}.raw"), picture)?;
        }
        t += 1;
    }
    if let Some(score) = score {
        println!("{score}");
    }
    times.sort_by(f32::total_cmp);
    if let (Some(least), Some(most)) = (times.first(), times.last()) {
        println!("{frames} frames, each {:.1} ms, or from {least:.1} to {most:.1}", times[times.len() / 2]);
    }
    unsafe {
        d.device_wait_idle()?;
        d.destroy_device(None);
        instance.destroy_instance(None);
    }
    Ok(())
}
