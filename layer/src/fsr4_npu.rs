//! FSR 4.1 Lite with its network on the NPU. The GPU never stands still for it: while the NPU
//! works on a frame, the GPU finishes the one before. So the picture is a frame later than it
//! would be, and the game gets back most of the time the network took from the GPU.

use crate::fsr4::{Images, Network, Settings, Shot};
use crate::fsr4_lite::Lite;
use crate::gpu::{Buffer, Commands, Event, Gpu, Image, Old, Rect, Timer, Use};
use crate::inputs::Reason;
use crate::npu::{Job, Npu, Status, PLACE, PLACES};
use crate::say;
use ash::vk;
use std::path::Path;
use std::sync::Arc;

pub struct LiteNpu {
    lite: Lite,
    // The thread uses the link's memory until it has ended, so it has to go first.
    npu: Npu,
    link: Option<Link>,
    /// The last frame's network ran on the NPU.
    active: bool,
    gpu: Arc<Gpu>,
}

/// Events have to be free for certain when they're used again: one the GPU still waits for must
/// never be taken back.
const EVENTS: usize = 8;

/// What the GPU and the NPU share.
struct Link {
    /// Every place, as the shaders' working memory.
    memory: Buffer,
    /// The NPU has memory of its own, so its thread copies.
    copies: bool,
    /// Where the GPU says which frame it has done, for each place.
    marks: Buffer,
    events: Vec<Event>,
    seq: u32,
    /// The frames whose last pass is still to do.
    waiting: [Option<Waiting>; PLACES],
    /// Copies of the game's picture, which may have changed by the time it's needed.
    colors: [Option<Color>; PLACES],
    old: Old<Color>,
}

struct Waiting {
    seq: u32,
    settings: Settings,
}

struct Color {
    image: Image,
    format: vk::Format,
}

impl Link {
    fn new(gpu: &Arc<Gpu>, file: Option<i32>) -> Option<Self> {
        type U = vk::BufferUsageFlags;
        let (size, usage) = ((PLACES * PLACE) as u64, U::STORAGE_BUFFER | U::TRANSFER_DST);
        let imported = file.and_then(|f| Buffer::from_file(gpu, f, size, usage));
        let copies = imported.is_none();
        if copies {
            say!(INFO, "the GPU can't use the NPU's memory, so frames are copied");
        }
        let memory = match imported {
            Some(memory) => memory,
            None => Buffer::read_back(gpu, size, usage)?,
        };
        let marks = Buffer::shared(gpu, 4 * PLACES as u64, U::TRANSFER_DST)?;
        marks.zero();
        let events = (0..EVENTS).map(|_| Event::new(gpu)).collect::<Option<_>>()?;
        Some(Self { memory, copies, marks, events, seq: 0, waiting: [None, None], colors: [None, None], old: Old::default() })
    }

    fn place(&self, place: usize) -> vk::DescriptorBufferInfo { self.memory.part((place * PLACE) as u64, PLACE as u64) }
    fn event(&self, seq: u32) -> vk::Event { self.events[seq as usize % EVENTS].raw }

    /// Keeps a copy of what the last pass needs from the game.
    fn keep(&mut self, cmd: &Commands, gpu: &Arc<Gpu>, place: usize, shot: &Shot) -> Option<()> {
        let (w, h) = shot.render;
        let fits = |c: &Color| c.format == shot.color.format && c.image.w >= w && c.image.h >= h;
        if !self.colors[place].as_ref().is_some_and(fits) {
            let image = Image::new(gpu, w, h, shot.color.format, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)?;
            let before = self.colors[place].replace(Color { image, format: shot.color.format });
            self.old.keep(self.seq.into(), before);
        }
        let color = self.colors[place].as_mut()?;
        let to = color.image.raw();
        cmd.change(shot.color.image, Use::READ, Use::COPY_FROM);
        cmd.change(to, if color.image.ready { Use::READ } else { Use::FRESH }, Use::COPY_TO);
        cmd.copy_exactly(shot.color.image, to, Rect::of(w, h));
        cmd.change(to, Use::COPY_TO, Use::READ);
        cmd.change(shot.color.image, Use::COPY_FROM, Use::READ);
        color.image.ready = true;
        self.waiting[place] = Some(Waiting { seq: self.seq, settings: shot.settings });
        Some(())
    }
}

impl LiteNpu {
    /// The link to the NPU, once it's ready.
    fn link(&mut self, cmd: &Commands) -> Result<(), Reason> {
        match self.npu.status() {
            Status::Starting => Err("npu_starting".into()),
            Status::Failed(why) => Err(why),
            Status::Ready(_) if self.link.is_some() => Ok(()),
            Status::Ready(file) => {
                let link = Link::new(&self.gpu, file);
                let link = self.link.insert(link.ok_or("npu_memory")?);
                // the borders around what the shaders write have to be empty
                cmd.zero(&link.memory);
                cmd.wait(Use::CLEAR, Use::SHADER);
                Ok(())
            }
        }
    }

    fn give_up(&mut self) {
        say!(WARN, "the NPU doesn't answer, so FSR 4.1 Lite goes on on the GPU");
        if let Some(link) = &self.link {
            for event in &link.events {
                let _ = unsafe { self.gpu.dev.set_event(event.raw) };
            }
        }
        self.npu.abandon();
        // the thread may still be using these
        std::mem::forget(self.link.take());
    }
}

impl Network for LiteNpu {
    const LEAST: (u32, u32) = Lite::LEAST;
    const RES_UNSUPPORTED: &'static str = "lite_npu_res_unsupported";
    const OFFSET_UNSUPPORTED: &'static str = "lite_npu_offset_unsupported";
    const VIEW_FAIL: &'static str = "lite_npu_view_fail";
    const IMG_ALLOC: &'static str = "lite_npu_img_alloc";

    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        Ok(Self { lite: Lite::new(gpu, assets)?, npu: Npu::start(gpu, assets)?, link: None, active: false, gpu: gpu.clone() })
    }

    fn prepare(&mut self, cmd: &Commands) { self.lite.prepare(cmd) }

    fn run(&mut self, cmd: &Commands, timer: &mut Timer, images: &Images, shot: &Shot) -> Reason {
        self.active = false;
        if let Err(why) = self.link(cmd) {
            self.lite.run(cmd, timer, images, shot);
            return why;
        }
        let Some(link) = self.link.as_mut() else { return Reason::default() };
        link.seq = link.seq.wrapping_add(1);
        link.old.tidy(link.seq.into());
        let (seq, place) = (link.seq, link.seq as usize % PLACES);
        // what was here two frames ago is nearly always done by now
        let busy = seq.wrapping_sub(PLACES as u32);
        if seq > PLACES as u32 && !self.npu.wait(place, busy) {
            self.give_up();
            self.lite.run(cmd, timer, images, shot);
            return "npu_stuck".into();
        }

        // finish the frame before this one
        let before = place ^ 1;
        let last = link.waiting[before].take().filter(|w| w.seq == seq.wrapping_sub(1));
        let shown = match (last, &link.colors[before]) {
            (Some(last), Some(color)) => {
                timer.pause(cmd);
                cmd.wait_for(link.event(last.seq), Use::CPU_WRITE, Use::SHADER);
                timer.resume(cmd);
                self.lite.finish(cmd, images, &Shot { settings: last.settings, ..shot.with_color(color.image.view()) }, link.place(before));
                cmd.wait(Use::WRITE, Use::SHADER);
                true
            }
            _ => false,
        };

        // start this one, and say so
        let event = link.event(seq);
        let _ = unsafe { self.gpu.dev.reset_event(event) };
        self.lite.start(cmd, images, shot, link.place(place));
        cmd.wait(Use::WRITE, Use::CLEAR_OR_CPU);
        cmd.fill(&link.marks, 4 * place as u64, seq);
        cmd.wait(Use::CLEAR, Use::CPU_READ);
        let mark = link.marks.word(place);
        let copy = link.copies.then(|| link.memory.at());
        let kept = link.keep(cmd, &self.gpu, place, shot).is_some();
        self.npu.give(Job { place, seq, mark, event, copy });

        if shown {
            self.lite.rest(seq.into());
        } else {
            // the very first frame has none before it to show
            cmd.wait(Use::WRITE, Use::SHADER);
            self.lite.run(cmd, timer, images, &Shot { measure: false, ..*shot });
        }
        self.active = shown;
        if kept { "ok_fsr412_lite_npu_async".into() } else { "npu_color_copy".into() }
    }

    fn forget(&mut self) {
        if let Some(link) = &mut self.link {
            link.waiting = Default::default();
        }
    }

    fn npu(&self) -> Option<(bool, u32)> { Some((self.active, self.npu.us())) }
}
