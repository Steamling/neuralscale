//! Picks the upscaler for each frame, and another one when it can't do the frame.

use crate::fsr3::Fsr3;
use crate::fsr4::Fsr4;
use crate::fsr4_full::Full;
use crate::fsr4_lite::Lite;
use crate::gpu::{Commands, Gpu, Rect, Use, Views};
use crate::inputs::{Done, Job, Reason};
use crate::say;
use crate::settings::{Backend, Live};
use crate::sgsr2::Sgsr2;
use ash::vk;
use std::path::PathBuf;
use std::sync::Arc;

/// What was done with a frame, for the status file and the bridge DLL.
#[derive(Default)]
pub struct Outcome {
    pub active: bool,
    /// It was upscaled, not just stretched.
    pub upscaled: bool,
    pub npu: bool,
    pub npu_state: &'static str,
    pub tag: &'static str,
    pub reason: Reason,
    pub gpu_us: u32,
    pub npu_us: u32,
    pub frames: u64,
}

pub trait Engine: Sized {
    fn new(gpu: &Arc<Gpu>, assets: &std::path::Path) -> Result<Self, Reason>;
    /// Start over on the next frame, as after a scene cut.
    fn reset(&mut self);
    fn upscale(&mut self, views: &mut Views, commands: vk::CommandBuffer, job: &Job) -> Result<Done, Reason>;
}

/// An upscaler that's set up the first time it's needed. If that fails, it isn't tried again.
type Slot<E> = Option<Result<E, Reason>>;

pub struct Upscaler {
    pub views: Views,
    fsr3: Slot<Fsr3>,
    sgsr2: Slot<Sgsr2>,
    lite: Slot<Fsr4<Lite>>,
    full: Slot<Fsr4<Full>>,
    last: Option<Backend>,
    assets: PathBuf,
    gpu: Arc<Gpu>,
}

impl Upscaler {
    pub fn new(gpu: Arc<Gpu>, assets: PathBuf) -> Self {
        Self { views: Views::default(), fsr3: None, sgsr2: None, lite: None, full: None, last: None, assets, gpu }
    }

    /// Whether anything has been set up yet.
    pub fn ready(&self) -> bool { matches!(self.fsr3, Some(Ok(_))) || matches!(self.sgsr2, Some(Ok(_))) || matches!(self.lite, Some(Ok(_))) || matches!(self.full, Some(Ok(_))) }

    fn reset(&mut self) {
        fn reset<E: Engine>(slot: &mut Slot<E>) {
            if let Some(Ok(e)) = slot {
                e.reset();
            }
        }
        reset(&mut self.fsr3);
        reset(&mut self.sgsr2);
        reset(&mut self.lite);
        reset(&mut self.full);
    }

    fn attempt(&mut self, backend: Backend, commands: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
        let Self { views, assets, gpu, .. } = self;
        fn attempt<E: Engine>(slot: &mut Slot<E>, gpu: &Arc<Gpu>, assets: &std::path::Path, views: &mut Views, commands: vk::CommandBuffer, job: &Job) -> Result<Done, Reason> {
            match slot.get_or_insert_with(|| E::new(gpu, assets)) {
                Ok(e) => e.upscale(views, commands, job),
                Err(why) => Err(why.clone()),
            }
        }
        match backend {
            Backend::Auto | Backend::Fsr3 => attempt(&mut self.fsr3, gpu, assets, views, commands, job),
            Backend::Sgsr2 => attempt(&mut self.sgsr2, gpu, assets, views, commands, job),
            Backend::Lite | Backend::LiteNpu => attempt(&mut self.lite, gpu, assets, views, commands, job),
            Backend::Full | Backend::FullNpu => attempt(&mut self.full, gpu, assets, views, commands, job),
        }
    }

    pub fn run(&mut self, commands: vk::CommandBuffer, job: &Job, live: &Live) -> Outcome {
        if !live.enabled {
            self.stretch(commands, job);
            return Outcome { active: true, tag: "Off", reason: "bypass_off".into(), ..Default::default() };
        }
        // without an NPU to go by, Automatic is FSR 3
        let wanted = if live.backend == Backend::Auto { Backend::Fsr3 } else { live.backend };
        if self.last.replace(wanted).is_some_and(|last| last != wanted) {
            say!(INFO, "now using {}", wanted.tag());
            self.reset();
        }
        let order: &[Backend] = match wanted {
            Backend::Full | Backend::FullNpu => &[wanted, Backend::Lite, Backend::Fsr3],
            Backend::Fsr3 | Backend::Auto => &[Backend::Fsr3],
            _ => &[wanted, Backend::Fsr3],
        };
        let mut why = None;
        for backend in order {
            match self.attempt(*backend, commands, job) {
                Ok(done) => {
                    let tag = match (*backend == wanted, *backend) {
                        (true, _) => wanted.tag(),
                        (_, Backend::Lite) => Backend::Lite.tag(),
                        _ if wanted == Backend::Sgsr2 => "FSR3.1-GPU (SGSR2 fallback)",
                        _ => "FSR3.1-GPU (fallback)",
                    };
                    return Outcome { active: true, upscaled: true, tag, reason: why.unwrap_or(done.how.into()), gpu_us: done.gpu_us, frames: done.frames, ..Default::default() };
                }
                // what kept the one that was asked for from working says the most
                Err(reason) => why = why.or(Some(reason)),
            }
        }
        self.stretch(commands, job);
        Outcome { active: true, tag: "Blit (fallback)", reason: why.unwrap_or_default(), ..Default::default() }
    }

    /// Only makes the frame bigger, so there's still a picture without any upscaler.
    fn stretch(&self, commands: vk::CommandBuffer, job: &Job) {
        let cmd = Commands { gpu: &self.gpu, raw: commands };
        let (from, to) = (job.color.image, job.output.image);
        let general = vk::ImageLayout::GENERAL;
        let (from_layout, to_layout) = (job.frame.color.layout_or(general), job.frame.output.layout_or(general));
        cmd.change(from, Use::game_wrote(from_layout), Use::COPY_FROM);
        cmd.change(to, Use::game(to_layout), Use::COPY_TO);
        cmd.copy(from, Rect::of(job.frame.render_w, job.frame.render_h), to, Use::COPY_TO.layout, Rect::of(job.out_w, job.out_h));
        cmd.change(from, Use::COPY_FROM, Use::game(from_layout));
        cmd.change(to, Use::COPY_TO, Use::game(to_layout));
    }
}
