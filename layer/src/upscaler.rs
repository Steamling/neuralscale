//! Picks the upscaler for each frame, and another one when it can't do the frame.

use crate::fsr3::Fsr3;
use crate::fsr4::Fsr4;
use crate::fsr4_lite::Lite;
use crate::fsr4_npu::LiteNpu;
use crate::gpu::{Commands, Gpu, Use, Views, SLOTS};
use crate::inputs::{Done, Job, Reason};
use crate::say;
use crate::settings::{Backend, Live};
use crate::sgsr2::Sgsr2;
use crate::steamling::Steamling;
use ash::vk;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// What was done with a frame, for the status file and the bridge DLL.
#[derive(Default)]
pub struct Outcome {
    pub active: bool,
    pub npu: bool,
    pub tag: &'static str,
    pub reason: Reason,
    pub gpu_us: u32,
    pub npu_us: u32,
    pub frames: u64,
}

pub trait Engine: Sized + Send + 'static {
    fn new(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason>;
    /// Start over on the next frame, as after a scene cut.
    fn reset(&mut self);
    fn upscale(&mut self, views: &mut Views, commands: vk::CommandBuffer, job: &Job) -> Result<Done, Reason>;
    /// Whether the last frame went through the NPU and how many microseconds that took, if it can
    /// use one.
    fn npu(&self) -> Option<(bool, u32)> { None }
}

/// Why a frame has to do without an upscaler.
enum Not {
    /// It's still being set up.
    Yet,
    Now(Reason),
}

type SetUp<E> = Result<E, Reason>;

#[derive(Default)]
enum State<E> {
    #[default]
    None,
    /// On a thread of its own. Compiling its shaders can take longer than many frames.
    Starting(JoinHandle<SetUp<E>>),
    /// If that failed, it isn't tried again.
    Settled(SetUp<E>),
}

/// An upscaler that's set up the first time it's needed, while the game goes on.
struct Slot<E> {
    state: State<E>,
    /// The frame it was last needed for, and when that was.
    last: Option<(u64, Instant)>,
}

impl<E> Default for Slot<E> {
    fn default() -> Self { Self { state: State::None, last: None } }
}

/// What's the same for all of them.
trait AnySlot {
    fn start(&mut self, gpu: &Arc<Gpu>, assets: &Path);
    /// Whether it's there, or never will be. Waits that long for it.
    fn settled(&mut self, patience: Duration) -> bool;
    fn reset(&mut self);
}

impl<E: Engine> AnySlot for Slot<E> {
    fn start(&mut self, gpu: &Arc<Gpu>, assets: &Path) {
        if !matches!(self.state, State::None) {
            return;
        }
        self.last.get_or_insert((0, Instant::now()));
        let (gpu, assets) = (gpu.clone(), assets.to_owned());
        let thread = std::thread::Builder::new().name("neuralscale-new".into()).spawn(move || E::new(&gpu, &assets));
        self.state = thread.map_or_else(|_| State::Settled(Err("no_thread".into())), State::Starting);
    }

    fn settled(&mut self, patience: Duration) -> bool {
        // Once ready, leave the engine and its frame resources in place.
        let State::Starting(thread) = &self.state else { return matches!(self.state, State::Settled(_)) };
        if !thread.is_finished() {
            if patience.is_zero() { return false }
            let since = Instant::now();
            while !thread.is_finished() {
                if since.elapsed() >= patience { return false }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        let State::Starting(thread) = std::mem::take(&mut self.state) else { unreachable!() };
        self.state = State::Settled(thread.join().unwrap_or_else(|_| Err("setup_crashed".into())));
        true
    }

    fn reset(&mut self) {
        if let State::Settled(Ok(engine)) = &mut self.state {
            engine.reset();
        }
    }
}

impl<E: Engine> Slot<E> {
    fn ready(&self) -> Option<&E> {
        match &self.state {
            State::Settled(Ok(engine)) => Some(engine),
            _ => None,
        }
    }

    /// Takes the upscaler out if nothing has needed it for a while. By then the GPU is done with
    /// the last frame it did, too.
    fn unused(&mut self, frame: u64) -> Option<E> {
        const A_WHILE: Duration = Duration::from_secs(10);
        let (last, when) = self.last?;
        // It may have been set up for nothing, if the user had picked another one by then.
        if frame - last <= SLOTS as u64 || when.elapsed() < A_WHILE || !self.settled(Duration::ZERO) || self.ready().is_none() {
            return None;
        }
        match std::mem::take(&mut self.state) {
            State::Settled(engine) => {
                self.last = None;
                engine.ok()
            }
            _ => None,
        }
    }
}

pub struct Upscaler {
    pub views: Views,
    fsr3: Slot<Fsr3>,
    sgsr2: Slot<Sgsr2>,
    steamling: Slot<Steamling>,
    lite: Slot<Fsr4<Lite>>,
    lite_npu: Slot<Fsr4<LiteNpu>>,
    /// The one that's at work.
    last: Option<Backend>,
    frame: u64,
    /// How long a frame waits for an upscaler that's being set up.
    patience: Duration,
    /// Lets go of upscalers that aren't used any more. The game doesn't wait for that.
    leaving: Option<JoinHandle<()>>,
    assets: PathBuf,
    gpu: Arc<Gpu>,
}

impl Drop for Upscaler {
    // the device is about to go
    fn drop(&mut self) {
        self.see_off();
        for backend in ALL {
            self.slot(backend).settled(Duration::MAX);
        }
    }
}

/// One frame, for whichever upscaler tries it.
struct Attempt<'a> {
    views: &'a mut Views,
    frame: u64,
    patience: Duration,
    assets: &'a Path,
    gpu: &'a Arc<Gpu>,
    commands: vk::CommandBuffer,
    job: &'a Job<'a>,
}

impl Attempt<'_> {
    fn with<E: Engine>(&mut self, slot: &mut Slot<E>) -> Result<Done, Not> {
        slot.start(self.gpu, self.assets);
        slot.settled(self.patience);
        // What it kept is from before others did some frames, or none did. Things have moved since.
        if slot.last.is_some_and(|(last, _)| last + 1 < self.frame) {
            slot.reset();
        }
        slot.last = Some((self.frame, Instant::now()));
        match &mut slot.state {
            State::Settled(Ok(engine)) => engine.upscale(self.views, self.commands, self.job).map_err(Not::Now),
            State::Settled(Err(why)) => Err(Not::Now(why.clone())),
            _ => Err(Not::Yet),
        }
    }
}

const ALL: [Backend; 5] = [Backend::Fsr3, Backend::Sgsr2, Backend::Steamling, Backend::Lite, Backend::LiteNpu];

impl Upscaler {
    pub fn new(gpu: Arc<Gpu>, assets: PathBuf, patience: Duration) -> Self {
        let (fsr3, sgsr2, steamling, lite, lite_npu) = Default::default();
        Self { views: Views::default(), fsr3, sgsr2, steamling, lite, lite_npu, last: None, frame: 0, patience, leaving: None, assets, gpu }
    }

    fn slot(&mut self, backend: Backend) -> &mut dyn AnySlot {
        match backend {
            Backend::Fsr3 => &mut self.fsr3,
            Backend::Sgsr2 => &mut self.sgsr2,
            Backend::Auto | Backend::Steamling => &mut self.steamling,
            Backend::Lite => &mut self.lite,
            Backend::LiteNpu => &mut self.lite_npu,
        }
    }

    /// The game is about to upscale, so the upscaler may as well get ready.
    pub fn prepare(&mut self, live: &Live) {
        if live.enabled {
            let (gpu, assets) = (self.gpu.clone(), self.assets.clone());
            self.slot(live.backend).start(&gpu, &assets);
        }
    }

    fn reset(&mut self) { ALL.into_iter().for_each(|b| self.slot(b).reset()) }

    fn see_off(&mut self) {
        if let Some(thread) = self.leaving.take() {
            let _ = thread.join();
        }
    }

    /// Gives back the memory of upscalers the user has switched away from, 50 to 80 MB each.
    /// The one on the NPU stays, because the NPU takes seconds to get ready.
    fn tidy(&mut self) {
        let frame = self.frame;
        let gone = (self.fsr3.unused(frame), self.sgsr2.unused(frame), self.steamling.unused(frame), self.lite.unused(frame));
        if matches!(gone, (None, None, None, None)) {
            return;
        }
        say!(INFO, "letting go of what isn't used any more");
        self.see_off();
        self.leaving = std::thread::Builder::new().name("neuralscale-bye".into()).spawn(move || drop(gone)).ok();
    }

    fn attempt(&mut self, backend: Backend, commands: vk::CommandBuffer, job: &Job) -> Result<Done, Not> {
        let Self { views, frame, patience, assets, gpu, .. } = self;
        let mut attempt = Attempt { views, frame: *frame, patience: *patience, assets, gpu, commands, job };
        match backend {
            Backend::Fsr3 => attempt.with(&mut self.fsr3),
            Backend::Sgsr2 => attempt.with(&mut self.sgsr2),
            Backend::Auto | Backend::Steamling => attempt.with(&mut self.steamling),
            Backend::Lite => attempt.with(&mut self.lite),
            Backend::LiteNpu => attempt.with(&mut self.lite_npu),
        }
    }

    pub fn run(&mut self, commands: vk::CommandBuffer, job: &Job, live: &Live) -> Outcome {
        self.frame += 1;
        self.tidy();
        if !live.enabled {
            self.stretch(commands, job);
            return Outcome { active: true, tag: "Off", reason: "bypass_off".into(), ..Default::default() };
        }
        let mut wanted = live.backend.or_automatic();
        match self.last {
            Some(last) if last != wanted => {
                self.prepare(live);
                let patience = self.patience;
                if self.slot(wanted).settled(patience) {
                    say!(INFO, "now using {}", wanted.tag());
                    self.last = Some(wanted);
                    self.reset();
                } else {
                    // the one before goes on until then
                    wanted = last;
                }
            }
            _ => self.last = Some(wanted),
        }
        let order: &[Backend] = match wanted {
            Backend::Fsr3 => &[Backend::Fsr3],
            // the closest there is without drawing
            Backend::Steamling | Backend::Auto => &[Backend::Steamling, Backend::Sgsr2, Backend::Fsr3],
            _ => &[wanted, Backend::Fsr3],
        };
        let mut why = None;
        for &backend in order {
            match self.attempt(backend, commands, job) {
                Ok(done) => {
                    let (npu, npu_us) = self.lite_npu.ready().filter(|_| backend == Backend::LiteNpu).and_then(Engine::npu).unwrap_or_default();
                    let tag = match (backend == wanted, backend) {
                        // until the NPU is ready, or when it won't work, the GPU does it all
                        (true, Backend::LiteNpu) if !npu => Backend::Lite.tag(),
                        (true, _) => wanted.tag(),
                        (_, Backend::Sgsr2) => "SGSR2-Adreno (fallback)",
                        _ if wanted == Backend::Sgsr2 => "FSR3.1-GPU (SGSR2 fallback)",
                        _ => "FSR3.1-GPU (fallback)",
                    };
                    return Outcome { active: true, tag, reason: why.unwrap_or(done.how), gpu_us: done.gpu_us, npu, npu_us, frames: done.frames };
                }
                // what kept the one that was asked for from working says the most
                Err(Not::Now(reason)) => why = why.or(Some(reason)),
                Err(Not::Yet) => {
                    why = why.or(Some("setting_up".into()));
                    break;
                }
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
        cmd.copy(from, job.from(), to, Use::COPY_TO.layout, job.place());
        cmd.change(from, Use::COPY_FROM, Use::game(from_layout));
        cmd.change(to, Use::COPY_TO, Use::game(to_layout));
    }
}
