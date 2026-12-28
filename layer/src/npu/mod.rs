//! Runs the middle of FSR 4.1 Lite on the Snapdragon's NPU, a processor made for such networks.
//! The GPU does the first and last pass, and hands over through memory both can use.
//!
//! Everything about the NPU happens on a thread of its own, since some of it takes seconds. It
//! needs Qualcomm's libraries, which whoever starts the game puts in `npu` in the assets folder:
//! `libQnnHtp.so` and the ones with it, what they need from the system in `host`, and
//! `ADSP_LIBRARY_PATH` set to where the NPU's own code is.

mod model;
mod qnn;
mod runtime;
mod signals;

use crate::gpu::Gpu;
use crate::inputs::Reason;
use crate::{say, settings};
use ash::vk;
use model::Model;
use runtime::{Memory, Network, Pace, Runtime};
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering::Acquire};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Two frames can be on their way, each with a place of its own in the memory.
pub const PLACES: usize = 2;
/// How big each is: the shaders' working memory, of which the network uses two parts.
pub const PLACE: usize = 25_030_656;
/// The network's input is at the start, and its output here.
const OUTPUT_AT: usize = 16_687_104;
/// How big they are.
pub const SIDE: usize = 8_342_464;

/// Where in the memory a place's input or output starts.
fn place(place: usize, output: bool) -> usize { place * PLACE + if output { OUTPUT_AT } else { 0 } }

/// A frame whose first pass the GPU has been told to do.
pub struct Job {
    pub place: usize,
    pub seq: u32,
    /// Becomes `seq` when the GPU has done it.
    pub mark: *const AtomicU32,
    /// What the GPU waits for before the last pass.
    pub event: vk::Event,
    /// The GPU's own memory for all places, if it can't use the NPU's.
    pub copy: Option<*mut u8>,
}

// Both pointers are to buffers that outlive the thread: see `Npu::drop`.
unsafe impl Send for Job {}

enum Stage {
    Starting,
    Ready { file: Option<i32> },
    Failed(Reason),
}

struct State {
    stage: Stage,
    /// The last frame that's done in each place.
    finished: [u32; PLACES],
    /// When the NPU started on the frame it's busy with.
    running: Option<Instant>,
    /// The newest frame there is, and when it came.
    newest: Option<(u32, Instant)>,
    /// How long the last one took.
    us: u32,
    /// The game is ending, or doesn't want the NPU any more.
    ending: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn new() -> Arc<Self> {
        let state = State { stage: Stage::Starting, finished: [0; PLACES], running: None, newest: None, us: 0, ending: false };
        Arc::new(Self { state: Mutex::new(state), changed: Condvar::new() })
    }

    fn lock(&self) -> MutexGuard<'_, State> { self.state.lock().unwrap_or_else(|e| e.into_inner()) }

    fn change(&self, how: impl FnOnce(&mut State)) {
        how(&mut self.lock());
        self.changed.notify_all();
    }
}

pub struct Npu {
    jobs: Option<Sender<Job>>,
    worker: Option<std::thread::JoinHandle<()>>,
    shared: Arc<Shared>,
}

/// What's known about the NPU so far.
pub enum Status {
    Starting,
    /// With its memory as a dma-buf, if it works in that itself.
    Ready(Option<i32>),
    Failed(Reason),
}

impl Npu {
    pub fn start(gpu: &Arc<Gpu>, assets: &Path) -> Result<Self, Reason> {
        let shared = Shared::new();
        let (jobs, work) = channel();
        let (gpu, assets, for_worker) = (gpu.clone(), assets.to_owned(), shared.clone());
        let worker = std::thread::Builder::new().name("neuralscale-npu".into()).spawn(move || Worker::run(&gpu, &assets, &for_worker, &work)).map_err(|_| "npu_thread")?;
        Ok(Self { jobs: Some(jobs), worker: Some(worker), shared })
    }

    pub fn status(&self) -> Status {
        match &self.shared.lock().stage {
            Stage::Starting => Status::Starting,
            Stage::Ready { file } => Status::Ready(*file),
            Stage::Failed(why) => Status::Failed(why.clone()),
        }
    }

    pub fn us(&self) -> u32 { self.shared.lock().us }

    pub fn give(&self, job: Job) {
        if let Some(jobs) = &self.jobs {
            self.shared.change(|s| s.newest = Some((job.seq, Instant::now())));
            let _ = jobs.send(job);
        }
    }

    /// Waits until a place is free again, where frame `seq` was. False if the NPU is stuck: it
    /// takes a frame about 10 ms.
    pub fn wait(&self, place: usize, seq: u32) -> bool {
        let mut state = self.shared.lock();
        while state.finished[place] != seq {
            if state.running.is_some_and(|since| since.elapsed() > settings::fixed().npu_wait) {
                return false;
            }
            state = match self.shared.changed.wait_timeout(state, Duration::from_millis(20)) {
                Ok((state, _)) => state,
                Err(_) => return false,
            };
        }
        true
    }

    /// Leaves the thread to itself, when it no longer answers.
    pub fn abandon(&mut self) {
        self.jobs = None;
        self.worker = None;
        self.shared.change(|s| {
            s.stage = Stage::Failed("npu_stuck".into());
            s.ending = true;
        });
    }
}

impl Drop for Npu {
    fn drop(&mut self) {
        // it does what it has left, and then ends
        self.shared.lock().ending = true;
        self.jobs = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// The NPU slows down when there was nothing to do for this long.
const PAUSED: Duration = Duration::from_millis(500);

struct Worker {
    npu: Runtime,
    network: Option<Network>,
    memory: Memory,
    gear: Gear,
}

impl Worker {
    fn run(gpu: &Gpu, assets: &Path, shared: &Shared, jobs: &Receiver<Job>) {
        let started = Instant::now();
        let mut worker = match Self::start(assets, shared) {
            Ok(worker) => worker,
            Err(why) => {
                say!(WARN, "FSR 4.1 Lite stays on the GPU: {why}");
                return shared.change(|s| s.stage = Stage::Failed(why));
            }
        };
        say!(INFO, "the NPU is ready after {:.1} s", started.elapsed().as_secs_f32());
        let file = worker.memory.file.filter(|_| worker.network.as_ref().is_some_and(|n| n.shares));
        shared.change(|s| s.stage = Stage::Ready { file });
        loop {
            let job = match jobs.recv_timeout(PAUSED) {
                Err(RecvTimeoutError::Timeout) => {
                    worker.npu.set_pace(Pace::Rest);
                    jobs.recv().ok()
                }
                job => job.ok(),
            };
            let Some(job) = job else { return };
            let us = worker.frame(&job, shared);
            // the GPU is waiting for this, whatever happened
            let _ = unsafe { gpu.dev.set_event(job.event) };
            shared.change(|s| {
                s.finished[job.place] = job.seq;
                s.running = None;
                match us {
                    Ok(us) => s.us = us.unwrap_or(s.us),
                    Err(why) => {
                        say!(WARN, "the NPU failed, so FSR 4.1 Lite goes on on the GPU: {why}");
                        s.stage = Stage::Failed(why);
                    }
                }
            });
        }
    }

    fn start(assets: &Path, shared: &Shared) -> Result<Self, Reason> {
        let folder = assets.join("npu");
        let npu = Runtime::start(&folder, || shared.lock().ending)?;
        let memory = Memory::new(PLACES * PLACE);
        // one that works in signed bytes all the way, and one that converts them for the NPU
        let load = |name: &str| load(&npu, &memory, &assets.join("fsr412_lite").join(name).with_extension("wpack"), &folder.join("saved").join(name).with_extension("bin"));
        let network = load("fsr412_lite_zc_s8").or_else(|why| {
            say!(WARN, "the NPU won't run the first version of the network: {why}");
            load("fsr412_lite_zc_i8")
        })?;
        Ok(Self { npu, network: Some(network), memory, gear: Gear::new() })
    }

    /// Does one frame. Gives back how long the NPU took, or None if there was nothing to do.
    fn frame(&mut self, job: &Job, shared: &Shared) -> Result<Option<u32>, Reason> {
        self.npu.set_pace(self.gear.now);
        if !self.reached(job, shared) {
            return Ok(None);
        }
        let part = |at: *mut u8, output| unsafe { at.add(place(job.place, output)) };
        if let Some(gpu) = job.copy {
            self.memory.copying(true, || unsafe { std::ptr::copy_nonoverlapping(part(gpu, false), part(self.memory.at, false), SIDE) });
        }
        let started = Instant::now();
        shared.change(|s| s.running = Some(started));
        self.npu.run(self.network.as_mut().ok_or("npu_no_network")?, job.place)?;
        let took = started.elapsed();
        if let Some(gpu) = job.copy {
            self.memory.copying(false, || unsafe { std::ptr::copy_nonoverlapping(part(self.memory.at, true), part(gpu, true), SIDE) });
        }
        self.gear.shift(took.as_secs_f32() * 1000.0);
        Ok(Some(took.as_micros() as u32))
    }

    /// Waits for the GPU's first pass. It never comes if the game threw the frame away, but it can
    /// also take long: a game that has to wait for its drive in the middle of a frame sends the frame
    /// off when it has what it wanted. Nothing waits for the NPU until there's a frame after this
    /// one, so only then the time counts.
    fn reached(&mut self, job: &Job, shared: &Shared) -> bool {
        let since = Instant::now();
        let mut resting = false;
        // The GPU counts up, and the numbers may wrap around.
        while (unsafe { &*job.mark }.load(Acquire).wrapping_sub(job.seq) as i32) < 0 {
            {
                let state = shared.lock();
                let late = state.newest.is_some_and(|(seq, when)| seq != job.seq && when.elapsed() > settings::fixed().npu_wait);
                if state.ending || late {
                    return false;
                }
            }
            let waited = since.elapsed();
            if waited > PAUSED && !resting {
                self.npu.set_pace(Pace::Rest);
                resting = true;
            }
            // a whole millisecond first, then often while it's due, and less often the longer it isn't
            std::thread::sleep(match waited.as_millis() {
                0 => Duration::from_millis(1),
                1..500 => Duration::from_micros(250),
                500..2000 => Duration::from_millis(5),
                _ => Duration::from_millis(20),
            });
        }
        if resting {
            self.npu.set_pace(self.gear.now);
        }
        true
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        if let Some(network) = self.network.take() {
            self.npu.unload(network);
        }
    }
}

/// Loads the network, from what was saved the last time if that still works.
fn load(npu: &Runtime, memory: &Memory, file: &Path, saved: &Path) -> Result<Network, Reason> {
    if let Some(network) = std::fs::read(saved).ok().and_then(|bytes| unsafe { npu.load(&bytes, memory) }.ok()) {
        return Ok(network);
    }
    let model = std::fs::read(file).ok().and_then(|f| Model::read(&f)).ok_or("npu_no_network")?;
    say!(INFO, "preparing the NPU, which takes a while the first time");
    let bytes = unsafe { model.build(npu, c"fsr4_lite") }?;
    let network = unsafe { npu.load(&bytes, memory) }?;
    // not being able to save it only costs time
    let new = saved.with_extension("new");
    let _ = saved.parent().map_or(Ok(()), std::fs::create_dir_all).and_then(|()| std::fs::write(&new, &bytes)).and_then(|()| std::fs::rename(&new, saved));
    Ok(network)
}

/// Finds the slowest pace that still keeps up with the game, to save power.
struct Gear {
    now: Pace,
    /// Set by the user, so it stays.
    fixed: bool,
    npu_ms: f32,
    frame_ms: f32,
    last: Option<Instant>,
    /// How many frames in a row it was short of time, and how many it had plenty.
    short: u32,
    plenty: u32,
}

impl Gear {
    const GEARS: [Pace; 3] = [Pace::Slow, Pace::Medium, Pace::Fast];

    fn new() -> Self {
        let fixed = match settings::var("POWER").as_deref() {
            Some("turbo") => Some(Pace::Turbo),
            Some("burst") => Some(Pace::Burst),
            _ => None,
        };
        Self { now: fixed.unwrap_or(Self::GEARS[0]), fixed: fixed.is_some(), npu_ms: 0.0, frame_ms: 16.7, last: None, short: 0, plenty: 0 }
    }

    fn shift(&mut self, npu_ms: f32) {
        let now = Instant::now();
        let since = self.last.replace(now).map(|last| (now - last).as_secs_f32() * 1000.0);
        self.after(npu_ms, since);
    }

    fn after(&mut self, npu_ms: f32, frame_ms: Option<f32>) {
        // a longer gap is a loading screen
        if let Some(ms) = frame_ms.filter(|ms| (4.0..=250.0).contains(ms)) {
            self.frame_ms += 0.15 * (ms - self.frame_ms);
        }
        self.npu_ms += if self.npu_ms == 0.0 { npu_ms } else { 0.2 * (npu_ms - self.npu_ms) };
        let share = self.npu_ms / self.frame_ms;
        self.short = if share > 0.68 { self.short + 1 } else { 0 };
        self.plenty = if share < 0.42 { self.plenty + 1 } else { 0 };
        let gear = Self::GEARS.iter().position(|g| *g == self.now).filter(|_| !self.fixed);
        let Some(gear) = gear else { return };
        // up at once, down only when it's sure
        let next = match (self.short, self.plenty) {
            (10.., _) => gear + 1,
            (_, 60..) if gear > 0 => gear - 1,
            _ => return,
        };
        (self.short, self.plenty) = (0, 0);
        self.now = Self::GEARS[next.min(Self::GEARS.len() - 1)];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notices_a_stuck_npu() {
        let npu = Npu { jobs: None, worker: None, shared: Shared::new() };
        npu.shared.change(|s| s.finished = [2, 1]);
        assert!(npu.wait(0, 2));
        npu.shared.change(|s| s.running = Instant::now().checked_sub(Duration::from_secs(1)));
        assert!(!npu.wait(1, 3));
    }

    #[test]
    fn shifts() {
        let mut g = Gear::new();
        let mut play = |npu_ms, frames| {
            (0..frames).for_each(|_| g.after(npu_ms, Some(16.7)));
            g.now
        };
        assert_eq!(play(8.0, 100), Pace::Slow);
        assert_eq!(play(14.0, 20), Pace::Medium);
        assert_eq!(play(14.0, 300), Pace::Fast);
        assert_eq!(play(4.0, 30), Pace::Fast);
        assert_eq!(play(4.0, 200), Pace::Slow);
    }
}
