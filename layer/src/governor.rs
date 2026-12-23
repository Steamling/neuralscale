//! The two small files Governor and the layer share: the settings Governor may change while the
//! game runs, and the status it shows. They're read and written on a thread of their own. The
//! game calls the layer from the thread that draws, and even a few hundred bytes can take as long
//! as a frame when the drive is busy.

use crate::settings::{self, Live};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

struct State {
    live: Live,
    /// The settings are due for another look.
    look: bool,
    /// What the status file should say next. Only the last word counts.
    status: Option<String>,
    ending: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> { self.state.lock().unwrap_or_else(|e| e.into_inner()) }

    fn change(&self, how: impl FnOnce(&mut State)) {
        how(&mut self.lock());
        self.changed.notify_one();
    }
}

pub struct Governor {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
    /// When the settings were last looked at, if there's a file with them.
    looked: Option<Instant>,
}

impl Governor {
    pub fn new() -> Self { Self::with(Live::new(), settings::var("CTRL_FILE").map(PathBuf::from), settings::var("STATUS_FILE").map(PathBuf::from)) }

    fn with(mut live: Live, settings: Option<PathBuf>, status: Option<PathBuf>) -> Self {
        // the first frame already goes by what's in it
        if let Some(file) = &settings {
            live.read_from(file);
        }
        let shared = Arc::new(Shared { state: Mutex::new(State { live, look: false, status: None, ending: false }), changed: Condvar::new() });
        let looked = settings.is_some().then(Instant::now);
        let thread = (settings.is_some() || status.is_some()).then(|| {
            let shared = shared.clone();
            std::thread::Builder::new().name("neuralscale-gov".into()).spawn(move || work(&shared, settings.as_deref(), status.as_deref())).ok()
        });
        Self { shared, thread: thread.flatten(), looked }
    }

    /// The settings as they were at most a tenth of a second ago.
    pub fn settings(&mut self) -> Live {
        let mut state = self.shared.lock();
        if self.looked.is_some_and(|t| t.elapsed() >= Duration::from_millis(100)) {
            self.looked = Some(Instant::now());
            state.look = true;
            self.shared.changed.notify_one();
        }
        state.live
    }

    pub fn show(&self, status: String) { self.shared.change(|s| s.status = Some(status)) }
}

impl Drop for Governor {
    fn drop(&mut self) {
        self.shared.change(|s| s.ending = true);
        // The layer may be unloaded right after this, and its code with it.
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn work(shared: &Shared, settings: Option<&Path>, status: Option<&Path>) {
    let mut state = shared.lock();
    loop {
        let (look, text) = (std::mem::take(&mut state.look), state.status.take());
        if !look && text.is_none() {
            if state.ending {
                return;
            }
            state = shared.changed.wait(state).unwrap_or_else(|e| e.into_inner());
            continue;
        }
        let mut live = state.live;
        drop(state);
        if let Some(file) = settings.filter(|_| look) {
            live.read_from(file);
        }
        if let (Some(file), Some(text)) = (status, text) {
            // written next to it and moved into place, so it's never read half finished
            let new = file.with_extension("tmp");
            let _ = std::fs::write(&new, text).and_then(|()| std::fs::rename(&new, file));
        }
        state = shared.lock();
        state.live = live;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::Backend;

    #[test]
    fn both_ways() {
        let folder = std::env::temp_dir().join(format!("neuralscale-gov-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let (settings, status) = (folder.join("ctrl.txt"), folder.join("status.txt"));
        std::fs::write(&settings, "backend=sgsr2\n").unwrap();
        let mut g = Governor::with(Live::new(), Some(settings.clone()), Some(status.clone()));
        // from the start
        assert_eq!(g.settings().backend, Backend::Sgsr2);
        std::fs::write(&settings, "backend=fsr3\n").unwrap();
        let since = Instant::now();
        while g.settings().backend != Backend::Fsr3 {
            assert!(since.elapsed() < Duration::from_secs(5));
            std::thread::sleep(Duration::from_millis(5));
        }
        // the last word gets written, even when the game ends right after it
        for i in 0..100 {
            g.show(format!("frames={i}\n"));
        }
        drop(g);
        assert_eq!(std::fs::read_to_string(&status).unwrap(), "frames=99\n");
        let _ = std::fs::remove_dir_all(folder);
    }

    #[test]
    fn without_files() {
        let mut g = Governor::with(Live::new(), None, None);
        g.show("nobody reads this".into());
        assert!(g.thread.is_none() && g.settings().enabled);
    }
}
