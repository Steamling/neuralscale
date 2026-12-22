//! What the user picked. steamling-game-launch passes it in `NEURALSCALE...` variables, the same
//! ones that work as launch options, and Governor can change some of it while the game runs
//! through a small control file.

use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Auto,
    Fsr3,
    Sgsr2,
    Lite,
    LiteNpu,
    Full,
}

use Backend::*;

/// Every backend by the name it has in the settings, and the name the status file and
/// Governor show.
const BACKENDS: [(Backend, &str, &str); 6] = [
    (Auto, "auto", "Auto"),
    (Fsr3, "fsr3", "FSR3.1-GPU"),
    (Sgsr2, "sgsr2", "SGSR2-Adreno"),
    (Lite, "fsr4_1_lite_gpu", "FSR4.1-Lite-GPU"),
    (LiteNpu, "fsr4_1_lite_npu", "FSR4.1-Lite-NPU"),
    (Full, "fsr4_1_full_gpu", "FSR4.1-Full-GPU"),
];

impl Backend {
    fn parse(name: &str) -> Self { BACKENDS.iter().find(|b| b.1 == name.trim()).map_or(Auto, |b| b.0) }
    fn row(self) -> &'static (Backend, &'static str, &'static str) { BACKENDS.iter().find(|b| b.0 == self).unwrap_or(&BACKENDS[0]) }
    pub fn name(self) -> &'static str { self.row().1 }
    pub fn tag(self) -> &'static str { self.row().2 }
}

/// A `NEURALSCALE_...` variable, if it's set to anything.
pub fn var(name: &str) -> Option<String> { std::env::var(format!("NEURALSCALE_{name}")).ok().filter(|v| !v.is_empty()) }

pub fn on(name: &str) -> bool { var(name).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) }

/// The settings that hold for as long as the game runs.
pub struct Fixed {
    pub assets: PathBuf,
    /// The game's colors aren't linear HDR, whatever it says.
    pub not_hdr: bool,
    pub auto_exposure: bool,
    pub no_display_mv: bool,
    /// How long the NPU waits for the GPU's part of a frame, and the other way around. The driver
    /// resets a GPU that gets nothing done for half a second, so this has to be a lot shorter,
    /// except to test on a slow computer.
    pub npu_wait: Duration,
}

pub fn fixed() -> &'static Fixed {
    static FIXED: OnceLock<Fixed> = OnceLock::new();
    FIXED.get_or_init(|| Fixed {
        assets: var("DIR").unwrap_or_else(|| option_env!("NEURALSCALE_DATADIR").unwrap_or("/usr/share/neuralscale").into()).into(),
        not_hdr: var("COLOR").is_some_and(|c| c == "srgb" || c == "pq"),
        auto_exposure: on("AUTO_EXPOSURE"),
        no_display_mv: on("NO_DISPLAY_MV"),
        npu_wait: Duration::from_millis(var("NPU_WAIT_MS").and_then(|v| v.parse().ok()).unwrap_or(250)),
    })
}

/// The settings that can change under way.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Live {
    pub enabled: bool,
    pub backend: Backend,
    /// 0 to 1.
    pub sharpness: f32,
}

impl Live {
    fn read(&mut self, text: &str) {
        for (key, value) in text.lines().filter_map(|l| l.split_once('=')) {
            match key {
                "enabled" => self.enabled = !matches!(value.trim(), "0" | "off" | "false"),
                "backend" => self.backend = Backend::parse(value),
                "sharpness" => self.sharpness = value.trim().parse().unwrap_or(0.0f32).clamp(0.0, 1.0),
                _ => {}
            }
        }
    }
}

/// Keeps `Live` up to date with the control file.
pub struct Control {
    live: Live,
    file: Option<PathBuf>,
    checked: Option<Instant>,
}

impl Control {
    pub fn new() -> Self {
        let backend = std::env::var("NEURALSCALE").map_or(Auto, |b| Backend::parse(&b));
        let sharpness = var("SHARPNESS").and_then(|s| s.trim().parse::<f32>().ok()).map_or(0.55, |s| (s / 100.0).clamp(0.0, 1.0));
        Self { live: Live { enabled: true, backend, sharpness }, file: var("CTRL_FILE").map(PathBuf::from), checked: None }
    }

    /// Reads the file at most ten times a second.
    pub fn now(&mut self) -> Live {
        if let Some(file) = &self.file {
            if self.checked.is_none_or(|t| t.elapsed() >= Duration::from_millis(100)) {
                self.checked = Some(Instant::now());
                if let Ok(text) = std::fs::read_to_string(file) {
                    self.live.read(&text);
                }
            }
        }
        self.live
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_file() {
        let mut live = Live { enabled: true, backend: Auto, sharpness: 0.55 };
        live.read("enabled=1\nbackend=fsr4_1_full_gpu\nsharpness=0.25\nsource=launch-options\n");
        assert_eq!(live, Live { enabled: true, backend: Full, sharpness: 0.25 });
        live.read("enabled=0\nsharpness=7\n");
        assert_eq!(live, Live { enabled: false, backend: Full, sharpness: 1.0 });
        live.read("backend=something new\nnonsense");
        assert_eq!(live.backend, Auto);
    }

    #[test]
    fn mailbox_word() {
    }
}
