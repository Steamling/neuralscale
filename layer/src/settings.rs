//! What the user picked. steamling-game-launch passes it in `NEURALSCALE...` variables, the same
//! ones that work as launch options, and Governor can change some of it while the game runs
//! through a small control file (`governor`).

use crate::spoof::Memory;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Auto,
    Fsr3,
    Sgsr2,
    Steamling,
    Lite,
    LiteNpu,
}

use Backend::*;

/// Every backend by the name it has in the settings, and the name the status file and
/// Governor show.
const BACKENDS: [(Backend, &str, &str); 6] = [
    (Auto, "auto", "Auto"),
    (Fsr3, "fsr3", "FSR3.1-GPU"),
    (Sgsr2, "sgsr2", "SGSR2-Adreno"),
    (Steamling, "steamling", "Steamling-Upscaler"),
    (Lite, "fsr4_1_lite_gpu", "FSR4.1-Lite-GPU"),
    (LiteNpu, "fsr4_1_lite_npu", "FSR4.1-Lite-NPU"),
];

impl Backend {
    fn parse(name: &str) -> Self { BACKENDS.iter().find(|b| b.1 == name.trim()).map_or(Auto, |b| b.0) }
    fn row(self) -> &'static (Backend, &'static str, &'static str) { BACKENDS.iter().find(|b| b.0 == self).unwrap_or(&BACKENDS[0]) }
    pub fn name(self) -> &'static str { self.row().1 }
    pub fn tag(self) -> &'static str { self.row().2 }
    /// Automatic is our own: it comes closest to the ideal picture and costs least.
    pub fn or_automatic(self) -> Self { if self == Auto { Steamling } else { self } }
}

/// A `NEURALSCALE_...` variable, if it's set to anything.
pub fn var(name: &str) -> Option<String> { std::env::var(format!("NEURALSCALE_{name}")).ok().filter(|v| !v.is_empty()) }

pub fn on(name: &str) -> bool { var(name).is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true")) }

fn millis(name: &str, usual: u64) -> Duration { Duration::from_millis(var(name).and_then(|v| v.parse().ok()).unwrap_or(usual)) }

/// How much coarser the textures get. On a handheld they're what takes the most memory traffic, and
/// next to nothing of a game's finest ones can be seen in a picture this small.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Textures {
    /// How many steps smaller, on top of what the game asks for.
    pub smaller: f32,
    /// How many times a slanted surface may be looked at for one pixel.
    pub looks: f32,
}

impl Textures {
    fn parse(level: &str) -> Option<Self> {
        match level.trim() {
            "low" => Some(Self { smaller: 0.5, looks: 4.0 }),
            "lowest" => Some(Self { smaller: 1.0, looks: 1.0 }),
            _ => None,
        }
    }
}

/// The settings that hold for as long as the game runs.
pub struct Fixed {
    /// Off, the layer leaves everything about the game alone but its textures.
    pub upscales: bool,
    pub textures: Option<Textures>,
    pub assets: PathBuf,
    /// The game's colors aren't linear HDR, whatever it says.
    pub not_hdr: bool,
    pub auto_exposure: bool,
    pub no_display_mv: bool,
    /// The game gets to see the graphics card there is, not an RTX card.
    pub own_card: bool,
    pub memory: Memory,
    /// How long the NPU waits for the GPU's part of a frame, and the other way around. The driver
    /// resets a GPU that gets nothing done for half a second, so this has to be a lot shorter,
    /// except to test on a slow computer.
    pub npu_wait: Duration,
    /// How long a frame waits for an upscaler that's still being set up. A game shouldn't, but a
    /// test wants the same pictures every time.
    pub patience: Duration,
}

pub fn fixed() -> &'static Fixed {
    static FIXED: OnceLock<Fixed> = OnceLock::new();
    FIXED.get_or_init(|| {
        let upscales = std::env::var("NEURALSCALE").map_or(true, |b| !b.trim().eq_ignore_ascii_case("off"));
        let own_card = on("OWN_CARD") || !upscales;
        Fixed {
            upscales,
            textures: var("TEXTURES").and_then(|t| Textures::parse(&t)),
            assets: var("DIR").unwrap_or_else(|| option_env!("NEURALSCALE_DATADIR").unwrap_or("/usr/share/neuralscale").into()).into(),
            not_hdr: var("COLOR").is_some_and(|c| c == "srgb" || c == "pq"),
            auto_exposure: on("AUTO_EXPOSURE"),
            no_display_mv: on("NO_DISPLAY_MV"),
            own_card,
            memory: Memory::wanted(own_card),
            npu_wait: millis("NPU_WAIT_MS", 250),
            patience: millis("SET_UP_WAIT_MS", 0),
        }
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
    /// What the game was started with.
    pub fn new() -> Self {
        let backend = std::env::var("NEURALSCALE").map_or(Auto, |b| Backend::parse(&b));
        let sharpness = var("SHARPNESS").and_then(|s| s.trim().parse::<f32>().ok()).map_or(0.55, |s| (s / 100.0).clamp(0.0, 1.0));
        Self { enabled: true, backend, sharpness }
    }

    /// Takes over what a control file says, if it's there.
    pub fn read_from(&mut self, file: &Path) {
        if let Ok(text) = std::fs::read_to_string(file) {
            self.read(&text);
        }
    }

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_file() {
        let mut live = Live { enabled: true, backend: Auto, sharpness: 0.55 };
        live.read("enabled=1\nbackend=fsr4_1_lite_gpu\nsharpness=0.25\nsource=launch-options\n");
        assert_eq!(live, Live { enabled: true, backend: Lite, sharpness: 0.25 });
        live.read("enabled=0\nsharpness=7\n");
        assert_eq!(live, Live { enabled: false, backend: Lite, sharpness: 1.0 });
        live.read("backend=something new\nnonsense");
        assert_eq!(live.backend, Auto);
    }
}
