//! The status file, which Governor reads to show what the upscaler is doing.

use neuralscale_proto::{quality, Frame};
use crate::settings::{var, Live};
use crate::upscaler::Outcome;
use std::path::PathBuf;
use std::time::{Duration, Instant, SystemTime};

fn api_name(api: u32) -> &'static str {
    use neuralscale_proto::api::*;
    match api {
        FSR4_VULKAN => "FSR 4 (Vulkan)",
        FSR4_DX12 => "FSR 4 (DX12)",
        DLSS_VULKAN => "DLSS (Vulkan)",
        DLSS_DX12 => "DLSS (DX12)",
        DLSS_DX11 => "DLSS (DX11)",
        XESS_VULKAN => "XeSS (Vulkan)",
        XESS_DX12 => "XeSS (DX12)",
        FSR3_VULKAN => "FSR 3 (Vulkan)",
        FSR3_DX12 => "FSR 3 (DX12)",
        FSR2_VULKAN => "FSR 2 (Vulkan)",
        FSR2_DX12 => "FSR 2 (DX12)",
        _ => "None",
    }
}

/// The game's quality setting, or what it amounts to if the game didn't say.
fn quality_name(frame: &Frame) -> &'static str {
    let ratio = frame.output_w as f32 / frame.render_w as f32;
    match frame.quality {
        quality::NATIVE => "Native AA (DLAA)",
        quality::QUALITY => "Quality",
        quality::BALANCED => "Balanced",
        quality::PERFORMANCE => "Performance",
        quality::ULTRA_PERFORMANCE => "Ultra Performance",
        quality::ULTRA_QUALITY => "Ultra Quality",
        _ if frame.render_w == 0 || frame.output_w == 0 => "Auto",
        _ if ratio < 1.15 => "Native AA (DLAA)",
        _ if ratio < 1.38 => "Ultra Quality",
        _ if ratio < 1.60 => "Quality",
        _ if ratio < 1.85 => "Balanced",
        _ if ratio < 2.45 => "Performance",
        _ => "Ultra Performance",
    }
}

pub struct Status {
    file: Option<PathBuf>,
    driver: String,
    written: Option<Instant>,
    last: Option<(Live, bool, u32, u32)>,
}

impl Status {
    pub fn new(driver: String) -> Self { Self { file: var("STATUS_FILE").map(PathBuf::from), driver, written: None, last: None } }

    /// Writes it four times a second, and right away when something changed.
    pub fn write(&mut self, live: &Live, frame: &Frame, done: &Outcome) {
        let Some(file) = &self.file else { return };
        let now = (*live, done.npu, frame.quality, frame.render_w);
        if self.last == Some(now) && self.written.is_some_and(|t| t.elapsed() < Duration::from_millis(250)) {
            return;
        }
        self.last = Some(now);
        self.written = Some(Instant::now());
        let ms = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |t| t.as_millis());
        let text = format!(
            "driver={}\nbackend={}\nbackend_tag={}\nsharpness={:.2}\nenabled={}\nactive={}\nnpu={}\nnpu_state={}\napi={}\nquality={}\nrender={}x{}\noutput={}x{}\ngpu_us={}\nhtp_us={}\ndispatches={}\nreason={}\nts_ms={}\n",
            self.driver, live.backend.name(), done.tag, live.sharpness, u8::from(live.enabled), u8::from(done.active), u8::from(done.npu), done.npu_state,
            api_name(frame.api), quality_name(frame), frame.render_w, frame.render_h, frame.output_w, frame.output_h, done.gpu_us, done.npu_us, done.frames, done.reason, ms,
        );
        // written next to it and moved into place, so it's never read half finished
        let new = file.with_extension("tmp");
        let _ = std::fs::write(&new, text).and_then(|()| std::fs::rename(&new, file));
    }
}
