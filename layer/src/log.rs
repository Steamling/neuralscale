//! Messages go to stderr, which Proton and Steam keep in the game's log. `NEURALSCALE_LOG` picks
//! how much: 0 = errors only, 1 = warnings too (the default), 2 = also what it's doing.

use std::sync::OnceLock;

pub const ERROR: i32 = 0;
pub const WARN: i32 = 1;
pub const INFO: i32 = 2;

pub fn enabled(level: i32) -> bool {
    static LEVEL: OnceLock<i32> = OnceLock::new();
    level <= *LEVEL.get_or_init(|| {
        std::env::var("NEURALSCALE_LOG").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(WARN)
    })
}

#[macro_export]
macro_rules! say {
    ($level:ident, $($arg:tt)*) => {
        if $crate::log::enabled($crate::log::$level) {
            eprintln!("neuralscale: {}", format_args!($($arg)*));
        }
    };
}
