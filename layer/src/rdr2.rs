//! Red Dead Redemption 2 has its own check for an NVIDIA card, which the RTX name doesn't satisfy.
//! With NEURALSCALE_RDR2=1, the two places in the running game that ask are changed to say yes, so
//! its settings offer DLSS. The game's files aren't touched. It's off by default, since versions
//! with Arxan's tamper protection don't stand for it.

use crate::{say, settings};
use std::sync::Once;

/// `cmp byte ptr [rax+1CD9h], 2`, and what's around it in each place.
const DLSS: ([u8; 15], usize) = ([0x48, 0x85, 0xc0, 0x74, 0x0a, 0x80, 0xb8, 0xd9, 0x1c, 0x00, 0x00, 0x02, 0x0f, 0x94, 0xc3], 5);
const MENU: ([u8; 18], usize) = ([0x33, 0xc0, 0x80, 0xb8, 0xd9, 0x1c, 0x00, 0x00, 0x02, 0x0f, 0x94, 0xc0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3], 2);
/// `cmp al, al`, which is always equal, and nothing after it.
const ALWAYS: [u8; 7] = [0x38, 0xc0, 0x90, 0x90, 0x90, 0x90, 0x90];

/// One line of /proc/self/maps.
struct Region<'a> {
    start: usize,
    end: usize,
    flags: &'a [u8],
    path: &'a str,
}

fn region(line: &str) -> Option<Region<'_>> {
    let mut parts = line.splitn(6, ' ');
    let (start, end) = parts.next()?.split_once('-')?;
    let flags = parts.next()?.as_bytes();
    let number = |s| usize::from_str_radix(s, 16).ok();
    Some(Region { start: number(start)?, end: number(end)?, flags, path: parts.nth(3).unwrap_or("").trim() })
}

impl Region<'_> {
    /// Wine loads the program from its file or into memory of its own. Either way it's private,
    /// readable and tens of megabytes.
    fn could_be_the_game(&self) -> bool {
        const MB: usize = 1 << 20;
        let path = self.path.to_ascii_lowercase();
        self.flags.first() == Some(&b'r') && self.flags.get(3) == Some(&b'p') && (8 * MB..=256 * MB).contains(&(self.end - self.start)) && (path.ends_with("rdr2.exe") || path.is_empty() && self.start >= 0x1000_0000)
    }

    fn protection(&self) -> i32 {
        let on = |i: usize, c: u8, p: i32| if self.flags.get(i) == Some(&c) { p } else { 0 };
        libc::PROT_READ | on(1, b'w', libc::PROT_WRITE) | on(2, b'x', libc::PROT_EXEC)
    }

    unsafe fn patch(&self, (pattern, at): (&[u8], usize)) -> bool {
        let code = std::slice::from_raw_parts(self.start as *const u8, self.end - self.start);
        let Some(found) = code.windows(pattern.len()).position(|w| w == pattern) else { return false };
        let place = (self.start + found + at) as *mut u8;
        let page = libc::sysconf(libc::_SC_PAGESIZE) as usize;
        let first = place as usize & !(page - 1);
        let length = (place as usize + ALWAYS.len()).next_multiple_of(page) - first;
        if libc::mprotect(first as *mut _, length, self.protection() | libc::PROT_WRITE) != 0 {
            return false;
        }
        std::ptr::copy_nonoverlapping(ALWAYS.as_ptr(), place, ALWAYS.len());
        libc::mprotect(first as *mut _, length, self.protection());
        true
    }
}

pub fn unlock() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let is_rdr2 = || std::fs::read("/proc/self/cmdline").is_ok_and(|c| c.to_ascii_lowercase().windows(8).any(|w| w == b"rdr2.exe"));
        if !settings::on("RDR2") || !is_rdr2() {
            return;
        }
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        let (mut dlss, mut menu) = (false, false);
        for r in maps.lines().filter_map(region).filter(Region::could_be_the_game) {
            // Safe as long as the game doesn't unmap itself while it starts.
            unsafe {
                dlss = dlss || r.patch((&DLSS.0, DLSS.1));
                menu = menu || r.patch((&MENU.0, MENU.1));
            }
        }
        if dlss && menu {
            say!(INFO, "Red Dead Redemption 2: pick NVIDIA DLSS in its graphics settings");
        } else {
            say!(WARN, "Red Dead Redemption 2: this version can't be unlocked for DLSS");
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_maps() {
        let r = region("140001000-145001000 r-xp 00001000 08:02 1234      /home/deck/Games/RDR2.exe").unwrap();
        assert_eq!((r.start, r.end, r.path), (0x1_4000_1000, 0x1_4500_1000, "/home/deck/Games/RDR2.exe"));
        assert!(r.could_be_the_game() && r.protection() == libc::PROT_READ | libc::PROT_EXEC);
        assert!(!region("7f0000000000-7f0004000000 rw-s 00000000 00:01 5  /dev/shm/x").unwrap().could_be_the_game());
        assert!(!region("140001000-140002000 r-xp 00001000 08:02 1234 /x/RDR2.exe").unwrap().could_be_the_game());
        assert!(region("140001000-145001000 r--p 00000000 00:00 0").unwrap().could_be_the_game());
    }

    #[test]
    fn patches() {
        let mut code = vec![0u8; 3 << 12];
        code[5000..5015].copy_from_slice(&DLSS.0);
        let start = code.as_ptr() as usize;
        let r = Region { start, end: start + code.len(), flags: b"rw-p", path: "" };
        assert!(unsafe { r.patch((&DLSS.0, DLSS.1)) });
        assert!(!unsafe { r.patch((&MENU.0, MENU.1)) });
        assert_eq!(code[5000..5015], [0x48, 0x85, 0xc0, 0x74, 0x0a, 0x38, 0xc0, 0x90, 0x90, 0x90, 0x90, 0x90, 0x0f, 0x94, 0xc3]);
    }
}
