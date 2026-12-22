//! Keeps Wine working next to Qualcomm's libraries. Wine pauses a game's threads with SIGUSR1, and
//! FastRPC takes that signal over for itself without asking. This puts Wine's handler back, and
//! passes on what's really meant for FastRPC.

use std::sync::atomic::{AtomicPtr, Ordering::{AcqRel, Acquire}};

type Action = libc::sigaction;

static WINE: AtomicPtr<Action> = AtomicPtr::new(std::ptr::null_mut());
static OTHER: AtomicPtr<Action> = AtomicPtr::new(std::ptr::null_mut());

fn current() -> Option<Action> {
    let mut now = std::mem::MaybeUninit::uninit();
    unsafe { (libc::sigaction(libc::SIGUSR1, std::ptr::null(), now.as_mut_ptr()) == 0).then(|| now.assume_init()) }
}

/// Remembers who has the signal, before any of Qualcomm's libraries do anything.
pub fn remember() {
    if let Some(now) = current().filter(|_| WINE.load(Acquire).is_null()) {
        WINE.store(Box::into_raw(Box::new(now)), std::sync::atomic::Ordering::Release);
    }
}

/// Gives it back if it was taken since. FastRPC may do that late, so this is called often.
pub fn restore() {
    let (Some(wine), Some(now)) = (unsafe { WINE.load(Acquire).as_ref() }, current()) else { return };
    if now.sa_sigaction == wine.sa_sigaction || now.sa_sigaction == handler as *const () as usize {
        return;
    }
    // the last one stays around, in case the signal is being handled right now
    OTHER.swap(Box::into_raw(Box::new(now)), AcqRel);
    let ours = Action { sa_sigaction: handler as *const () as usize, sa_flags: wine.sa_flags | libc::SA_SIGINFO, ..*wine };
    unsafe { libc::sigaction(libc::SIGUSR1, &ours, std::ptr::null_mut()) };
}

unsafe extern "C" fn handler(signal: i32, info: *mut libc::siginfo_t, context: *mut libc::c_void) {
    // FastRPC sends it from inside the game, and Wine from its server
    const SENT_TO_A_THREAD: i32 = -6;
    let from_here = (*info).si_code == SENT_TO_A_THREAD && (*info).si_pid() == libc::getpid();
    let Some(action) = (if from_here { &OTHER } else { &WINE }).load(Acquire).as_ref() else { return };
    match action.sa_sigaction {
        libc::SIG_DFL | libc::SIG_IGN => {}
        f if action.sa_flags & libc::SA_SIGINFO != 0 => std::mem::transmute::<usize, unsafe extern "C" fn(i32, *mut libc::siginfo_t, *mut libc::c_void)>(f)(signal, info, context),
        f => std::mem::transmute::<usize, unsafe extern "C" fn(i32)>(f)(signal),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering::SeqCst};

    static SEEN: [AtomicU32; 2] = [AtomicU32::new(0), AtomicU32::new(0)];
    unsafe extern "C" fn wine(_: i32, _: *mut libc::siginfo_t, _: *mut libc::c_void) { SEEN[0].fetch_add(1, SeqCst); }
    unsafe extern "C" fn rpc(_: i32) { SEEN[1].fetch_add(1, SeqCst); }

    fn take(f: usize, flags: i32) {
        let mut action: Action = unsafe { std::mem::zeroed() };
        (action.sa_sigaction, action.sa_flags) = (f, flags);
        unsafe { libc::sigaction(libc::SIGUSR1, &action, std::ptr::null_mut()) };
    }

    #[test]
    fn everyone_gets_their_own() {
        take(wine as *const () as usize, libc::SA_SIGINFO);
        remember();
        restore();
        take(rpc as *const () as usize, 0);
        restore();
        restore();
        let seen = || SEEN.each_ref().map(|s| s.load(SeqCst));
        unsafe { libc::pthread_kill(libc::pthread_self(), libc::SIGUSR1) };
        assert_eq!(seen(), [0, 1]);
        // as from another process: kill() has no thread in mind
        unsafe { libc::kill(libc::getpid(), libc::SIGUSR1) };
        while seen()[0] == 0 {
            std::thread::yield_now();
        }
        assert_eq!(seen(), [1, 1]);
    }
}
