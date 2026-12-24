//! The library a game brought along itself, for what this one doesn't do. AMD puts frame generation
//! and its swapchain in the same file as the upscaler, and a game may need those to draw at all.
//!
//! Wine gives a game this library in place of its own, whatever the path, so the game's own can only
//! be loaded under another name. `NEURALSCALE_ORIGINALS` is a folder that has a copy under one. A
//! link won't do: Wine sees that it's the same file, and gives us this library again.

use crate::win;
use std::ffi::{c_void, CString};
use std::sync::{Mutex, OnceLock};

type Code = u32;
type Slot = *mut *mut c_void;
type Structs = *const c_void;

/// AMD's five functions, and which contexts are theirs.
pub struct Ffx {
    create: unsafe extern "system" fn(Slot, Structs, *const c_void) -> Code,
    destroy: unsafe extern "system" fn(Slot, *const c_void) -> Code,
    configure: unsafe extern "system" fn(Slot, Structs) -> Code,
    query: unsafe extern "system" fn(Slot, *mut c_void) -> Code,
    dispatch: unsafe extern "system" fn(Slot, Structs) -> Code,
    contexts: Mutex<Vec<usize>>,
}

static FFX: OnceLock<Option<Ffx>> = OnceLock::new();

/// The game's own FidelityFX library, if there is one, loaded the first time it's needed.
pub fn ffx() -> Option<&'static Ffx> {
    FFX.get_or_init(|| unsafe { load() }).as_ref()
}

/// Where the game's own copy of the library this code was loaded as is: a path as Windows has it.
fn path(folder: &str, loaded_as: &str) -> Option<String> {
    let file = loaded_as.rsplit(['\\', '/']).next()?;
    let name = file.strip_suffix(".dll").unwrap_or(file);
    let folder = folder.trim_end_matches('/').replace('/', "\\");
    // Wine has all of Linux's files on Z:
    (!folder.is_empty()).then(|| format!("Z:{folder}\\{name}_original.dll"))
}

unsafe fn load() -> Option<Ffx> {
    let folder = std::env::var("NEURALSCALE_ORIGINALS").ok()?;
    let library = CString::new(path(&folder, &win::module_of(ffx as *const c_void)?)?).ok()?;
    macro_rules! function {
        ($name:literal) => {{
            let f = win::function(&library, $name);
            if f.is_null() {
                return None;
            }
            std::mem::transmute(f)
        }};
    }
    // or it would go on calling itself
    if win::function(&library, c"ffxCreateContext") == crate::fsr4::ffxCreateContext as *const c_void {
        return None;
    }
    Some(Ffx {
        create: function!(c"ffxCreateContext"),
        destroy: function!(c"ffxDestroyContext"),
        configure: function!(c"ffxConfigure"),
        query: function!(c"ffxQuery"),
        dispatch: function!(c"ffxDispatch"),
        contexts: Mutex::default(),
    })
}

/// AMD's functions, if the context is one that they made.
pub unsafe fn owner(slot: Slot) -> Option<&'static Ffx> {
    let context = *slot.as_ref()? as usize;
    FFX.get()?.as_ref().filter(|f| context != 0 && f.contexts().contains(&context))
}

impl Ffx {
    fn contexts(&self) -> std::sync::MutexGuard<'_, Vec<usize>> { self.contexts.lock().unwrap_or_else(|e| e.into_inner()) }

    pub unsafe fn create(&self, out: Slot, about: Structs, memory: *const c_void) -> Code {
        let code = (self.create)(out, about, memory);
        if code == 0 && !(*out).is_null() {
            self.contexts().push(*out as usize);
        }
        code
    }

    pub unsafe fn destroy(&self, slot: Slot, memory: *const c_void) -> Code {
        let context = *slot as usize;
        self.contexts().retain(|c| *c != context);
        (self.destroy)(slot, memory)
    }

    pub unsafe fn configure(&self, slot: Slot, about: Structs) -> Code { (self.configure)(slot, about) }
    pub unsafe fn query(&self, slot: Slot, question: *mut c_void) -> Code { (self.query)(slot, question) }
    pub unsafe fn dispatch(&self, slot: Slot, work: Structs) -> Code { (self.dispatch)(slot, work) }
}
