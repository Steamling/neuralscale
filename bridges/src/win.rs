//! The few Windows functions this needs.

use std::ffi::{c_char, c_void, CStr};

pub type Module = *mut c_void;

#[link(name = "kernel32")]
extern "system" {
    fn GetModuleHandleA(name: *const c_char) -> Module;
    fn LoadLibraryA(name: *const c_char) -> Module;
    fn GetProcAddress(module: Module, name: *const c_char) -> *const c_void;
    fn GetModuleHandleExA(flags: u32, address: *const c_void, module: *mut Module) -> i32;
    fn GetModuleFileNameA(module: Module, name: *mut u8, size: u32) -> u32;
}

/// A function of a library, which is loaded if it wasn't.
pub fn function(library: &CStr, name: &CStr) -> *const c_void {
    unsafe {
        let mut module = GetModuleHandleA(library.as_ptr());
        if module.is_null() {
            module = LoadLibraryA(library.as_ptr());
        }
        if module.is_null() { std::ptr::null() } else { GetProcAddress(module, name.as_ptr()) }
    }
}

/// The path of the module some code is in, in lower case.
pub fn module_of(code: *const c_void) -> Option<String> {
    const FROM_ADDRESS: u32 = 4;
    const LEAVE_COUNT: u32 = 2;
    let mut module = std::ptr::null_mut();
    let mut name = [0u8; 260];
    let length = unsafe {
        if code.is_null() || GetModuleHandleExA(FROM_ADDRESS | LEAVE_COUNT, code, &mut module) == 0 {
            return None;
        }
        GetModuleFileNameA(module, name.as_mut_ptr(), name.len() as u32)
    };
    Some(String::from_utf8_lossy(&name[..length as usize]).to_lowercase())
}
