//! The layer asks for this library by this name, once it's loaded.
fn main() { println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libcdsprpc.so.1") }
