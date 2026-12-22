//! The bag of named values a game and DLSS pass each other. It's a C++ object to the game, which
//! calls its functions through the table it starts with, so both have to look just like NVIDIA's.

use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;

pub type Status = u32;
pub const SUCCESS: Status = 1;
pub const FAIL: Status = 0xbad0_0000;
pub const UNSUPPORTED: Status = FAIL | 1;
pub const INVALID_PARAMETER: Status = FAIL | 5;

#[derive(Clone, Copy)]
enum Value {
    Whole(u64),
    Float(f32),
    Double(f64),
    Pointer(*mut c_void),
}

impl Value {
    fn whole(self) -> u64 {
        match self {
            Self::Whole(v) => v,
            Self::Float(v) => v as i64 as u64,
            Self::Double(v) => v as i64 as u64,
            Self::Pointer(v) => v as u64,
        }
    }

    fn double(self) -> f64 {
        match self {
            Self::Double(v) => v,
            Self::Float(v) => v.into(),
            v => v.whole() as i64 as f64,
        }
    }

    fn pointer(self) -> *mut c_void { self.whole() as *mut c_void }
}

#[repr(C)]
pub struct Params {
    table: &'static Table,
    /// Whether the game may delete it.
    pub owned: bool,
    values: Mutex<Vec<(Box<[u8]>, Value)>>,
}

unsafe impl Send for Params {}

/// Older games use numbers for the names, as `#` and one byte.
fn full_name(name: &[u8]) -> &[u8] {
    let [b'#', number] = name else { return name };
    match number {
        0x01 => b"SuperSampling.Available",
        0x0f => b"Scale",
        0x10 => b"Width",
        0x11 => b"Height",
        0x12 => b"OutWidth",
        0x13 => b"OutHeight",
        0x14 => b"Sharpness",
        0x1e => b"Color",
        0x22 => b"Output",
        0x25 => b"Reset",
        0x27 => b"MotionVectors",
        0x2a => b"Rect.W",
        0x2b => b"Rect.H",
        0x2c => b"MV.Scale.X",
        0x2d => b"MV.Scale.Y",
        0x30 => b"SizeInBytes",
        0x35 => b"CreationNodeMask",
        0x36 => b"VisibilityNodeMask",
        0x38 => b"MV.Offset.X",
        0x39 => b"MV.Offset.Y",
        0x3d => b"Depth",
        0x3e => b"DLSSOptimalSettingsCallback",
        0x3f => b"PerfQualityValue",
        0x40 => b"RTXValue",
        0x41 => b"DLSSMode",
        0x44 => b"Snippet.OptLevel",
        0x45 => b"Snippet.IsDevBranch",
        _ => name,
    }
}

impl Params {
    pub fn new(owned: bool) -> Self { Self { table: &TABLE, owned, values: Default::default() } }

    fn with<T>(&self, use_: impl FnOnce(&mut Vec<(Box<[u8]>, Value)>) -> T) -> T { use_(&mut self.values.lock().unwrap_or_else(|e| e.into_inner())) }

    fn set(&self, name: &[u8], value: Value) {
        let name = full_name(name);
        self.with(|all| match all.iter_mut().find(|(n, _)| n.eq_ignore_ascii_case(name)) {
            Some((_, v)) => *v = value,
            None => all.push((name.into(), value)),
        })
    }

    fn get(&self, name: &[u8]) -> Option<Value> {
        let name = full_name(name);
        self.with(|all| all.iter().find(|(n, _)| n.eq_ignore_ascii_case(name)).map(|(_, v)| *v))
    }

    pub fn set_whole(&self, name: &str, value: u32) { self.set(name.as_bytes(), Value::Whole(value.into())) }
    pub fn set_float(&self, name: &str, value: f32) { self.set(name.as_bytes(), Value::Float(value)) }
    pub fn set_double(&self, name: &str, value: f64) { self.set(name.as_bytes(), Value::Double(value)) }
    pub fn set_pointer(&self, name: &str, value: *mut c_void) { self.set(name.as_bytes(), Value::Pointer(value)) }

    pub fn whole(&self, name: &str) -> Option<u32> { self.get(name.as_bytes()).map(|v| v.whole() as u32) }
    pub fn float(&self, name: &str) -> Option<f32> { self.get(name.as_bytes()).map(|v| v.double() as f32) }
    /// The first of these the game has set to something.
    pub fn pointer(&self, names: &[&str]) -> Option<*mut c_void> { names.iter().find_map(|n| self.get(n.as_bytes()).map(Value::pointer).filter(|p| !p.is_null())) }
}

/// Makes the functions of the table. NVIDIA's DLL also has them under names of their own.
macro_rules! table {
    ($($set:ident $get:ident $field_set:ident $field_get:ident: $t:ty, $to:expr, $from:expr;)*) => {
        /// A C++ compiler puts functions that share a name in the opposite order of the header.
        #[repr(C)]
        struct Table {
            $($field_set: unsafe extern "system" fn(*const Params, *const c_char, $t),)*
            $($field_get: unsafe extern "system" fn(*const Params, *const c_char, *mut $t) -> Status,)*
            reset: unsafe extern "system" fn(*const Params),
        }

        static TABLE: Table = Table { $($field_set: $set,)* $($field_get: $get,)* reset };

        $(
            #[no_mangle]
            unsafe extern "system" fn $set(params: *const Params, name: *const c_char, value: $t) {
                if let (Some(params), false) = (params.as_ref(), name.is_null()) {
                    let to: fn($t) -> Value = $to;
                    params.set(CStr::from_ptr(name).to_bytes(), to(value));
                }
            }

            #[no_mangle]
            unsafe extern "system" fn $get(params: *const Params, name: *const c_char, out: *mut $t) -> Status {
                let (Some(params), false) = (params.as_ref(), name.is_null()) else { return INVALID_PARAMETER };
                let Some(value) = params.get(CStr::from_ptr(name).to_bytes()) else { return INVALID_PARAMETER };
                if !out.is_null() {
                    let from: fn(Value) -> $t = $from;
                    out.write(from(value));
                }
                SUCCESS
            }
        )*
    };
}

table! {
    NVSDK_NGX_Parameter_SetVoidPointer NVSDK_NGX_Parameter_GetVoidPointer set_pointer get_pointer: *mut c_void, Value::Pointer, Value::pointer;
    NVSDK_NGX_Parameter_SetD3d12Resource NVSDK_NGX_Parameter_GetD3d12Resource set_dx12 get_dx12: *mut c_void, Value::Pointer, Value::pointer;
    NVSDK_NGX_Parameter_SetD3d11Resource NVSDK_NGX_Parameter_GetD3d11Resource set_dx11 get_dx11: *mut c_void, Value::Pointer, Value::pointer;
    NVSDK_NGX_Parameter_SetI NVSDK_NGX_Parameter_GetI set_i32 get_i32: i32, |v| Value::Whole(v as i64 as u64), |v| v.whole() as i32;
    NVSDK_NGX_Parameter_SetUI NVSDK_NGX_Parameter_GetUI set_u32 get_u32: u32, |v| Value::Whole(v.into()), |v| v.whole() as u32;
    NVSDK_NGX_Parameter_SetD NVSDK_NGX_Parameter_GetD set_f64 get_f64: f64, Value::Double, Value::double;
    NVSDK_NGX_Parameter_SetF NVSDK_NGX_Parameter_GetF set_f32 get_f32: f32, Value::Float, |v| v.double() as f32;
    NVSDK_NGX_Parameter_SetULL NVSDK_NGX_Parameter_GetULL set_u64 get_u64: u64, Value::Whole, Value::whole;
}

unsafe extern "system" fn reset(params: *const Params) {
    if let Some(params) = params.as_ref() {
        params.with(Vec::clear);
    }
}

const _: () = assert!(size_of::<Table>() == 17 * size_of::<usize>() && std::mem::offset_of!(Params, table) == 0);
