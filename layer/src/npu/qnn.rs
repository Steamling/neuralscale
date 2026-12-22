//! The part of Qualcomm's AI runtime (QNN 2) that's needed to run one network on the NPU, as its
//! libraries expect it in memory. The libraries are Qualcomm's and can't be shipped, so all of
//! this is looked up when the game runs.

use std::ffi::{c_char, c_void};

pub type Code = u64;
pub const OK: Code = 0;
pub type Handle = *mut c_void;
/// A function that isn't used here.
type Other = *const c_void;

// ---- tensors

/// How bytes stand for numbers: each is `(byte + offset) * scale`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Quantize {
    /// 1 if there's a scale at all.
    pub defined: u32,
    pub kind: u32,
    pub scale: f32,
    pub offset: i32,
    pub more: [u64; 3],
}

impl Quantize {
    const UNDEFINED: u32 = 0x7fff_ffff;
    pub const NONE: Self = Self { defined: Self::UNDEFINED, kind: Self::UNDEFINED, scale: 0.0, offset: 0, more: [0; 3] };
    pub fn by(scale: f32, offset: i32) -> Self { Self { defined: 1, kind: 0, scale, offset, more: [0; 3] } }
}

/// `Tensor::role`
pub mod role {
    pub const INPUT: u32 = 0;
    pub const OUTPUT: u32 = 1;
    pub const INSIDE: u32 = 3;
    pub const FIXED: u32 = 4;
}

/// `Tensor::data_type`
pub mod data_type {
    pub const I32: u32 = 0x0032;
    pub const U32: u32 = 0x0132;
    pub const F32: u32 = 0x0232;
    /// Bytes with a scale, signed and not.
    pub const S8: u32 = 0x0308;
    pub const U8: u32 = 0x0408;
    pub const S32: u32 = 0x0332;
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Tensor {
    /// 1 or 2. The second version only has more at the end.
    pub version: u32,
    pub body: TensorBody,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TensorBody {
    /// QNN gives it one when it's made.
    pub id: u32,
    pub name: *const c_char,
    pub role: u32,
    pub layout: u32,
    pub data_type: u32,
    pub quantize: Quantize,
    pub rank: u32,
    pub size: *const u32,
    /// 0 for `data` in plain memory, 1 for a handle to shared memory there.
    pub memory: u32,
    pub data: *mut c_void,
    pub data_bytes: u32,
    // only in version 2
    pub dynamic: *const u8,
    pub sparse: [u32; 3],
    pub produced: u8,
}

impl Tensor {
    /// The caller keeps the name, the size and the data alive for as long as QNN reads them.
    pub fn new(name: *const c_char, role: u32, data_type: u32, quantize: Quantize, size: &[u32], data: &[u8]) -> Self {
        let body = TensorBody {
            id: 0,
            name,
            role,
            layout: 0,
            data_type,
            quantize,
            rank: size.len() as u32,
            size: size.as_ptr(),
            memory: 0,
            data: if data.is_empty() { std::ptr::null_mut() } else { data.as_ptr().cast_mut().cast() },
            data_bytes: data.len() as u32,
            dynamic: std::ptr::null(),
            sparse: [0; 3],
            produced: 0,
        };
        Self { version: 1, body }
    }

    pub unsafe fn size(&self) -> &[u32] { if self.body.size.is_null() { &[] } else { std::slice::from_raw_parts(self.body.size, self.body.rank as usize) } }

    /// The same tensor, with its size kept somewhere else and its data in a certain place.
    pub fn at(mut self, name: *const c_char, size: &[u32], data: Place) -> Self {
        self.body.name = name;
        self.body.size = size.as_ptr();
        self.body.dynamic = std::ptr::null();
        (self.body.memory, self.body.data, self.body.data_bytes) = match data {
            Place::Plain(at, bytes) => (0, at, bytes),
            Place::Shared(handle) => (1, handle, 0),
        };
        self
    }
}

pub enum Place {
    Plain(*mut c_void, u32),
    Shared(Handle),
}

// ---- the network

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Param {
    pub kind: u32,
    pub name: *const c_char,
    pub value: ParamValue,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union ParamValue {
    pub one: Scalar,
    pub many: Tensor,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Scalar {
    pub data_type: u32,
    pub bits: u64,
}

impl Param {
    pub fn number(name: &'static std::ffi::CStr, value: u32) -> Self { Self { kind: 0, name: name.as_ptr(), value: ParamValue { one: Scalar { data_type: data_type::U32, bits: value.into() } } } }
    pub fn float(name: &'static std::ffi::CStr, value: f32) -> Self {
        Self { kind: 0, name: name.as_ptr(), value: ParamValue { one: Scalar { data_type: data_type::F32, bits: value.to_bits().into() } } }
    }
    pub fn tensor(name: &'static std::ffi::CStr, value: Tensor) -> Self { Self { kind: 1, name: name.as_ptr(), value: ParamValue { many: value } } }
    pub fn as_tensor(&mut self) -> Option<&mut Tensor> { if self.kind == 1 { Some(unsafe { &mut self.value.many }) } else { None } }
}

/// One step of the network.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Op {
    pub version: u32,
    pub name: *const c_char,
    pub package: *const c_char,
    pub kind: *const c_char,
    pub params: u32,
    pub param: *const Param,
    pub inputs: u32,
    pub input: *const Tensor,
    pub outputs: u32,
    pub output: *const Tensor,
}

impl Op {
    pub fn new(name: &std::ffi::CStr, kind: &'static std::ffi::CStr, params: &[Param], inputs: &[Tensor], output: &Tensor) -> Self {
        Self {
            version: 1,
            name: name.as_ptr(),
            package: c"qti.aisw".as_ptr(),
            kind: kind.as_ptr(),
            params: params.len() as u32,
            param: params.as_ptr(),
            inputs: inputs.len() as u32,
            input: inputs.as_ptr(),
            outputs: 1,
            output,
        }
    }
}

/// An option only the NPU has: a number for which one, and its value.
#[repr(C)]
pub struct NpuOption {
    pub option: u32,
    pub unused: u32,
    pub value: [u32; 8],
}

impl NpuOption {
    /// For a network: how hard to optimize it, from 1 to 3.
    pub fn optimize(level: f32) -> Self { Self { option: 1, unused: 0, value: [3, level.to_bits(), 0, 0, 0, 0, 0, 0] } }
    /// For a network: how much of the NPU's own memory it may use, in MB.
    pub fn memory(mb: u32) -> Self { Self { option: 3, unused: 0, value: [mb, 0, 0, 0, 0, 0, 0, 0] } }
    /// For the device: run without a certificate from Qualcomm, which only their partners have.
    pub fn unsigned() -> Self { Self { option: 2, unused: 0, value: [0; 8] } }
}

/// Wraps an `NpuOption`, for the parts of QNN that aren't about the NPU.
#[repr(C)]
pub struct Config {
    pub option: u32,
    pub value: *const NpuOption,
}

impl Config {
    pub fn of(value: &NpuOption) -> Self { Self { option: 0, value } }
}

// ---- shared memory

#[repr(C)]
pub struct SharedMemory {
    pub kind: u32,
    pub bytes: u64,
    pub file: i32,
    pub at: u64,
}

impl SharedMemory {
    pub fn new(file: i32, bytes: u64, at: u64) -> Self { Self { kind: 1, bytes, file, at } }
}

#[repr(C)]
pub struct MemoryAbout {
    pub rank: u32,
    pub size: *const u32,
    pub layout: *const c_char,
    pub data_type: u32,
    pub kind: u32,
    pub shared: *const SharedMemory,
    pub unused: u64,
}

impl MemoryAbout {
    pub fn new(size: &[u32], data_type: u32, shared: &SharedMemory) -> Self {
        const NPU_OWN: u32 = 2;
        Self { rank: size.len() as u32, size: size.as_ptr(), layout: std::ptr::null(), data_type, kind: NPU_OWN, shared, unused: 0 }
    }
}

// ---- power

/// `QnnHtpPerfInfrastructure`: the functions that set how fast the NPU runs.
#[repr(C)]
pub struct Infrastructure {
    /// 0 if the functions are there.
    pub kind: u32,
    pub create_power: Option<unsafe extern "C" fn(device: u32, core: u32, out: *mut u32) -> Code>,
    pub destroy_power: Option<unsafe extern "C" fn(id: u32) -> Code>,
    pub set_power: Option<unsafe extern "C" fn(id: u32, settings: *const *const PowerSetting) -> Code>,
}

#[repr(C)]
#[derive(Default)]
pub struct PowerSetting {
    pub option: u32,
    pub values: [u32; 16],
}

// ---- the libraries' own tables

#[repr(C)]
pub struct Provider {
    pub backend: u32,
    pub name: *const c_char,
    /// The version of QNN, then the NPU library's own.
    pub version: [u32; 6],
    pub functions: Functions,
}

#[repr(C)]
pub struct Functions {
    _property: Other,
    pub backend_create: Option<unsafe extern "C" fn(log: Handle, config: *const *const Config, out: *mut Handle) -> Code>,
    _backend: [Other; 6],
    pub backend_free: Option<unsafe extern "C" fn(Handle) -> Code>,
    pub context_create: Option<unsafe extern "C" fn(backend: Handle, device: Handle, config: *const *const Config, out: *mut Handle) -> Code>,
    _context_config: Other,
    pub context_size: Option<unsafe extern "C" fn(context: Handle, out: *mut u64) -> Code>,
    pub context_save: Option<unsafe extern "C" fn(context: Handle, to: *mut c_void, room: u64, written: *mut u64) -> Code>,
    pub context_load: Option<unsafe extern "C" fn(backend: Handle, device: Handle, config: *const *const Config, from: *const c_void, bytes: u64, out: *mut Handle, profile: Handle) -> Code>,
    pub context_free: Option<unsafe extern "C" fn(context: Handle, profile: Handle) -> Code>,
    pub graph_create: Option<unsafe extern "C" fn(context: Handle, name: *const c_char, config: *const *const Config, out: *mut Handle) -> Code>,
    _graph: [Other; 2],
    pub graph_add: Option<unsafe extern "C" fn(graph: Handle, op: Op) -> Code>,
    pub graph_finish: Option<unsafe extern "C" fn(graph: Handle, profile: Handle, signal: Handle) -> Code>,
    pub graph_find: Option<unsafe extern "C" fn(context: Handle, name: *const c_char, out: *mut Handle) -> Code>,
    pub graph_run: Option<unsafe extern "C" fn(graph: Handle, inputs: *const Tensor, count: u32, outputs: *mut Tensor, out_count: u32, profile: Handle, signal: Handle) -> Code>,
    _run: [Other; 2],
    pub tensor_create: Option<unsafe extern "C" fn(graph: Handle, tensor: *mut Tensor) -> Code>,
    _log: [Other; 10],
    pub memory_register: Option<unsafe extern "C" fn(context: Handle, about: *const MemoryAbout, count: u32, out: *mut Handle) -> Code>,
    pub memory_release: Option<unsafe extern "C" fn(handles: *const Handle, count: u32) -> Code>,
    _platform: [Other; 2],
    pub infrastructure: Option<unsafe extern "C" fn(out: *mut *const Infrastructure) -> Code>,
    pub device_create: Option<unsafe extern "C" fn(log: Handle, config: *const *const Config, out: *mut Handle) -> Code>,
    _device: [Other; 2],
    pub device_free: Option<unsafe extern "C" fn(Handle) -> Code>,
    _rest: [Other; 28],
}

/// What `QnnInterface_getProviders` and `QnnSystemInterface_getProviders` look like.
pub type GetProviders<P> = unsafe extern "C" fn(out: *mut *const *const P, count: *mut u32) -> Code;

/// A second library, that can say what's in a saved network.
#[repr(C)]
pub struct SystemProvider {
    pub backend: u32,
    pub name: *const c_char,
    pub version: [u32; 3],
    pub functions: SystemFunctions,
}

#[repr(C)]
pub struct SystemFunctions {
    pub create: Option<unsafe extern "C" fn(out: *mut Handle) -> Code>,
    pub look: Option<unsafe extern "C" fn(system: Handle, saved: *const c_void, bytes: u64, out: *mut *const Contents, out_bytes: *mut u64) -> Code>,
    _more: Other,
    pub free: Option<unsafe extern "C" fn(system: Handle) -> Code>,
    _rest: [Other; 22],
}

/// What's in a saved network. Only the list of graphs matters, and it isn't in the same place in
/// every version.
#[repr(C)]
pub struct Contents {
    pub version: u32,
    pub data: [u64; 16],
}

#[repr(C)]
pub struct Graph {
    pub version: u32,
    pub name: *const c_char,
    pub inputs: u32,
    pub input: *const Tensor,
    pub outputs: u32,
    pub output: *const Tensor,
}

impl Contents {
    /// The first graph in it.
    pub unsafe fn graph(&self) -> Option<&Graph> {
        let at = match self.version {
            1 | 2 => 14,
            3 => 11,
            _ => return None,
        };
        let (count, graphs) = (self.data[at] as u32, self.data[at + 1] as *const Graph);
        graphs.as_ref().filter(|g| count > 0 && g.inputs > 0 && g.outputs > 0 && !g.input.is_null() && !g.output.is_null() && !g.name.is_null())
    }
}

const _: () = {
    use std::mem::offset_of;
    const POINTER: usize = size_of::<usize>();
    assert!(size_of::<Quantize>() == 40 && size_of::<Tensor>() == 144 && offset_of!(Tensor, body) == 8);
    assert!(offset_of!(TensorBody, quantize) == 32 && offset_of!(TensorBody, rank) == 72 && offset_of!(TensorBody, data) == 96 && offset_of!(TensorBody, dynamic) == 112);
    assert!(offset_of!(Param, value) == 16 && offset_of!(Scalar, bits) == 8 && offset_of!(Infrastructure, create_power) == 8);
    assert!(size_of::<Param>() == 160 && size_of::<Op>() == 80 && size_of::<NpuOption>() == 40 && offset_of!(NpuOption, value) == 8 && size_of::<Config>() == 16);
    assert!(size_of::<SharedMemory>() == 32 && size_of::<MemoryAbout>() == 48 && size_of::<PowerSetting>() == 68 && offset_of!(SharedMemory, at) == 24 && offset_of!(MemoryAbout, shared) == 32);
    assert!(size_of::<Functions>() == 72 * POINTER && size_of::<SystemFunctions>() == 26 * POINTER);
    assert!(offset_of!(Functions, memory_register) == 35 * POINTER && offset_of!(Functions, device_free) == 43 * POINTER && offset_of!(Functions, graph_run) == 21 * POINTER);
    assert!(offset_of!(Provider, functions) == 40 && offset_of!(SystemProvider, functions) == 32);
};
