//! Stands in for all of Qualcomm's NPU libraries at once, so that the layer can be tested on any
//! computer. It runs the network it's given on the CPU, and writes down what it's asked to do in
//! the file `FAKE_NPU_LOG` names. `run.sh` gives it the names the real ones have.
//!
//! `FAKE_NPU_FAILS` names a step that should fail: `device`, `busy` (the same, but only twice),
//! `power`, `best` (the options for the network), `finish`, `load`, `register`, `alloc` or `run`
//! (the third time).

mod network;
#[allow(dead_code)]
#[path = "../../../layer/src/npu/qnn.rs"]
mod qnn;

use network::{Network, Slab, Step, Value};
use qnn::*;
use std::ffi::{c_char, c_void, CStr};
use std::io::Write;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

const BAD: Code = 0x3e8;

fn say(what: std::fmt::Arguments) {
    let Some(file) = std::env::var_os("FAKE_NPU_LOG") else { return };
    if let Ok(mut f) = std::fs::OpenOptions::new().append(true).create(true).open(file) {
        let _ = f.write_all(format!("{what}\n").as_bytes());
    }
}
macro_rules! say {
    ($($t:tt)*) => { say(format_args!($($t)*)) };
}

fn fails(step: &str) -> bool { std::env::var("FAKE_NPU_FAILS").is_ok_and(|s| s == step) }

unsafe fn text(s: *const c_char) -> String { if s.is_null() { "-".into() } else { CStr::from_ptr(s).to_string_lossy().into_owned() } }

/// A pointer for the caller to keep. What's behind it is never freed: this is only for tests.
fn hand<T>(thing: T) -> Handle { Box::into_raw(Box::new(thing)).cast() }

/// Enough to tell whether two lists of bytes are the same.
fn digest(bytes: &[u8]) -> u64 { bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3)) }

/// The options of a network or a device, as numbers.
unsafe fn options(mut list: *const *const Config) -> String {
    let mut all = Vec::new();
    while let Some(c) = list.as_ref().and_then(|c| c.as_ref()) {
        let NpuOption { option, value: [a, b, ..], .. } = &*c.value;
        all.push(format!("{option}:{a:x},{b:x}"));
        list = list.add(1);
    }
    all.join(" ")
}

unsafe extern "C" fn backend_create(_: Handle, _: *const *const Config, out: *mut Handle) -> Code {
    say!("backend");
    *out = hand(0u32);
    OK
}

unsafe extern "C" fn device_create(_: Handle, config: *const *const Config, out: *mut Handle) -> Code {
    say!("device {}", options(config));
    static TIMES: AtomicU32 = AtomicU32::new(0);
    if fails("device") || fails("busy") && TIMES.fetch_add(1, Relaxed) < 2 {
        return BAD;
    }
    *out = hand(0u32);
    OK
}

unsafe extern "C" fn free(_: Handle) -> Code { OK }

// ---- building

unsafe extern "C" fn context_create(_: Handle, _: Handle, _: *const *const Config, out: *mut Handle) -> Code {
    *out = hand(Network::default());
    OK
}

unsafe extern "C" fn context_free(_: Handle, _: Handle) -> Code {
    say!("free context");
    OK
}

unsafe extern "C" fn graph_create(context: Handle, _: *const c_char, config: *const *const Config, out: *mut Handle) -> Code {
    say!("graph {}", options(config));
    if fails("best") && !config.is_null() {
        return BAD;
    }
    *out = context;
    OK
}

unsafe extern "C" fn tensor_create(graph: Handle, tensor: *mut Tensor) -> Code {
    let net = &mut *graph.cast::<Network>();
    let t = &mut (*tensor).body;
    let data = if t.data.is_null() { &[] } else { std::slice::from_raw_parts(t.data.cast::<u8>(), t.data_bytes as usize) };
    let size = std::slice::from_raw_parts(t.size, t.rank as usize).to_vec();
    let (scale, offset) = if t.quantize.defined == 1 { (t.quantize.scale, t.quantize.offset) } else { (0.0, 0) };
    say!("tensor {} {:x} {size:?} {scale} {offset} {:x}", t.role, t.data_type, digest(data));
    if size.iter().product::<u32>() == 0 {
        return BAD;
    }
    net.slabs.push(Slab { role: t.role, data_type: t.data_type, size, scale, offset, data: data.to_vec() });
    t.id = net.slabs.len() as u32;
    OK
}

unsafe extern "C" fn graph_add(graph: Handle, op: Op) -> Code {
    let net = &mut *graph.cast::<Network>();
    let id = |t: &Tensor| t.body.id as usize - 1;
    let args = std::slice::from_raw_parts(op.param, if op.param.is_null() { 0 } else { op.params as usize }).iter().map(|p| {
        let value = match p.kind {
            0 => Value::Number(p.value.one.bits as u32),
            _ => Value::Slab(id(&p.value.many)),
        };
        (text(p.name), value)
    });
    let step = Step {
        kind: text(op.kind),
        args: args.collect(),
        inputs: std::slice::from_raw_parts(op.input, op.inputs as usize).iter().map(id).collect(),
        output: id(&*op.output),
    };
    say!("step {} {} {:?} {:?} {}", text(op.package), step.kind, step.args, step.inputs, step.output);
    net.steps.push(step);
    OK
}

unsafe extern "C" fn graph_finish(_: Handle, _: Handle, _: Handle) -> Code {
    say!("finish");
    if fails("finish") { BAD } else { OK }
}

unsafe extern "C" fn context_size(context: Handle, out: *mut u64) -> Code {
    // like the real one, which only says how much it needs at most
    *out = (*context.cast::<Network>()).save().len() as u64 + 1000;
    OK
}

unsafe extern "C" fn context_save(context: Handle, to: *mut c_void, room: u64, written: *mut u64) -> Code {
    let bytes = (*context.cast::<Network>()).save();
    if bytes.len() as u64 > room {
        return BAD;
    }
    to.copy_from_nonoverlapping(bytes.as_ptr().cast(), bytes.len());
    *written = bytes.len() as u64;
    OK
}

// ---- running

unsafe extern "C" fn context_load(_: Handle, _: Handle, _: *const *const Config, from: *const c_void, bytes: u64, out: *mut Handle, _: Handle) -> Code {
    let net = Network::load(std::slice::from_raw_parts(from.cast(), bytes as usize)).filter(|_| !fails("load"));
    say!("load {}", net.is_some());
    let Some(net) = net else { return BAD };
    *out = hand(net);
    OK
}

unsafe extern "C" fn graph_find(context: Handle, name: *const c_char, out: *mut Handle) -> Code {
    if text(name) != "network" {
        return BAD;
    }
    *out = context;
    OK
}

unsafe extern "C" fn memory_register(_: Handle, about: *const MemoryAbout, count: u32, out: *mut Handle) -> Code {
    let (a, s) = (&*about, &*(*about).shared);
    let size = std::slice::from_raw_parts(a.size, a.rank as usize);
    say!("register {count} {size:?} {:x} {} {} {} at {}", a.data_type, a.kind, s.kind, s.bytes, s.at);
    if fails("register") {
        return BAD;
    }
    let all = libc::mmap(std::ptr::null_mut(), s.bytes as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, s.file, 0);
    if all == libc::MAP_FAILED {
        return BAD;
    }
    *out = hand(all.cast::<u8>().add(s.at as usize));
    OK
}

unsafe extern "C" fn memory_release(_: *const Handle, count: u32) -> Code {
    say!("release {count}");
    OK
}

unsafe extern "C" fn graph_run(graph: Handle, inputs: *const Tensor, count: u32, outputs: *mut Tensor, out_count: u32, _: Handle, _: Handle) -> Code {
    static TIMES: AtomicU32 = AtomicU32::new(0);
    let place = |t: &TensorBody| if t.memory == 1 { *t.data.cast::<*mut u8>() } else { t.data.cast::<u8>() };
    let (from, to) = (&(*inputs).body, &(*outputs).body);
    say!("run {count} {out_count} memory {} {}", from.memory, to.memory);
    if TIMES.fetch_add(1, Relaxed) == 2 && fails("run") {
        return BAD;
    }
    (*graph.cast::<Network>()).run(place(from), place(to));
    OK
}

// ---- power

unsafe extern "C" fn create_power(_: u32, _: u32, out: *mut u32) -> Code {
    *out = 7;
    OK
}

unsafe extern "C" fn destroy_power(_: u32) -> Code { OK }

unsafe extern "C" fn set_power(id: u32, mut list: *const *const PowerSetting) -> Code {
    let mut all = Vec::new();
    while let Some(s) = (*list).as_ref() {
        // each option only has some of the values
        let used = match s.option {
            1 => 15,
            5 => 5,
            _ => 1,
        };
        all.push(format!("{}:{:x?}", s.option, &s.values[..used]));
        list = list.add(1);
    }
    say!("power {id} {}", all.join(" "));
    if fails("power") && all.len() > 3 { BAD } else { OK }
}

unsafe extern "C" fn infrastructure(out: *mut *const Infrastructure) -> Code {
    *out = hand(Infrastructure { kind: 0, create_power: Some(create_power), destroy_power: Some(destroy_power), set_power: Some(set_power) }).cast();
    OK
}

// ---- the libraries' tables

unsafe fn list<P>(provider: P, out: *mut *const *const P, count: *mut u32) -> Code {
    *out = hand(hand(provider)).cast();
    *count = 1;
    OK
}

/// # Safety
/// As in QNN.
#[no_mangle]
pub unsafe extern "C" fn QnnInterface_getProviders(out: *mut *const *const Provider, count: *mut u32) -> Code {
    let mut f: Functions = std::mem::zeroed();
    f.backend_create = Some(backend_create);
    f.backend_free = Some(free);
    f.device_create = Some(device_create);
    f.device_free = Some(free);
    f.context_create = Some(context_create);
    f.context_size = Some(context_size);
    f.context_save = Some(context_save);
    f.context_load = Some(context_load);
    f.context_free = Some(context_free);
    f.graph_create = Some(graph_create);
    f.graph_add = Some(graph_add);
    f.graph_finish = Some(graph_finish);
    f.graph_find = Some(graph_find);
    f.graph_run = Some(graph_run);
    f.tensor_create = Some(tensor_create);
    f.memory_register = Some(memory_register);
    f.memory_release = Some(memory_release);
    f.infrastructure = Some(infrastructure);
    list(Provider { backend: 6, name: c"fake".as_ptr(), version: [2, 36, 0, 5, 48, 0], functions: f }, out, count)
}

unsafe extern "C" fn system_create(out: *mut Handle) -> Code {
    *out = hand(0u32);
    OK
}

unsafe extern "C" fn look(_: Handle, saved: *const c_void, bytes: u64, out: *mut *const Contents, _: *mut u64) -> Code {
    let Some(net) = Network::load(std::slice::from_raw_parts(saved.cast(), bytes as usize)) else { return BAD };
    let net: &Network = &*Box::leak(Box::new(net));
    let tensor = |role: u32, name: &'static CStr| {
        let s = net.slabs.iter().find(|s| s.role == role)?;
        Some(hand(Tensor::new(name.as_ptr(), role, s.data_type, Quantize::by(s.scale, s.offset), &s.size, &[])))
    };
    let (Some(input), Some(output)) = (tensor(role::INPUT, c"input"), tensor(role::OUTPUT, c"output")) else { return BAD };
    let graph = hand(Graph { version: 1, name: c"network".as_ptr(), inputs: 1, input: input.cast(), outputs: 1, output: output.cast() });
    let mut data = [0; 16];
    (data[11], data[12]) = (1, graph as u64);
    *out = hand(Contents { version: 3, data }).cast();
    OK
}

/// # Safety
/// As in QNN.
#[no_mangle]
pub unsafe extern "C" fn QnnSystemInterface_getProviders(out: *mut *const *const SystemProvider, count: *mut u32) -> Code {
    let mut f: SystemFunctions = std::mem::zeroed();
    f.create = Some(system_create);
    f.look = Some(look);
    f.free = Some(free);
    list(SystemProvider { backend: 0, name: c"fake".as_ptr(), version: [1, 11, 0], functions: f }, out, count)
}

// ---- shared memory

static LAST_FILE: AtomicU32 = AtomicU32::new(0);

/// # Safety
/// As in FastRPC. Only keeps track of the last one.
#[no_mangle]
pub unsafe extern "C" fn rpcmem_alloc(heap: i32, flags: u32, bytes: i32) -> *mut c_void {
    say!("alloc {heap} {flags} {bytes}");
    if fails("alloc") {
        return std::ptr::null_mut();
    }
    let file = libc::memfd_create(c"npu".as_ptr(), 0);
    libc::ftruncate(file, bytes.into());
    LAST_FILE.store(file as u32, Relaxed);
    libc::mmap(std::ptr::null_mut(), bytes as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_SHARED, file, 0)
}

#[no_mangle]
pub extern "C" fn rpcmem_to_fd(_: *mut c_void) -> i32 { LAST_FILE.load(Relaxed) as i32 }

#[no_mangle]
pub extern "C" fn rpcmem_free(_: *mut c_void) { say!("free memory") }
