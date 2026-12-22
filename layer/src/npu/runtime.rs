//! Qualcomm's libraries, set up to run one network on the NPU.

use super::qnn::{self, data_type, Config, Contents, Functions, GetProviders, Handle, Infrastructure, MemoryAbout, NpuOption, Place, PowerSetting, Provider, SharedMemory, SystemFunctions, SystemProvider, Tensor, OK};
use super::{signals, PLACES, SIDE};
use crate::inputs::Reason;
use crate::say;
use std::ffi::{c_void, CStr, CString};
use std::path::Path;
use std::time::Duration;

fn why(what: &str, code: qnn::Code) -> Reason { format!("npu_{what}_{code:x}").into() }

/// A library that's loaded for good: Qualcomm's have threads of their own that don't end.
#[derive(Clone, Copy)]
struct Library(*mut c_void);

impl Library {
    fn open(path: &Path, everyone: bool) -> Result<Self, String> {
        let name = CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        let handle = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | if everyone { libc::RTLD_GLOBAL } else { libc::RTLD_LOCAL }) };
        if handle.is_null() {
            let error = unsafe { libc::dlerror() };
            return Err(if error.is_null() { "unknown".into() } else { unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned() });
        }
        Ok(Self(handle))
    }

    /// One of its functions, which has to be of type `F`.
    unsafe fn function<F: Copy>(self, name: &CStr) -> Option<F> {
        const { assert!(size_of::<F>() == size_of::<usize>()) };
        let f = libc::dlsym(self.0, name.as_ptr());
        (!f.is_null()).then(|| std::mem::transmute_copy(&f))
    }
}

/// Loads what Qualcomm's libraries need from the system. A game runs in a container that doesn't
/// have it, so whoever starts the game puts copies in `host`. They're loaded for everyone, before
/// anything asks for them by name. The order they need each other in isn't known, so this goes
/// round until nothing new will load.
fn load_host(folder: &Path) {
    let mut left: Vec<_> = std::fs::read_dir(folder).into_iter().flatten().flatten().map(|e| e.path()).filter(|p| p.to_string_lossy().contains(".so")).collect();
    // What the container has as well is better loaded once than twice. The way to the NPU itself
    // has to be this copy, since that's the one Qualcomm's libraries will find.
    left.retain(|path| path.file_name().is_none_or(|name| name.to_string_lossy().starts_with("libcdsprpc") || Library::open(Path::new(name), true).is_err()));
    loop {
        let before = left.len();
        let mut errors = Vec::new();
        left.retain(|path| Library::open(path, true).map_err(|e| errors.push(e)).is_err());
        if left.is_empty() || left.len() == before {
            errors.iter().for_each(|e| say!(WARN, "the NPU may miss a library: {e}"));
            return;
        }
    }
}

/// Memory the NPU and the CPU, and with luck the GPU, can all use.
pub struct Memory {
    pub at: *mut u8,
    pub bytes: usize,
    /// It as a file (a dma-buf), or None if it's plain memory that has to be copied to the NPU.
    pub file: Option<i32>,
    free: Option<unsafe extern "C" fn(*mut c_void)>,
}

impl Memory {
    pub fn new(bytes: usize) -> Self {
        Self::shared(bytes).unwrap_or_else(|| {
            say!(WARN, "no shared memory for the NPU, so everything is copied");
            Self { at: Box::leak(vec![0u8; bytes].into_boxed_slice()).as_mut_ptr(), bytes, file: None, free: None }
        })
    }

    fn shared(bytes: usize) -> Option<Self> {
        let rpc = ["libcdsprpc.so.1", "libcdsprpc.so"].iter().find_map(|n| Library::open(Path::new(n), true).ok())?;
        unsafe {
            let allocate: unsafe extern "C" fn(heap: i32, flags: u32, bytes: i32) -> *mut c_void = rpc.function(c"rpcmem_alloc")?;
            let free: unsafe extern "C" fn(*mut c_void) = rpc.function(c"rpcmem_free")?;
            let file: unsafe extern "C" fn(*mut c_void) -> i32 = rpc.function(c"rpcmem_to_fd")?;
            const SYSTEM_HEAP: i32 = 25;
            let at = allocate(SYSTEM_HEAP, 1, bytes as i32);
            if at.is_null() {
                return None;
            }
            // It's empty as it comes. Writing to it here would leave data in the CPU's caches that
            // could end up on top of what the GPU writes later.
            let memory = Self { at: at.cast(), bytes, file: Some(file(at)), free: Some(free) };
            (memory.file >= Some(0)).then_some(memory)
        }
    }
}

impl Memory {
    /// Has the CPU's caches match the memory around `copy`, since other devices don't look in them.
    pub fn copying(&self, writes: bool, copy: impl FnOnce()) {
        const SYNC: libc::Ioctl = 0x4008_6200;
        let sync = |end: u64| {
            let flags: u64 = end | if writes { 2 } else { 1 };
            if let Some(file) = self.file {
                unsafe { libc::ioctl(file, SYNC, &flags) };
            }
        };
        sync(0);
        copy();
        sync(4);
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        match self.free {
            Some(free) => unsafe { free(self.at.cast()) },
            None => drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.at, self.bytes)) }),
        }
    }
}

/// How fast the NPU may run, from resting to flat out.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Pace {
    Rest,
    Slow,
    Medium,
    Fast,
    Turbo,
    /// Never lets it rest, for measuring.
    Burst,
}

impl Pace {
    /// The settings for it. The newest are last: the Hexagon v73 in the Snapdragon 8 Gen 2 doesn't
    /// know the last one.
    fn settings(self, id: u32) -> [PowerSetting; 5] {
        // The voltages for the clocks and the memory bus, then for the part that does the maths:
        // the least, the usual and the most.
        const OFF: ([u32; 3], [u32; 3]) = ([0x10; 3], [0; 3]);
        let (save, sleep_us, poll_us, (clocks, maths), idle_us) = match self {
            Self::Rest => (true, 500, 0, OFF, 250),
            Self::Slow => (true, 500, 0, ([0x30, 0x40, 0x60], [0x140, 0x180, 0x180]), 250),
            Self::Medium => (true, 200, 0, ([0x30, 0x60, 0x60], [0x140, 0x200, 0x200]), 500),
            Self::Fast => (false, 100, 150, ([0x30, 0x60, 0x80], [0x140, 0x200, 0x280]), 1000),
            Self::Turbo => (false, 100, 1000, ([0x40, 0x80, 0xa0], [0x180, 0x280, 0x280]), 2000),
            Self::Burst => (false, 100, 9999, ([0xa0; 3], [0xffff; 3]), 0),
        };
        let one = |option, value: u32| PowerSetting { option, values: std::array::from_fn(|i| if i == 0 { value } else { 0 }) };
        let ([a, b, c], [x, y, z]) = (clocks, maths);
        let (adjust, mode, awake) = (u32::from(self != Self::Rest), if save { 0x04 } else { 0x10 }, u32::from(self == Self::Burst));
        [
            PowerSetting { option: 1, values: [id, 1, adjust, mode, 1, sleep_us, 1, awake, 1, a, b, c, 1, a, b, c] },
            one(2, sleep_us),
            one(3, poll_us),
            one(4, idle_us),
            PowerSetting { option: 5, values: [0, x, y, z, u32::from(save), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
        ]
    }
}

struct Power {
    functions: &'static Infrastructure,
    id: u32,
    now: Option<Pace>,
    /// How many of the settings this NPU knows.
    known: usize,
}

pub struct Runtime {
    pub functions: &'static Functions,
    system: &'static SystemFunctions,
    backend: Handle,
    device: Handle,
    power: Option<Power>,
}

/// A place in QNN for one network. Freeing it frees what's in it.
pub struct Context {
    pub raw: Handle,
    free: Option<unsafe extern "C" fn(Handle, Handle) -> qnn::Code>,
}

impl Drop for Context {
    fn drop(&mut self) {
        if let Some(free) = self.free {
            unsafe { free(self.raw, std::ptr::null_mut()) };
        }
    }
}

/// A network that's ready to run, on either half of the shared memory.
pub struct Network {
    graph: Handle,
    inputs: [Tensor; PLACES],
    outputs: [Tensor; PLACES],
    shared: Vec<Handle>,
    /// It takes its input and leaves its output in the shared memory itself.
    pub shares: bool,
    /// What the tensors point to.
    _names: Vec<CString>,
    _sizes: Vec<Vec<u32>>,
    _context: Context,
}

impl Runtime {
    /// `folder` has Qualcomm's libraries. `ending` says whether the game is.
    pub fn start(folder: &Path, ending: impl Fn() -> bool) -> Result<Self, Reason> {
        signals::remember();
        load_host(&folder.join("host"));
        let library = |name: &str, everyone| {
            Library::open(&folder.join(name), everyone).map_err(|e| {
                say!(WARN, "{name}: {e}");
                Reason::from(format!("npu_no_{}", name.trim_end_matches(".so")))
            })
        };
        let system = library("libQnnSystem.so", false)?;
        let main = library("libQnnHtp.so", false)?;
        // These two are loaded by the main one, which may not know to look here. The first is for
        // building the network, and the second is the way to this model's NPU.
        let _ = library("libQnnHtpPrepare.so", true);
        for name in std::fs::read_dir(folder).into_iter().flatten().flatten().filter_map(|e| e.file_name().into_string().ok()) {
            if name.starts_with("libQnnHtpV") && name.ends_with("Stub.so") {
                let _ = library(&name, true);
            }
        }
        unsafe {
            let system: &SystemProvider = provider(system, c"QnnSystemInterface_getProviders", |p: &SystemProvider| p.version[0] == 1)?;
            let main: &Provider = provider(main, c"QnnInterface_getProviders", |p: &Provider| p.version[0] == 2)?;
            // It takes the NPU a moment to clear away the last game, and until then it takes no other.
            const TRIES: u32 = 40;
            const PAUSE: Duration = Duration::from_millis(250);
            let mut tries = 1;
            let npu = loop {
                match Self::open(&main.functions, &system.functions) {
                    Err(why) if why.starts_with("npu_device") && tries < TRIES && !ending() => {
                        tries += 1;
                        std::thread::sleep(PAUSE);
                    }
                    npu => break npu,
                }
            };
            if tries > 1 {
                say!(INFO, "asked for the NPU {tries} times");
            }
            signals::restore();
            npu
        }
    }

    unsafe fn open(functions: &'static Functions, system: &'static SystemFunctions) -> Result<Self, Reason> {
        let mut npu = Self { functions, system, backend: std::ptr::null_mut(), device: std::ptr::null_mut(), power: None };
        let q = npu.functions;
        let (Some(backend), Some(device)) = (q.backend_create, q.device_create) else { return Err("npu_old_runtime".into()) };
        let code = backend(std::ptr::null_mut(), std::ptr::null(), &mut npu.backend);
        if code != OK || npu.backend.is_null() {
            return Err(why("backend", code));
        }
        let unsigned = NpuOption::unsigned();
        let unsigned = Config::of(&unsigned);
        let code = device(std::ptr::null_mut(), [&unsigned as *const Config, std::ptr::null()].as_ptr(), &mut npu.device);
        if code != OK || npu.device.is_null() {
            return Err(why("device", code));
        }
        npu.power = npu.find_power();
        Ok(npu)
    }

    unsafe fn find_power(&self) -> Option<Power> {
        let mut functions = std::ptr::null();
        let found = (self.functions.infrastructure?)(&mut functions) == OK;
        let functions: &'static Infrastructure = functions.as_ref().filter(|f| found && f.kind == 0)?;
        let mut id = 0;
        ((functions.create_power?)(0, 0, &mut id) == OK).then_some(Power { functions, id, now: None, known: 5 })
    }

    pub fn set_pace(&mut self, pace: Pace) {
        let Some(power) = self.power.as_mut().filter(|p| p.now != Some(pace)) else { return };
        let Some(set) = power.functions.set_power else { return };
        let settings = pace.settings(power.id);
        // an NPU or a runtime that doesn't know the last ones may still take the others
        for count in (3..=power.known).rev() {
            let mut list: Vec<_> = settings[..count].iter().map(std::ptr::from_ref).collect();
            list.push(std::ptr::null());
            if unsafe { set(power.id, list.as_ptr()) } == OK {
                (power.now, power.known) = (Some(pace), count);
                return;
            }
        }
    }

    pub unsafe fn context(&self) -> Result<Context, Reason> {
        let mut raw = std::ptr::null_mut();
        let code = self.functions.context_create.ok_or("npu_old_runtime")?(self.backend, self.device, std::ptr::null(), &mut raw);
        if code != OK || raw.is_null() { Err(why("context", code)) } else { Ok(Context { raw, free: self.functions.context_free }) }
    }

    pub unsafe fn add_tensor(&self, graph: Handle, tensor: &mut Tensor) -> Result<(), Reason> {
        let code = self.functions.tensor_create.ok_or("npu_old_runtime")?(graph, tensor);
        if code == OK { Ok(()) } else { Err(why("tensor", code)) }
    }

    /// Loads a network `Model::build` made, to work in `memory`.
    pub unsafe fn load(&self, saved: &[u8], memory: &Memory) -> Result<Network, Reason> {
        let (q, s) = (self.functions, self.system);
        let (Some(create), Some(look), Some(done), Some(load), Some(find)) = (s.create, s.look, s.free, q.context_load, q.graph_find) else { return Err("npu_old_runtime".into()) };
        // the second library says what goes in and comes out
        let mut system = std::ptr::null_mut();
        let code = create(&mut system);
        if code != OK {
            return Err(why("look", code));
        }
        let (mut contents, mut bytes): (*const Contents, u64) = (std::ptr::null(), 0);
        let code = look(system, saved.as_ptr().cast(), saved.len() as u64, &mut contents, &mut bytes);
        let graph = contents.as_ref().filter(|_| code == OK).and_then(|c| c.graph());
        let about = graph.map(|g| (CStr::from_ptr(g.name).to_owned(), [*g.input, *g.output], [(*g.input).size().to_vec(), (*g.output).size().to_vec()]));
        done(system);
        let Some((name, tensors, sizes)) = about else { return Err(why("contents", code)) };
        if sizes.iter().any(|s| s.iter().product::<u32>() as usize != SIDE) || tensors.iter().any(|t| ![data_type::S8, data_type::U8].contains(&t.body.data_type)) {
            return Err("npu_other_network".into());
        }

        let mut raw = std::ptr::null_mut();
        let code = load(self.backend, self.device, std::ptr::null(), saved.as_ptr().cast(), saved.len() as u64, &mut raw, std::ptr::null_mut());
        if code != OK || raw.is_null() {
            return Err(why("load", code));
        }
        let context = Context { raw, free: q.context_free };
        let mut graph = std::ptr::null_mut();
        let code = find(context.raw, name.as_ptr(), &mut graph);
        if code != OK || graph.is_null() {
            return Err(why("find", code));
        }

        let names = vec![c"input".to_owned(), c"output".to_owned()];
        let sizes: Vec<_> = sizes.into();
        let mut shared = Vec::new();
        let mut place = |which: usize, place: usize| {
            let at = super::place(place, which == 1);
            let register = memory.file.zip(q.memory_register).and_then(|(file, register)| {
                let part = SharedMemory::new(file, memory.bytes as u64, at as u64);
                let mut handle = std::ptr::null_mut();
                let code = register(context.raw, &MemoryAbout::new(&sizes[which], tensors[which].body.data_type, &part), 1, &mut handle);
                (code == OK && !handle.is_null()).then_some(handle)
            });
            let data = match register {
                Some(handle) => {
                    shared.push(handle);
                    Place::Shared(handle)
                }
                None => Place::Plain(memory.at.add(at).cast(), SIDE as u32),
            };
            tensors[which].at(names[which].as_ptr(), &sizes[which], data)
        };
        let (inputs, outputs) = (std::array::from_fn(|i| place(0, i)), std::array::from_fn(|i| place(1, i)));
        let shares = shared.len() == 2 * PLACES;
        if !shares {
            say!(INFO, "the NPU copies its input and output");
        }
        Ok(Network { graph, inputs, outputs, shared, shares, _names: names, _sizes: sizes, _context: context })
    }

    /// Runs the network on one half of the memory, and waits until it's done.
    pub fn run(&self, network: &mut Network, place: usize) -> Result<(), Reason> {
        let run = self.functions.graph_run.ok_or("npu_old_runtime")?;
        let none = std::ptr::null_mut();
        let code = unsafe { run(network.graph, &network.inputs[place], 1, &mut network.outputs[place], 1, none, none) };
        signals::restore();
        if code == OK { Ok(()) } else { Err(why("run", code)) }
    }

    pub fn unload(&self, network: Network) {
        if let (Some(release), false) = (self.functions.memory_release, network.shared.is_empty()) {
            unsafe { release(network.shared.as_ptr(), network.shared.len() as u32) };
        }
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        unsafe {
            if let Some(Power { functions: Infrastructure { destroy_power: Some(destroy), .. }, id, .. }) = self.power {
                destroy(id);
            }
            if let (Some(free), false) = (self.functions.device_free, self.device.is_null()) {
                free(self.device);
            }
            if let (Some(free), false) = (self.functions.backend_free, self.backend.is_null()) {
                free(self.backend);
            }
        }
    }
}

/// A library's table of functions, in a version that's known here.
unsafe fn provider<P>(library: Library, name: &CStr, fits: impl Fn(&P) -> bool) -> Result<&'static P, Reason> {
    let get: GetProviders<P> = library.function(name).ok_or("npu_other_library")?;
    let (mut list, mut count) = (std::ptr::null(), 0);
    let code = get(&mut list, &mut count);
    if code != OK || list.is_null() {
        return Err(why("providers", code));
    }
    let all: &'static [*const P] = std::slice::from_raw_parts(list, count as usize);
    all.iter().filter_map(|p| p.as_ref()).find(|p| fits(p)).ok_or("npu_other_version".into())
}
