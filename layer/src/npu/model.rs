//! Reads a network from a `.wpack` file and builds it for the NPU. The file has the same network
//! as FSR 4.1 Lite's shaders, less its first and last pass: a list of tensors, a list of steps
//! between them, and the weights.

use super::qnn::{data_type as t, role, Config, Handle, NpuOption, Op, Param, Quantize, Tensor, OK};
use super::runtime::Runtime;
use crate::inputs::Reason;
use std::ffi::{CStr, CString};

const MAGIC: u64 = u64::from_le_bytes(*b"FSR4WPK1");
/// The header, and then weights the shaders have for themselves.
const HEADER: usize = 64;
const SKIP: usize = 1056;
const TENSOR: usize = 44;
const STEP: usize = 40;

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn u32(&mut self) -> Option<u32> {
        let (now, rest) = self.0.split_first_chunk::<4>()?;
        self.0 = rest;
        Some(u32::from_le_bytes(*now))
    }

    fn many<const N: usize>(&mut self) -> Option<[u32; N]> {
        let mut out = [0; N];
        for v in &mut out {
            *v = self.u32()?;
        }
        Some(out)
    }
}

/// What a tensor in the file is: its part in the network, and its type.
fn kind(number: u32) -> (u32, u32) {
    match number {
        0 => (role::INPUT, t::U8),
        1 => (role::OUTPUT, t::U8),
        2 => (role::INSIDE, t::U8),
        3 => (role::FIXED, t::U8),
        5 => (role::INPUT, t::S8),
        6 => (role::OUTPUT, t::S8),
        7 => (role::INSIDE, t::S8),
        8 => (role::FIXED, t::S8),
        _ => (role::FIXED, t::S32),
    }
}

struct Slab {
    role: u32,
    data_type: u32,
    size: [u32; 4],
    rank: usize,
    scale: f32,
    offset: i32,
    data: std::ops::Range<usize>,
    name: CString,
}

struct Step {
    kind: u32,
    inputs: Vec<usize>,
    output: usize,
    /// What these mean depends on the kind.
    p: [u32; 4],
}

pub struct Model {
    slabs: Vec<Slab>,
    steps: Vec<Step>,
    weights: Vec<u8>,
}

impl Model {
    pub fn read(file: &[u8]) -> Option<Self> {
        if file.len() < HEADER + SKIP || file[..8] != MAGIC.to_le_bytes() {
            return None;
        }
        let [version, _, _, _, _, _, _, slabs, steps, ..] = Reader(&file[8..HEADER]).many::<14>()?;
        if version != 1 {
            return None;
        }
        let (slabs, steps) = (slabs as usize, steps as usize);
        let mut r = Reader(&file[HEADER + SKIP..]);
        let weights = file.get(HEADER + SKIP + slabs * TENSOR + steps * STEP..)?.to_vec();
        let slabs = (0..slabs).map(|i| {
            let [_, number, a, b, c, d, rank, scale, offset, at, bytes] = r.many()?;
            let ((role, data_type), at) = (kind(number), at as usize);
            let data = if role == role::FIXED { at..at + bytes as usize } else { 0..0 };
            let name = CString::new(match role {
                role::INPUT => "input".into(),
                role::OUTPUT => "output".into(),
                _ => format!("t_{i}"),
            });
            let ok = rank <= 4 && data.end <= weights.len();
            ok.then_some(Slab { role, data_type, size: [a, b, c, d], rank: rank as usize, scale: f32::from_bits(scale), offset: offset as i32, data, name: name.ok()? })
        });
        let slabs: Vec<_> = slabs.collect::<Option<_>>()?;
        let steps = (0..steps).map(|_| {
            let [kind, a, b, c, inputs, output, p0, p1, p2, p3] = r.many()?;
            let inputs: Vec<_> = [a, b, c].into_iter().take(inputs as usize).map(|i| i as usize).collect();
            let ok = !inputs.is_empty() && inputs.iter().chain([&(output as usize)]).all(|i| *i < slabs.len());
            ok.then_some(Step { kind, inputs, output: output as usize, p: [p0, p1, p2, p3] })
        });
        let steps: Vec<_> = steps.collect::<Option<_>>()?;
        Some(Self { slabs, steps, weights })
    }

    /// Builds it, which takes a few seconds, and gives back what can be saved and loaded again.
    pub unsafe fn build(&self, npu: &Runtime, name: &CStr) -> Result<Vec<u8>, Reason> {
        // the best the NPU can do, or if it won't have that, whatever it does by itself
        let [optimize, memory] = [NpuOption::optimize(3.0), NpuOption::memory(8)];
        let [optimize, memory] = [Config::of(&optimize), Config::of(&memory)];
        let best = [&optimize as *const Config, &memory, std::ptr::null()];
        self.build_with(npu, name, best.as_ptr()).or_else(|_| self.build_with(npu, name, std::ptr::null()))
    }

    unsafe fn build_with(&self, npu: &Runtime, name: &CStr, config: *const *const Config) -> Result<Vec<u8>, Reason> {
        let q = npu.functions;
        let why = |what: &str, code: u64| Reason::from(format!("npu_{what}_{code:x}"));
        let (Some(create), Some(add), Some(finish), Some(size), Some(save)) = (q.graph_create, q.graph_add, q.graph_finish, q.context_size, q.context_save) else {
            return Err("npu_cannot_build".into());
        };
        let context = npu.context()?;
        let mut graph = std::ptr::null_mut();
        let code = create(context.raw, name.as_ptr(), config, &mut graph);
        if code != OK || graph.is_null() {
            return Err(why("graph", code));
        }
        let mut tensors = Vec::with_capacity(self.slabs.len());
        for s in &self.slabs {
            let mut tensor = Tensor::new(s.name.as_ptr(), s.role, s.data_type, Quantize::by(s.scale, s.offset), &s.size[..s.rank], &self.weights[s.data.clone()]);
            npu.add_tensor(graph, &mut tensor)?;
            tensors.push(tensor);
        }
        for (i, step) in self.steps.iter().enumerate() {
            self.add(npu, graph, i, step, &tensors, add)?;
        }
        let code = finish(graph, std::ptr::null_mut(), std::ptr::null_mut());
        if code != OK {
            return Err(why("finish", code));
        }
        let (mut bytes, mut written) = (0, 0);
        let code = size(context.raw, &mut bytes);
        if code != OK || bytes == 0 {
            return Err(why("size", code));
        }
        let mut saved = vec![0u8; bytes as usize];
        let code = save(context.raw, saved.as_mut_ptr().cast(), bytes, &mut written);
        if code != OK || written == 0 || written > bytes {
            return Err(why("save", code));
        }
        saved.truncate(written as usize);
        Ok(saved)
    }

    unsafe fn add(&self, npu: &Runtime, graph: Handle, i: usize, step: &Step, tensors: &[Tensor], add: unsafe extern "C" fn(Handle, Op) -> u64) -> Result<(), Reason> {
        let [p0, p1, p2, p3] = step.p;
        let [n, h, w, c] = self.slabs[step.inputs[0]].size;
        // from, to and step for each of the four sides
        let slice = |y: (u32, u32), x: (u32, u32), z: (u32, u32)| List::new(t::I32, &[4, 3], &[0, n, 1, y.0, y.1, 1, x.0, x.1, 1, z.0, z.1, 1]);
        let twice = |a: u32| List::new(t::U32, &[2], &[a, a]);
        enum Arg {
            Number(&'static CStr, u32),
            Float(&'static CStr, f32),
            Many(&'static CStr, List),
        }
        use Arg::{Float, Many, Number};
        let (kind, args): (&CStr, Vec<Arg>) = match step.kind {
            1 => (c"Conv2d", vec![Many(c"stride", twice(p0)), Many(c"pad_amount", List::new(t::U32, &[2, 2], &[p1; 4])), Number(c"group", p2.max(1))]),
            2 => (c"Relu", vec![]),
            3 => (c"ElementWiseAdd", vec![]),
            4 => (c"Concat", vec![Number(c"axis", p0)]),
            5 => (c"StridedSlice", vec![Many(c"ranges", slice((0, h), (0, w), (p0, p1)))]),
            6 => (c"DepthToSpace", vec![Many(c"block_size", twice(p0)), Number(c"mode", p1)]),
            7 => (c"Convert", vec![]),
            8 => (c"StridedSlice", vec![Many(c"ranges", slice((p0, p1), (p2, p3), (0, c)))]),
            9 => (
                c"Pad",
                vec![Many(c"pad_amount", List::new(t::U32, &[4, 2], &[0, 0, p0, p1, p2, p3, 0, 0])), Number(c"scheme", 0), Float(c"pad_constant_value", 0.0)],
            ),
            _ => return Err(format!("npu_step_{i}_unknown").into()),
        };
        let names: Vec<CString> = (0..args.len()).map(|a| CString::new(format!("op_{i}_{a}")).unwrap_or_default()).collect();
        let mut params: Vec<Param> = args
            .iter()
            .zip(&names)
            .map(|(arg, own)| match arg {
                Number(name, v) => Param::number(name, *v),
                Float(name, v) => Param::float(name, *v),
                Many(name, list) => Param::tensor(name, Tensor::new(own.as_ptr(), role::FIXED, list.data_type, Quantize::NONE, &list.size, list.bytes())),
            })
            .collect();
        for param in &mut params {
            if let Some(tensor) = param.as_tensor() {
                npu.add_tensor(graph, tensor)?;
            }
        }
        let inputs: Vec<Tensor> = step.inputs.iter().map(|i| tensors[*i]).collect();
        let name = CString::new(format!("op_{i}")).unwrap_or_default();
        let code = add(graph, Op::new(&name, kind, &params, &inputs, &tensors[step.output]));
        if code != OK {
            return Err(format!("npu_step_{i}_{code:x}").into());
        }
        Ok(())
    }
}

/// A small list of whole numbers.
struct List {
    data_type: u32,
    size: Vec<u32>,
    values: Vec<u32>,
}

impl List {
    fn new(data_type: u32, size: &[u32], values: &[u32]) -> Self { Self { data_type, size: size.to_vec(), values: values.to_vec() } }
    fn bytes(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.values.as_ptr().cast(), self.values.len() * 4) } }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ours() {
        for name in ["s8", "i8"] {
            let file = std::fs::read(format!("{}/../assets/fsr412_lite/fsr412_lite_zc_{name}.wpack", env!("CARGO_MANIFEST_DIR"))).unwrap();
            let model = Model::read(&file).unwrap();
            assert!(model.steps.len() > 10 && model.steps.iter().all(|s| (1..=9).contains(&s.kind)));
            let sizes = |role| model.slabs.iter().filter(|s| s.role == role).map(|s| s.size.iter().product::<u32>()).collect::<Vec<_>>();
            assert_eq!((sizes(role::INPUT), sizes(role::OUTPUT)), (vec![crate::npu::SIDE as u32], vec![crate::npu::SIDE as u32]));
            assert!(Model::read(&file[..file.len() / 2]).is_none());
        }
        assert!(Model::read(b"something else").is_none());
    }
}
