//! The network, and how to run it on a CPU.

use crate::qnn::data_type as t;
use crate::qnn::role;

pub struct Slab {
    pub role: u32,
    pub data_type: u32,
    pub size: Vec<u32>,
    pub scale: f32,
    pub offset: i32,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub enum Value {
    Number(u32),
    Slab(usize),
}

pub struct Step {
    pub kind: String,
    pub args: Vec<(String, Value)>,
    pub inputs: Vec<usize>,
    pub output: usize,
}

#[derive(Default)]
pub struct Network {
    pub slabs: Vec<Slab>,
    pub steps: Vec<Step>,
}

// ---- saving

struct Writer(Vec<u8>);

impl Writer {
    fn number(&mut self, n: usize) { self.0.extend((n as u32).to_le_bytes()) }
    fn bytes(&mut self, b: &[u8]) {
        self.number(b.len());
        self.0.extend(b);
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn number(&mut self) -> Option<usize> {
        let (n, rest) = self.0.split_first_chunk()?;
        self.0 = rest;
        Some(u32::from_le_bytes(*n) as usize)
    }
    fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.number()?;
        let (b, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(b)
    }
    fn text(&mut self) -> Option<String> { String::from_utf8(self.bytes()?.to_vec()).ok() }
    fn many<T>(&mut self, one: impl Fn(&mut Self) -> Option<T>) -> Option<Vec<T>> { (0..self.number()?).map(|_| one(self)).collect() }
}

const MAGIC: usize = 0x656b_6146;

impl Network {
    pub fn save(&self) -> Vec<u8> {
        let mut w = Writer(Vec::new());
        w.number(MAGIC);
        w.number(self.slabs.len());
        for s in &self.slabs {
            for n in [s.role, s.data_type, s.scale.to_bits(), s.offset as u32, s.size.len() as u32] {
                w.number(n as usize);
            }
            s.size.iter().for_each(|n| w.number(*n as usize));
            w.bytes(&s.data);
        }
        w.number(self.steps.len());
        for s in &self.steps {
            w.bytes(s.kind.as_bytes());
            w.number(s.args.len());
            for (name, value) in &s.args {
                w.bytes(name.as_bytes());
                let (kind, n) = match value {
                    Value::Number(n) => (0, *n as usize),
                    Value::Slab(i) => (1, *i),
                };
                w.number(kind);
                w.number(n);
            }
            w.number(s.inputs.len());
            s.inputs.iter().for_each(|n| w.number(*n));
            w.number(s.output);
        }
        w.0
    }

    pub fn load(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        if r.number()? != MAGIC {
            return None;
        }
        let slabs = r.many(|r| {
            let (role, data_type, scale, offset) = (r.number()? as u32, r.number()? as u32, r.number()? as u32, r.number()? as i32);
            let size = r.many(|r| r.number().map(|n| n as u32))?;
            Some(Slab { role, data_type, scale: f32::from_bits(scale), offset, size, data: r.bytes()?.to_vec() })
        })?;
        let steps = r.many(|r| {
            let kind = r.text()?;
            let args = r.many(|r| {
                let (name, kind, n) = (r.text()?, r.number()?, r.number()?);
                Some((name, if kind == 0 { Value::Number(n as u32) } else { Value::Slab(n) }))
            })?;
            Some(Step { kind, args, inputs: r.many(Reader::number)?, output: r.number()? })
        })?;
        Some(Self { slabs, steps })
    }
}

// ---- running

/// A picture of small numbers, already without the offset their bytes have.
struct Values {
    size: [usize; 4],
    v: Vec<i16>,
}

impl Slab {
    fn count(&self) -> usize { self.size.iter().product::<u32>() as usize }
    fn size(&self) -> [usize; 4] { std::array::from_fn(|i| self.size.get(i).map_or(1, |n| *n as usize)) }

    fn read(&self, b: &[u8]) -> Values {
        let v = match self.data_type {
            t::S8 => b.iter().map(|b| i16::from(*b as i8) + self.offset as i16).collect(),
            _ => b.iter().map(|b| i16::from(*b) + self.offset as i16).collect(),
        };
        Values { size: self.size(), v }
    }

    /// The least and the most a value can be, without the offset.
    fn limits(&self) -> (f32, f32) {
        let (a, b) = if self.data_type == t::S8 { (-128, 127) } else { (0, 255) };
        ((a + self.offset) as f32, (b + self.offset) as f32)
    }
}

impl Network {
    fn number(&self, step: &Step, name: &str) -> u32 {
        match step.args.iter().find(|(n, _)| n == name) {
            Some((_, Value::Number(n))) => *n,
            _ => panic!("{} has no {name}", step.kind),
        }
    }

    fn list(&self, step: &Step, name: &str) -> Vec<usize> {
        match step.args.iter().find(|(n, _)| n == name) {
            Some((_, Value::Slab(i))) => self.slabs[*i].data.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize).collect(),
            _ => panic!("{} has no {name}", step.kind),
        }
    }

    /// # Safety
    /// Both have to be as big as the network's input and output.
    pub unsafe fn run(&self, from: *const u8, to: *mut u8) {
        let mut made: Vec<Option<Values>> = self.slabs.iter().map(|_| None).collect();
        for (i, s) in self.slabs.iter().enumerate() {
            match s.role {
                role::INPUT => made[i] = Some(s.read(std::slice::from_raw_parts(from, s.count()))),
                role::FIXED if s.data_type == t::S8 || s.data_type == t::U8 => made[i] = Some(s.read(&s.data)),
                _ => {}
            }
        }
        for (n, step) in self.steps.iter().enumerate() {
            let out = &self.slabs[step.output];
            let result = self.step(step, &made, out);
            assert_eq!(result.v.len(), out.count(), "step {n}, {}", step.kind);
            made[step.output] = Some(result);
            for i in &step.inputs {
                if self.slabs[*i].role != role::FIXED && !self.steps[n + 1..].iter().any(|s| s.inputs.contains(i)) {
                    made[*i] = None;
                }
            }
        }
        let (i, s) = self.slabs.iter().enumerate().find(|(_, s)| s.role == role::OUTPUT).expect("an output");
        let result = made[i].as_ref().expect("the output is made");
        let to = std::slice::from_raw_parts_mut(to, s.count());
        to.iter_mut().zip(&result.v).for_each(|(to, v)| *to = (i32::from(*v) - s.offset) as u8);
    }

    fn step(&self, step: &Step, made: &[Option<Values>], out: &Slab) -> Values {
        let input = |i: usize| made[step.inputs[i]].as_ref().expect("inputs are made before they're used");
        let scale = |i: usize| self.slabs[step.inputs[i]].scale / out.scale;
        let (low, high) = out.limits();
        let size = out.size();
        let fit = |v: f32| v.round_ties_even().clamp(low, high) as i16;
        let x = input(0);
        let [_, h, w, c] = x.size;
        let v = match step.kind.as_str() {
            "Conv2d" => {
                let (weights, bias) = (input(1), &self.slabs[step.inputs[2]]);
                let bias: Vec<i32> = bias.data.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
                assert_eq!(self.number(step, "group"), 1);
                let (stride, pad) = (self.list(step, "stride")[0], self.list(step, "pad_amount")[0]);
                let by = scale(0) * self.slabs[step.inputs[1]].scale;
                let mut v = vec![0i16; size.iter().product()];
                let row = size[2] * size[3];
                let half = size[1].div_ceil(2);
                std::thread::scope(|s| {
                    for (part, rows) in v.chunks_mut(half * row).enumerate() {
                        let bias = &bias;
                        s.spawn(move || {
                            let conv = Conv { x, weights, bias, stride, pad, by, low, high };
                            for (y, out) in rows.chunks_mut(row).enumerate() {
                                conv.row(part * half + y, out);
                            }
                        });
                    }
                });
                v
            }
            "Relu" => x.v.iter().map(|v| fit(f32::from(*v).max(0.0) * scale(0))).collect(),
            "Convert" => x.v.iter().map(|v| fit(f32::from(*v) * scale(0))).collect(),
            "ElementWiseAdd" => x.v.iter().zip(&input(1).v).map(|(a, b)| fit(f32::from(*a) * scale(0) + f32::from(*b) * scale(1))).collect(),
            "Concat" => {
                assert_eq!(self.number(step, "axis"), 3);
                let y = input(1);
                x.v.chunks_exact(c).zip(y.v.chunks_exact(y.size[3])).flat_map(|(a, b)| a.iter().map(|v| fit(f32::from(*v) * scale(0))).chain(b.iter().map(|v| fit(f32::from(*v) * scale(1))))).collect()
            }
            "StridedSlice" => {
                let r = self.list(step, "ranges");
                let mut v = Vec::with_capacity(out.count());
                for y in r[3]..r[4] {
                    for x_at in r[6]..r[7] {
                        let at = (y * w + x_at) * c;
                        v.extend(x.v[at + r[9]..at + r[10]].iter().map(|v| fit(f32::from(*v) * scale(0))));
                    }
                }
                v
            }
            "DepthToSpace" => {
                let (n, mode) = (self.list(step, "block_size")[0], self.number(step, "mode"));
                let deep = c / (n * n);
                let mut v = vec![0; out.count()];
                for (i, to) in v.iter_mut().enumerate() {
                    let (y, x_at, z) = (i / size[3] / size[2], i / size[3] % size[2], i % size[3]);
                    let part = y % n * n + x_at % n;
                    let from = if mode == 0 { part * deep + z } else { z * n * n + part };
                    *to = fit(f32::from(x.v[(y / n * w + x_at / n) * c + from]) * scale(0));
                }
                v
            }
            "Pad" => {
                let p = self.list(step, "pad_amount");
                let mut v = vec![0; out.count()];
                for y in 0..h {
                    for x_at in 0..w {
                        let (from, to) = ((y * w + x_at) * c, ((y + p[2]) * size[2] + x_at + p[4]) * c);
                        v[to..to + c].iter_mut().zip(&x.v[from..from + c]).for_each(|(to, v)| *to = fit(f32::from(*v) * scale(0)));
                    }
                }
                v
            }
            other => panic!("a step that isn't known: {other}"),
        };
        Values { size, v }
    }
}

#[derive(Clone, Copy)]
struct Conv<'a> {
    x: &'a Values,
    /// By row, column, input and output.
    weights: &'a Values,
    bias: &'a [i32],
    stride: usize,
    pad: usize,
    by: f32,
    low: f32,
    high: f32,
}

impl Conv<'_> {
    fn row(&self, y: usize, out: &mut [i16]) {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            return unsafe { self.row_fast(y, out) };
        }
        self.row_any(y, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn row_fast(&self, y: usize, out: &mut [i16]) { self.row_any(y, out) }

    #[inline(always)]
    fn row_any(&self, y: usize, out: &mut [i16]) {
        let ([_, h, w, c], [kh, kw, _, n]) = (self.x.size, self.weights.size);
        let mut sum = vec![0i32; n];
        for (x, out) in out.chunks_exact_mut(n).enumerate() {
            sum.copy_from_slice(self.bias);
            for ky in 0..kh {
                let Some(row) = (y * self.stride + ky).checked_sub(self.pad).filter(|r| *r < h) else { continue };
                for kx in 0..kw {
                    let Some(column) = (x * self.stride + kx).checked_sub(self.pad).filter(|r| *r < w) else { continue };
                    let from = &self.x.v[(row * w + column) * c..][..c];
                    let weights = &self.weights.v[(ky * kw + kx) * c * n..][..c * n];
                    for (v, weights) in from.iter().zip(weights.chunks_exact(n)) {
                        if *v != 0 {
                            sum.iter_mut().zip(weights).for_each(|(s, w)| *s += i32::from(*v) * i32::from(*w));
                        }
                    }
                }
            }
            out.iter_mut().zip(&sum).for_each(|(o, s)| *o = (*s as f32 * self.by).round_ties_even().clamp(self.low, self.high) as i16);
        }
    }
}
