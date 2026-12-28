//! The language model: a small character-level transformer with 8-bit weights.
//! `forward::<true>` runs the same arithmetic as `forward::<false>` and also
//! checks every matrix multiplication with one extra sum.
use crate::hash;
use std::io::Read;
use std::os::unix::fs::FileExt;

pub const BLOCK: usize = 4096;
/// A detected error. The caller repairs memory and redoes the work.
#[derive(Debug)]
pub struct Fault;

/// Where one 8-bit matrix sits inside the raw model file.
#[derive(Clone, Copy)]
#[repr(C)]
struct Mat { off: usize, rows: usize, cols: usize, colsum: usize, scale: f64 }

#[repr(C)]
pub struct Model {
    raw: Vec<u64>, // the model file, byte for byte
    block_hash: Vec<u64>,
    mats: Vec<Mat>,
    colsum: Vec<i32>, // sum of each column, for the multiplication check
    norms: Vec<f32>,
    vocab_bytes: Vec<u8>,
    len: usize,
    pub vocab: usize, pub dim: usize, pub hidden: usize,
    pub layers: usize, pub heads: usize, pub ctx: usize,
}

pub struct Kv { data: Vec<f32>, hash: Vec<u64> }

/// Scratch space, rewritten on every step.
pub struct Scratch {
    x: Vec<f32>, n: Vec<f32>, q: Vec<f32>, k: Vec<f32>, v: Vec<f32>, a: Vec<f32>,
    h: Vec<f32>, o: Vec<f32>, w: Vec<f32>, xq: Vec<i8>, pub logits: Vec<f32>,
}

fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(&a, &b)| (a as i16 * b as i16) as i32).sum()
}
fn dot_f(a: &[f32], b: &[f32]) -> f32 {
    let mut l = [0f32; 8];
    for (a, b) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 { l[i] += a[i] * b[i]; }
    }
    l.iter().sum()
}
fn rms(out: &mut [f32], x: &[f32], g: &[f32]) {
    let s = 1.0 / (dot_f(x, x) / x.len() as f32 + 1e-5).sqrt();
    for i in 0..out.len() { out[i] = x[i] * s * g[i]; }
}

/// The sizes in a model file, accepted only if the file length fits them.
#[derive(Clone, Copy)]
pub struct Dims { pub vocab: usize, pub dim: usize, pub hidden: usize, pub layers: usize, pub heads: usize, pub ctx: usize }

impl Dims {
    pub fn parse(file: &[u8]) -> Option<Dims> {
        if file.len() < 32 || &file[..4] != b"RADM" { return None; }
        let u = |i: usize| u32::from_le_bytes(file[4 + i * 4..8 + i * 4].try_into().unwrap()) as usize;
        let d = Dims { vocab: u(1), dim: u(2), hidden: u(3), layers: u(4), heads: u(5), ctx: u(6) };
        if u(0) != 1 || (1..7).any(|i| u(i) == 0 || u(i) > 1 << 16) || d.dim % d.heads != 0 || d.dim / d.heads % 8 != 0 { return None; }
        let layer = 4 * d.dim * d.dim + 2 * d.dim * d.hidden + 24 + 8 * d.dim;
        let need = 32 + d.vocab + (d.vocab + d.ctx) * d.dim + 8 + d.layers * layer + 4 * d.dim;
        (need == file.len()).then_some(d)
    }
}

impl Model {
    /// Load a model. With `want`, the copy in memory must have that fingerprint
    /// after everything has been derived from it.
    pub fn load(path: &str, want: Option<u64>) -> std::io::Result<Model> {
        let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not a valid model file");
        let mut f = std::fs::File::open(path)?;
        let len = f.metadata()?.len() as usize;
        let mut raw = vec![0u64; len.div_ceil(8)];
        f.read_exact(unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr() as *mut u8, len) })?;
        let file = unsafe { std::slice::from_raw_parts(raw.as_ptr() as *const u8, len) };
        let Dims { vocab, dim, hidden, layers, heads, ctx } = Dims::parse(file).ok_or_else(bad)?;
        let block_hash = file.chunks(BLOCK).map(hash::bytes).collect();
        let vocab_bytes = file[32..32 + vocab].to_vec();
        let mut m = Model { raw, block_hash, mats: vec![], colsum: vec![], norms: vec![], vocab_bytes, len, vocab, dim, hidden, layers, heads, ctx };
        let mut p = 32 + vocab;
        m.mat(&mut p, vocab, dim);
        m.mat(&mut p, ctx, dim);
        for _ in 0..layers {
            m.norm(&mut p);
            for _ in 0..4 { m.mat(&mut p, dim, dim); }
            m.norm(&mut p);
            m.mat(&mut p, hidden, dim);
            m.mat(&mut p, dim, hidden);
        }
        m.norm(&mut p);
        if want.is_some_and(|h| h != hash::bytes(m.bytes())) { return Err(bad()); }
        Ok(m)
    }
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.raw.as_ptr() as *const u8, self.len) }
    }
    fn f32_at(&self, p: usize) -> f32 { f32::from_le_bytes(self.bytes()[p..p + 4].try_into().unwrap()) }
    fn norm(&mut self, p: &mut usize) {
        for i in 0..self.dim { let v = self.f32_at(*p + i * 4); self.norms.push(v); }
        *p += self.dim * 4;
    }
    fn mat(&mut self, p: &mut usize, rows: usize, cols: usize) {
        let m = Mat { off: *p + 4, rows, cols, colsum: self.colsum.len(), scale: self.f32_at(*p) as f64 };
        let mut sums = vec![0i32; cols];
        for r in 0..rows { for (s, &w) in sums.iter_mut().zip(self.row(&m, r)) { *s += w as i32; } }
        self.colsum.extend(sums);
        self.mats.push(m);
        *p += 4 + rows * cols;
    }
    #[inline(always)]
    fn row(&self, m: &Mat, r: usize) -> &[i8] {
        let b = &self.bytes()[m.off + r * m.cols..m.off + (r + 1) * m.cols];
        unsafe { std::slice::from_raw_parts(b.as_ptr() as *const i8, b.len()) }
    }
    pub fn encode(&self, byte: u8) -> Option<usize> { self.vocab_bytes.iter().position(|&b| b == byte) }
    pub fn decode(&self, t: usize) -> u8 { self.vocab_bytes[t] }

    /// Fingerprint of everything that must never change, apart from the weights.
    pub fn control_hash(&self) -> u64 {
        let me = unsafe { std::slice::from_raw_parts(self as *const _ as *const u8, std::mem::size_of::<Model>()) };
        [hash::bytes(me), hash::of(&self.block_hash), hash::of(&self.mats), hash::of(&self.colsum),
         hash::of(&self.norms), hash::bytes(&self.vocab_bytes)].iter().fold(0, |h, &x| hash::step(h, x))
    }
    /// Check all weight blocks; reload damaged ones from disk. Returns blocks fixed.
    pub fn scrub(&mut self, path: &str) -> Result<usize, Fault> {
        let mut fixed = 0;
        for b in 0..self.block_hash.len() {
            let r = b * BLOCK..((b + 1) * BLOCK).min(self.len);
            if hash::bytes(&self.bytes()[r.clone()]) == self.block_hash[b] { continue; }
            let mut buf = [0u8; BLOCK];
            let buf = &mut buf[..r.len()];
            std::fs::File::open(path).and_then(|f| f.read_exact_at(buf, r.start as u64)).map_err(|_| Fault)?;
            if hash::bytes(buf) != self.block_hash[b] { return Err(Fault); }
            unsafe { std::ptr::copy_nonoverlapping(buf.as_ptr(), (self.raw.as_mut_ptr() as *mut u8).add(r.start), r.len()) };
            fixed += 1;
        }
        Ok(fixed)
    }

    /// out = W * x in whole numbers. With C, the sum of the outputs must equal
    /// (column sums) * x exactly; otherwise something was damaged.
    fn mul<const C: bool>(&self, id: usize, x: &[f32], xq: &mut [i8], out: &mut [f32]) -> Result<(), Fault> {
        let m = &self.mats[id];
        let max = x.iter().fold(0f32, |a, &v| a.max(v.abs()));
        let inv = if max > 0.0 { 127.0 / max } else { 0.0 };
        let xq = &mut xq[..m.cols];
        for (q, &v) in xq.iter_mut().zip(x) { *q = (v * inv).round_ties_even() as i8; }
        let s = (m.scale * max as f64 / 127.0) as f32;
        let mut total = 0i64;
        for r in 0..m.rows {
            let y = dot_i8(self.row(m, r), xq);
            if C { total += y as i64; }
            out[r] = y as f32 * s;
        }
        if C {
            let want: i64 = self.colsum[m.colsum..m.colsum + m.cols].iter().zip(xq.iter()).map(|(&c, &x)| c as i64 * x as i64).sum();
            if want != total { return Err(Fault); }
        }
        Ok(())
    }

    /// Run one token at position `pos`: writes that position's conversation
    /// memory, and the next-token scores when `logits` is set.
    pub fn forward<const C: bool>(&self, kv: &mut Kv, s: &mut Scratch, tok: usize, pos: usize, logits: bool) -> Result<(), Fault> {
        let d = self.dim;
        let hd = d / self.heads;
        let (te, pe) = (&self.mats[0], &self.mats[1]);
        for ((x, &t), &p) in s.x.iter_mut().zip(self.row(te, tok)).zip(self.row(pe, pos)) {
            *x = t as f32 * te.scale as f32 + p as f32 * pe.scale as f32;
        }
        for l in 0..self.layers {
            let b = 2 + l * 6;
            rms(&mut s.n, &s.x, &self.norms[2 * l * d..(2 * l + 1) * d]);
            self.mul::<C>(b, &s.n, &mut s.xq, &mut s.q)?;
            self.mul::<C>(b + 1, &s.n, &mut s.xq, &mut s.k)?;
            self.mul::<C>(b + 2, &s.n, &mut s.xq, &mut s.v)?;
            let (kb, vb) = (2 * l * self.ctx, (2 * l + 1) * self.ctx);
            for (base, src) in [(kb, &s.k), (vb, &s.v)] {
                if C { kv.hash[base + pos] = hash::of(src); } // fingerprint first, then store
                kv.data[(base + pos) * d..(base + pos + 1) * d].copy_from_slice(src);
            }
            s.a.fill(0.0);
            let k = 1.0 / (hd as f32).sqrt();
            for h in 0..self.heads {
                let r = h * hd..(h + 1) * hd;
                let mut top = f32::MIN;
                for p in 0..=pos {
                    let o = (kb + p) * d;
                    s.w[p] = dot_f(&s.q[r.clone()], &kv.data[o + r.start..o + r.end]) * k;
                    top = top.max(s.w[p]);
                }
                let mut sum = 0.0;
                for w in &mut s.w[..=pos] { *w = (*w - top).exp(); sum += *w; }
                for p in 0..=pos {
                    let (w, o) = (s.w[p] / sum, (vb + p) * d);
                    for (a, v) in s.a[r.clone()].iter_mut().zip(&kv.data[o + r.start..o + r.end]) { *a += w * v; }
                }
            }
            self.mul::<C>(b + 3, &s.a, &mut s.xq, &mut s.o)?;
            for (x, o) in s.x.iter_mut().zip(&s.o) { *x += o; }
            rms(&mut s.n, &s.x, &self.norms[(2 * l + 1) * d..(2 * l + 2) * d]);
            self.mul::<C>(b + 4, &s.n, &mut s.xq, &mut s.h)?;
            for h in &mut s.h { *h = h.max(0.0); }
            self.mul::<C>(b + 5, &s.h, &mut s.xq, &mut s.o)?;
            for (x, o) in s.x.iter_mut().zip(&s.o) { *x += o; }
        }
        if logits {
            rms(&mut s.n, &s.x, &self.norms[2 * self.layers * d..]);
            self.mul::<C>(0, &s.n, &mut s.xq, &mut s.logits)?;
        }
        Ok(())
    }
}

impl Kv {
    pub fn new(m: &Model) -> Kv {
        let n = m.layers * 2 * m.ctx;
        Kv { data: vec![0.0; n * m.dim], hash: vec![0; n] }
    }
    /// First position before `upto` whose stored numbers no longer match.
    pub fn first_bad(&self, m: &Model, from: usize, upto: usize) -> Option<usize> {
        (from..upto).find(|&p| (0..m.layers * 2).any(|t| {
            let i = t * m.ctx + p;
            hash::of(&self.data[i * m.dim..(i + 1) * m.dim]) != self.hash[i]
        }))
    }
}
impl Scratch {
    pub fn new(m: &Model) -> Scratch {
        let z = |n| vec![0f32; n];
        let d = m.dim;
        Scratch { x: z(d), n: z(d), q: z(d), k: z(d), v: z(d), a: z(d), h: z(m.hidden), o: z(d), w: z(m.ctx),
                  xq: vec![0; m.hidden.max(d)], logits: z(m.vocab) }
    }
    /// Always the top-scoring token, so a redo gives the same answer.
    pub fn best(&self) -> usize {
        let mut b = 0;
        for i in 1..self.logits.len() { if self.logits[i] > self.logits[b] { b = i; } }
        b
    }
}
