//! Dense f32 tensors with reverse-mode automatic differentiation.
//!
//! Rattle has no crate registry, so this replaces candle. A `Tape` records
//! each operation of one forward pass; `Tape::backward` walks it in reverse
//! and returns the gradient of every parameter that the pass used.
//!
//! Every value is a row-major matrix `[rows, cols]`. A batch of sequences
//! `[B, N, d]` is stored as `[B·N, d]`, and operations that need the batch
//! structure take `B` explicitly. The heavy operations (matmul, attention,
//! layer norm, GELU, cross-entropy) are fused kernels with hand-written
//! backward passes, split across threads by rows or by batch.

use std::rc::Rc;

use crate::rng::Rng;

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

pub enum Init {
    Normal(f64),
    Uniform(f64),
    Const(f32),
}

/// Trainable parameters of one model, each a `[rows, cols]` matrix.
pub struct Params {
    pub vals: Vec<Vec<f32>>,
    pub shapes: Vec<(usize, usize)>,
    pub names: Vec<String>,
    /// Worker threads for the kernels.
    pub threads: usize,
}

impl Params {
    pub fn new() -> Params {
        let threads = match std::thread::available_parallelism() {
            Ok(n) => n.get(),
            Err(_) => 1,
        };
        Params { vals: Vec::new(), shapes: Vec::new(), names: Vec::new(), threads }
    }

    pub fn add(&mut self, name: &str, rows: usize, cols: usize, init: Init, rng: &mut Rng) -> usize {
        let n = rows * cols;
        let mut v = vec![0f32; n];
        for x in v.iter_mut() {
            *x = match init {
                Init::Normal(std) => (rng.normal() * std) as f32,
                Init::Uniform(b) => rng.uniform(-b, b) as f32,
                Init::Const(c) => c,
            };
        }
        self.vals.push(v);
        self.shapes.push((rows, cols));
        self.names.push(name.to_string());
        self.vals.len() - 1
    }

    pub fn len(&self) -> usize {
        self.vals.len()
    }

    /// Total number of scalar parameters.
    pub fn count(&self) -> usize {
        self.vals.iter().map(|v| v.len()).sum()
    }
}

/// Gradients, indexed like `Params::vals`; `None` for unused parameters.
pub type Grads = Vec<Option<Vec<f32>>>;

// ---------------------------------------------------------------------------
// Parallel helpers
// ---------------------------------------------------------------------------

/// Run `f(first_row, rows)` over `out`, split into contiguous runs of rows of
/// `row_len` values, one run per thread. Small jobs run on the calling thread.
pub fn par_rows<T: Send, F: Fn(usize, &mut [T]) + Sync>(nt: usize, out: &mut [T], row_len: usize, work_per_row: usize, f: F) {
    if row_len == 0 || out.is_empty() {
        return;
    }
    let rows = out.len() / row_len;
    let t = if nt < rows { nt } else { rows };
    if t <= 1 || rows * work_per_row < (1 << 16) {
        f(0, out);
        return;
    }
    let per = (rows + t - 1) / t;
    std::thread::scope(|s| {
        let f = &f;
        let mut first = 0;
        for chunk in out.chunks_mut(per * row_len) {
            let start = first;
            first += per;
            s.spawn(move || f(start, chunk));
        }
    });
}

/// Like `par_rows`, for two outputs split by the same units (e.g. batches).
fn par_rows2<F: Fn(usize, &mut [f32], &mut [f32]) + Sync>(
    nt: usize,
    units: usize,
    a: &mut [f32],
    a_len: usize,
    c: &mut [f32],
    c_len: usize,
    work_per_unit: usize,
    f: F,
) {
    if units == 0 {
        return;
    }
    let t = if nt < units { nt } else { units };
    if t <= 1 || units * work_per_unit < (1 << 16) {
        f(0, a, c);
        return;
    }
    let per = (units + t - 1) / t;
    std::thread::scope(|s| {
        let f = &f;
        let mut first = 0;
        for (ca, cc) in a.chunks_mut(per * a_len).zip(c.chunks_mut(per * c_len)) {
            let start = first;
            first += per;
            s.spawn(move || f(start, ca, cc));
        }
    });
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

/// `x[m, k] · w[k, n]`, optionally plus a bias row `[n]`.
pub fn matmul(nt: usize, x: &[f32], w: &[f32], bias: Option<&[f32]>, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    par_rows(nt, &mut out, n, k * n, |r0, chunk| {
        let rows = chunk.len() / n;
        for r in 0..rows {
            let orow = &mut chunk[r * n..(r + 1) * n];
            if let Some(b) = bias {
                orow.copy_from_slice(b);
            }
            let xr = &x[(r0 + r) * k..(r0 + r + 1) * k];
            for (i, &a) in xr.iter().enumerate() {
                if a != 0.0 {
                    let wr = &w[i * n..(i + 1) * n];
                    for (o, &b) in orow.iter_mut().zip(wr.iter()) {
                        *o += a * b;
                    }
                }
            }
        }
    });
    out
}

/// `xᵀ · y` for `x[m, k]`, `y[m, n]`: a `[k, n]` result, split by its rows.
pub fn matmul_tn(nt: usize, x: &[f32], y: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; k * n];
    par_rows(nt, &mut out, n, m * n, |i0, chunk| {
        let ni = chunk.len() / n;
        for mm in 0..m {
            let xr = &x[mm * k + i0..mm * k + i0 + ni];
            let yr = &y[mm * n..(mm + 1) * n];
            for (ii, &a) in xr.iter().enumerate() {
                if a != 0.0 {
                    let orow = &mut chunk[ii * n..(ii + 1) * n];
                    for (o, &b) in orow.iter_mut().zip(yr.iter()) {
                        *o += a * b;
                    }
                }
            }
        }
    });
    out
}

pub fn transpose(w: &[f32], r: usize, c: usize) -> Vec<f32> {
    let mut t = vec![0f32; r * c];
    for i in 0..r {
        for j in 0..c {
            t[j * r + i] = w[i * c + j];
        }
    }
    t
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d += s;
    }
}

/// The error function, |error| < 1.5e-7 (Abramowitz and Stegun 7.1.26).
pub fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs() as f64;
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    let y = 1.0 - poly * (-x * x).exp();
    sign * y as f32
}

const INV_SQRT2: f32 = 0.70710678;
const INV_SQRT_2PI: f32 = 0.39894228;

/// A fixed `[r, c]` matrix with its transpose, applied along the sequence axis.
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub v: Vec<f32>,
    pub t: Vec<f32>,
}

impl Mat {
    pub fn new(v: Vec<f32>, r: usize, c: usize) -> Mat {
        let t = transpose(&v, r, c);
        Mat { r, c, v, t }
    }
}

/// For each batch `b`, `m · x_b` with `x_b` of shape `[m.c, d]`.
pub fn seq_mix(nt: usize, m: &[f32], mr: usize, mc: usize, x: &[f32], b: usize, d: usize) -> Vec<f32> {
    let mut out = vec![0f32; b * mr * d];
    par_rows(nt, &mut out, mr * d, mr * mc * d, |b0, chunk| {
        let nb = chunk.len() / (mr * d);
        for bb in 0..nb {
            let xb = &x[(b0 + bb) * mc * d..(b0 + bb + 1) * mc * d];
            let ob = &mut chunk[bb * mr * d..(bb + 1) * mr * d];
            for i in 0..mr {
                let orow = &mut ob[i * d..(i + 1) * d];
                let mrow = &m[i * mc..(i + 1) * mc];
                for (j, &a) in mrow.iter().enumerate() {
                    if a != 0.0 {
                        let xr = &xb[j * d..(j + 1) * d];
                        for (o, &v) in orow.iter_mut().zip(xr.iter()) {
                            *o += a * v;
                        }
                    }
                }
            }
        }
    });
    out
}

/// Which keys each query may attend to: `keys[i]` is a list of half-open
/// ranges of key positions. Block-sparse patterns cost only what they keep.
pub struct Pattern {
    pub n: usize,
    pub keys: Vec<Vec<(usize, usize)>>,
    /// offs[i] = number of (query, key) pairs before query i; offs[n] = total.
    pub offs: Vec<usize>,
}

impl Pattern {
    pub fn from_ranges(keys: Vec<Vec<(usize, usize)>>) -> Pattern {
        let n = keys.len();
        let mut offs = vec![0usize; n + 1];
        for i in 0..n {
            let cnt: usize = keys[i].iter().map(|&(s, e)| e - s).sum();
            offs[i + 1] = offs[i] + cnt;
        }
        Pattern { n, keys, offs }
    }

    /// Every query sees every key.
    pub fn dense(n: usize) -> Pattern {
        Pattern::from_ranges((0..n).map(|_| vec![(0, n)]).collect())
    }

    /// Build from a "may attend" predicate.
    pub fn from_fn<F: Fn(usize, usize) -> bool>(n: usize, allow: F) -> Pattern {
        let mut keys = Vec::with_capacity(n);
        for i in 0..n {
            let mut rs: Vec<(usize, usize)> = Vec::new();
            let mut j = 0;
            while j < n {
                if allow(i, j) {
                    let s = j;
                    while j < n && allow(i, j) {
                        j += 1;
                    }
                    rs.push((s, j));
                } else {
                    j += 1;
                }
            }
            keys.push(rs);
        }
        Pattern::from_ranges(keys)
    }

    pub fn total(&self) -> usize {
        self.offs[self.n]
    }
}

/// Multi-head attention over `qkv[B·N, 3·dim]` (rows are `[q | k | v]`).
/// Returns the output `[B·N, dim]` and the attention probabilities.
fn attn_forward(nt: usize, qkv: &[f32], b: usize, dim: usize, heads: usize, pat: &Pattern) -> (Vec<f32>, Vec<f32>) {
    let n = pat.n;
    let hd = dim / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let tot = pat.total();
    let mut out = vec![0f32; b * n * dim];
    let mut probs = vec![0f32; b * heads * tot];
    par_rows2(nt, b, &mut out, n * dim, &mut probs, heads * tot, heads * tot * hd * 2, |b0, oc, pc| {
        let nb = oc.len() / (n * dim);
        for bb in 0..nb {
            let src = &qkv[(b0 + bb) * n * 3 * dim..(b0 + bb + 1) * n * 3 * dim];
            let ob = &mut oc[bb * n * dim..(bb + 1) * n * dim];
            let pb = &mut pc[bb * heads * tot..(bb + 1) * heads * tot];
            for h in 0..heads {
                let ph = &mut pb[h * tot..(h + 1) * tot];
                for i in 0..n {
                    let q = &src[i * 3 * dim + h * hd..i * 3 * dim + h * hd + hd];
                    let ps = &mut ph[pat.offs[i]..pat.offs[i + 1]];
                    let mut idx = 0;
                    let mut mx = f32::NEG_INFINITY;
                    for &(s, e) in pat.keys[i].iter() {
                        for j in s..e {
                            let kj = &src[j * 3 * dim + dim + h * hd..j * 3 * dim + dim + h * hd + hd];
                            let mut dot = 0f32;
                            for (a, c) in q.iter().zip(kj.iter()) {
                                dot += a * c;
                            }
                            let sc = dot * scale;
                            ps[idx] = sc;
                            if sc > mx {
                                mx = sc;
                            }
                            idx += 1;
                        }
                    }
                    let mut sum = 0f32;
                    for p in ps.iter_mut() {
                        *p = (*p - mx).exp();
                        sum += *p;
                    }
                    let inv = 1.0 / sum;
                    for p in ps.iter_mut() {
                        *p *= inv;
                    }
                    let o = &mut ob[i * dim + h * hd..i * dim + h * hd + hd];
                    let mut idx = 0;
                    for &(s, e) in pat.keys[i].iter() {
                        for j in s..e {
                            let p = ps[idx];
                            let vj = &src[j * 3 * dim + 2 * dim + h * hd..j * 3 * dim + 2 * dim + h * hd + hd];
                            for (oo, &vv) in o.iter_mut().zip(vj.iter()) {
                                *oo += p * vv;
                            }
                            idx += 1;
                        }
                    }
                }
            }
        }
    });
    (out, probs)
}

/// Gradient of `attn_forward` with respect to `qkv`.
fn attn_backward(nt: usize, qkv: &[f32], probs: &[f32], g: &[f32], b: usize, dim: usize, heads: usize, pat: &Pattern) -> Vec<f32> {
    let n = pat.n;
    let hd = dim / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let tot = pat.total();
    let mut dqkv = vec![0f32; b * n * 3 * dim];
    par_rows(nt, &mut dqkv, n * 3 * dim, heads * tot * hd * 4, |b0, chunk| {
        let nb = chunk.len() / (n * 3 * dim);
        let mut dp: Vec<f32> = Vec::new();
        let mut dq = vec![0f32; hd];
        for bb in 0..nb {
            let bi = b0 + bb;
            let src = &qkv[bi * n * 3 * dim..(bi + 1) * n * 3 * dim];
            let gb = &g[bi * n * dim..(bi + 1) * n * dim];
            let pb = &probs[bi * heads * tot..(bi + 1) * heads * tot];
            let db = &mut chunk[bb * n * 3 * dim..(bb + 1) * n * 3 * dim];
            for h in 0..heads {
                let ph = &pb[h * tot..(h + 1) * tot];
                for i in 0..n {
                    let ps = &ph[pat.offs[i]..pat.offs[i + 1]];
                    let go = &gb[i * dim + h * hd..i * dim + h * hd + hd];
                    let qoff = i * 3 * dim + h * hd;
                    dp.clear();
                    let mut s = 0f32;
                    let mut idx = 0;
                    for &(ks, ke) in pat.keys[i].iter() {
                        for j in ks..ke {
                            let vj = &src[j * 3 * dim + 2 * dim + h * hd..j * 3 * dim + 2 * dim + h * hd + hd];
                            let mut dot = 0f32;
                            for (a, c) in go.iter().zip(vj.iter()) {
                                dot += a * c;
                            }
                            dp.push(dot);
                            s += ps[idx] * dot;
                            idx += 1;
                        }
                    }
                    for x in dq.iter_mut() {
                        *x = 0.0;
                    }
                    let mut idx = 0;
                    for &(ks, ke) in pat.keys[i].iter() {
                        for j in ks..ke {
                            let p = ps[idx];
                            let ds = p * (dp[idx] - s) * scale;
                            let koff = j * 3 * dim + dim + h * hd;
                            let voff = j * 3 * dim + 2 * dim + h * hd;
                            for t in 0..hd {
                                dq[t] += ds * src[koff + t];
                                db[koff + t] += ds * src[qoff + t];
                                db[voff + t] += p * go[t];
                            }
                            idx += 1;
                        }
                    }
                    for t in 0..hd {
                        db[qoff + t] += dq[t];
                    }
                }
            }
        }
    });
    dqkv
}

/// Row-wise log-softmax pieces: per-row log-sum-exp and the softmax.
fn softmax_rows(nt: usize, x: &[f32], c: usize) -> (Vec<f32>, Vec<f32>) {
    let mut probs = vec![0f32; x.len()];
    par_rows(nt, &mut probs, c, c * 4, |r0, chunk| {
        let rows = chunk.len() / c;
        for r in 0..rows {
            let xr = &x[(r0 + r) * c..(r0 + r + 1) * c];
            let pr = &mut chunk[r * c..(r + 1) * c];
            let mut mx = f32::NEG_INFINITY;
            for &v in xr.iter() {
                if v > mx {
                    mx = v;
                }
            }
            let mut sum = 0f32;
            for (p, &v) in pr.iter_mut().zip(xr.iter()) {
                *p = (v - mx).exp();
                sum += *p;
            }
            let inv = 1.0 / sum;
            for p in pr.iter_mut() {
                *p *= inv;
            }
        }
    });
    let rows = x.len() / c;
    let mut lse = vec![0f32; rows];
    for r in 0..rows {
        let xr = &x[r * c..(r + 1) * c];
        let mut mx = f32::NEG_INFINITY;
        for &v in xr.iter() {
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0f64;
        for &v in xr.iter() {
            sum += ((v - mx) as f64).exp();
        }
        lse[r] = mx + sum.ln() as f32;
    }
    (lse, probs)
}

/// Per-row `-log softmax(x)[target]` (no gradient; for evaluation).
pub fn nll_rows(x: &[f32], c: usize, targets: &[u32]) -> Vec<f32> {
    let rows = x.len() / c;
    let mut out = vec![0f32; rows];
    for r in 0..rows {
        let xr = &x[r * c..(r + 1) * c];
        let mut mx = f32::NEG_INFINITY;
        for &v in xr.iter() {
            if v > mx {
                mx = v;
            }
        }
        let mut sum = 0f64;
        for &v in xr.iter() {
            sum += ((v - mx) as f64).exp();
        }
        out[r] = mx + sum.ln() as f32 - xr[targets[r] as usize];
    }
    out
}

/// Softmax of each row (no gradient; for sampling).
pub fn softmax_plain(nt: usize, x: &[f32], c: usize) -> Vec<f32> {
    softmax_rows(nt, x, c).1
}

fn norm_row_stats(xr: &[f32], eps: f32) -> (f32, f32) {
    let d = xr.len() as f32;
    let mut mean = 0f32;
    for &v in xr.iter() {
        mean += v;
    }
    mean /= d;
    let mut var = 0f32;
    for &v in xr.iter() {
        var += (v - mean) * (v - mean);
    }
    var /= d;
    (mean, 1.0 / (var + eps).sqrt())
}

// ---------------------------------------------------------------------------
// The tape
// ---------------------------------------------------------------------------

/// A node of the tape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Id(pub usize);

enum Op {
    Const,
    Linear { x: Id, w: usize, b: usize },
    Embed { table: usize, ids: Vec<u32> },
    ParamRows { p: usize, start: usize },
    Add(Id, Id),
    Sub(Id, Id),
    /// x + y, where row i of x gets row (i mod rows(y)) of y.
    AddTiled(Id, Id),
    Scale(Id, f32),
    MaskRows(Id, Vec<f32>),
    Norm { x: Id, g: usize, b: usize },
    Gelu(Id),
    Dropout(Id, Vec<f32>),
    Attn { qkv: Id, b: usize, heads: usize, pat: Rc<Pattern>, probs: Vec<f32> },
    SeqMix { x: Id, m: Rc<Mat>, b: usize },
    Cat { parts: Vec<Id>, b: usize },
    Narrow { x: Id, b: usize, n: usize, start: usize },
    Nll { logits: Id, targets: Vec<u32>, w: Vec<f32>, probs: Vec<f32> },
    Mse(Id, Id),
}

struct Node {
    v: Vec<f32>,
    r: usize,
    c: usize,
    /// Whether a gradient has to flow through this node.
    need: bool,
    op: Op,
}

pub const NORM_EPS: f32 = 1e-5;

pub struct Tape<'p> {
    pub ps: &'p Params,
    nodes: Vec<Node>,
    /// Record what backward needs (training); otherwise forward only.
    pub grad: bool,
    /// Dropout is active.
    pub train: bool,
    pub rng: Rng,
    nt: usize,
}

impl<'p> Tape<'p> {
    pub fn new(ps: &'p Params, grad: bool, train: bool, rng: Rng) -> Tape<'p> {
        Tape { ps, nodes: Vec::new(), grad, train, rng, nt: ps.threads }
    }

    pub fn threads(&self) -> usize {
        self.nt
    }

    pub fn val(&self, x: Id) -> &[f32] {
        &self.nodes[x.0].v
    }

    pub fn take_val(&mut self, x: Id) -> Vec<f32> {
        std::mem::take(&mut self.nodes[x.0].v)
    }

    pub fn shape(&self, x: Id) -> (usize, usize) {
        (self.nodes[x.0].r, self.nodes[x.0].c)
    }

    pub fn scalar(&self, x: Id) -> f32 {
        self.nodes[x.0].v[0]
    }

    fn needs(&self, x: Id) -> bool {
        self.nodes[x.0].need
    }

    fn push(&mut self, v: Vec<f32>, r: usize, c: usize, need: bool, op: Op) -> Id {
        debug_assert_eq!(v.len(), r * c);
        let need = need && self.grad;
        let op = if need { op } else { Op::Const };
        self.nodes.push(Node { v, r, c, need, op });
        Id(self.nodes.len() - 1)
    }

    pub fn constant(&mut self, v: Vec<f32>, r: usize, c: usize) -> Id {
        self.push(v, r, c, false, Op::Const)
    }

    /// A copy of `x` through which no gradient flows (stop-gradient).
    pub fn detach(&mut self, x: Id) -> Id {
        let (r, c) = self.shape(x);
        let v = self.nodes[x.0].v.clone();
        self.constant(v, r, c)
    }

    /// `x · W + b` with `W` of shape `[in, out]` and `b` of shape `[1, out]`.
    pub fn linear(&mut self, x: Id, w: usize, b: usize) -> Id {
        let (m, k) = self.shape(x);
        let (k2, n) = self.ps.shapes[w];
        assert_eq!(k, k2, "linear: input width {k} but weight is {k2}×{n}");
        let v = matmul(self.nt, self.val(x), &self.ps.vals[w], Some(&self.ps.vals[b]), m, k, n);
        self.push(v, m, n, true, Op::Linear { x, w, b })
    }

    /// Rows `ids` of an embedding table.
    pub fn embed(&mut self, table: usize, ids: &[u32]) -> Id {
        let (rows, d) = self.ps.shapes[table];
        let t = &self.ps.vals[table];
        let mut v = vec![0f32; ids.len() * d];
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            assert!(id < rows, "embedding id {id} out of range {rows}");
            v[r * d..(r + 1) * d].copy_from_slice(&t[id * d..(id + 1) * d]);
        }
        self.push(v, ids.len(), d, true, Op::Embed { table, ids: ids.to_vec() })
    }

    /// Rows `start..start+n` of a parameter matrix.
    pub fn param_rows(&mut self, p: usize, start: usize, n: usize) -> Id {
        let (_, c) = self.ps.shapes[p];
        let v = self.ps.vals[p][start * c..(start + n) * c].to_vec();
        self.push(v, n, c, true, Op::ParamRows { p, start })
    }

    pub fn add(&mut self, a: Id, b: Id) -> Id {
        assert_eq!(self.shape(a), self.shape(b), "add: shapes differ");
        let mut v = self.val(a).to_vec();
        add_into(&mut v, self.val(b));
        let (r, c) = self.shape(a);
        let need = self.needs(a) || self.needs(b);
        self.push(v, r, c, need, Op::Add(a, b))
    }

    pub fn sub(&mut self, a: Id, b: Id) -> Id {
        assert_eq!(self.shape(a), self.shape(b), "sub: shapes differ");
        let mut v = self.val(a).to_vec();
        for (x, &y) in v.iter_mut().zip(self.val(b).iter()) {
            *x -= y;
        }
        let (r, c) = self.shape(a);
        let need = self.needs(a) || self.needs(b);
        self.push(v, r, c, need, Op::Sub(a, b))
    }

    /// `x + y`, repeating `y`'s rows down `x` (e.g. `[B·N, d] + [N, d]`).
    pub fn add_tiled(&mut self, x: Id, y: Id) -> Id {
        let (r, c) = self.shape(x);
        let (yr, yc) = self.shape(y);
        assert!(yc == c && yr > 0 && r % yr == 0, "add_tiled: [{r},{c}] + [{yr},{yc}]");
        let mut v = self.val(x).to_vec();
        let yv = self.val(y);
        for i in 0..r {
            let yrow = &yv[(i % yr) * c..(i % yr + 1) * c];
            add_into(&mut v[i * c..(i + 1) * c], yrow);
        }
        let need = self.needs(x) || self.needs(y);
        self.push(v, r, c, need, Op::AddTiled(x, y))
    }

    pub fn scale(&mut self, x: Id, s: f32) -> Id {
        let v: Vec<f32> = self.val(x).iter().map(|&a| a * s).collect();
        let (r, c) = self.shape(x);
        let need = self.needs(x);
        self.push(v, r, c, need, Op::Scale(x, s))
    }

    /// Multiply row i by `m[i]`.
    pub fn mask_rows(&mut self, x: Id, m: Vec<f32>) -> Id {
        let (r, c) = self.shape(x);
        assert_eq!(m.len(), r);
        let mut v = self.val(x).to_vec();
        for i in 0..r {
            for a in v[i * c..(i + 1) * c].iter_mut() {
                *a *= m[i];
            }
        }
        let need = self.needs(x);
        self.push(v, r, c, need, Op::MaskRows(x, m))
    }

    /// Layer normalization over each row, then `· g + b` (both `[1, d]`).
    pub fn norm(&mut self, x: Id, g: usize, b: usize) -> Id {
        let (r, c) = self.shape(x);
        let gv = &self.ps.vals[g];
        let bv = &self.ps.vals[b];
        let xv = self.val(x);
        let mut v = vec![0f32; r * c];
        par_rows(self.nt, &mut v, c, c * 8, |r0, chunk| {
            let rows = chunk.len() / c;
            for i in 0..rows {
                let xr = &xv[(r0 + i) * c..(r0 + i + 1) * c];
                let (mean, inv) = norm_row_stats(xr, NORM_EPS);
                let orow = &mut chunk[i * c..(i + 1) * c];
                for j in 0..c {
                    orow[j] = (xr[j] - mean) * inv * gv[j] + bv[j];
                }
            }
        });
        self.push(v, r, c, true, Op::Norm { x, g, b })
    }

    /// GELU with the exact (erf) form.
    pub fn gelu(&mut self, x: Id) -> Id {
        let (r, c) = self.shape(x);
        let xv = self.val(x);
        let mut v = vec![0f32; r * c];
        par_rows(self.nt, &mut v, c, c * 16, |r0, chunk| {
            let xs = &xv[r0 * c..r0 * c + chunk.len()];
            for (o, &a) in chunk.iter_mut().zip(xs.iter()) {
                *o = 0.5 * a * (1.0 + erf(a * INV_SQRT2));
            }
        });
        let need = self.needs(x);
        self.push(v, r, c, need, Op::Gelu(x))
    }

    pub fn dropout(&mut self, x: Id, p: f32) -> Id {
        if !self.train || p <= 0.0 {
            return x;
        }
        let (r, c) = self.shape(x);
        let keep = 1.0 / (1.0 - p);
        let mut mask = vec![0f32; r * c];
        for m in mask.iter_mut() {
            *m = if self.rng.f32() < p { 0.0 } else { keep };
        }
        let mut v = self.val(x).to_vec();
        for (a, &m) in v.iter_mut().zip(mask.iter()) {
            *a *= m;
        }
        let need = self.needs(x);
        self.push(v, r, c, need, Op::Dropout(x, mask))
    }

    /// Multi-head attention; `qkv` is `[B·N, 3·dim]`, the result `[B·N, dim]`.
    pub fn attention(&mut self, qkv: Id, b: usize, heads: usize, pat: &Rc<Pattern>) -> Id {
        let (r, c3) = self.shape(qkv);
        let dim = c3 / 3;
        assert!(r == b * pat.n && c3 == 3 * dim && dim % heads == 0, "attention: bad shapes");
        let (v, probs) = attn_forward(self.nt, self.val(qkv), b, dim, heads, pat);
        let need = self.needs(qkv);
        let probs = if need && self.grad { probs } else { Vec::new() };
        self.push(v, r, dim, need, Op::Attn { qkv, b, heads, pat: pat.clone(), probs })
    }

    /// For each of `b` batches, `m · x_b` (resizing along the sequence axis).
    pub fn seq_mix(&mut self, m: &Rc<Mat>, x: Id, b: usize) -> Id {
        let (r, d) = self.shape(x);
        assert_eq!(r, b * m.c, "seq_mix: {} rows for {} batches of {}", r, b, m.c);
        let v = seq_mix(self.nt, &m.v, m.r, m.c, self.val(x), b, d);
        let need = self.needs(x);
        self.push(v, b * m.r, d, need, Op::SeqMix { x, m: m.clone(), b })
    }

    /// Concatenate `[B·n_i, d]` parts along the sequence axis.
    pub fn cat(&mut self, parts: &[Id], b: usize) -> Id {
        let d = self.shape(parts[0]).1;
        let ns: Vec<usize> = parts.iter().map(|&p| self.shape(p).0 / b).collect();
        let total: usize = ns.iter().sum();
        let mut v = vec![0f32; b * total * d];
        for bb in 0..b {
            let mut off = bb * total * d;
            for (pi, &p) in parts.iter().enumerate() {
                assert_eq!(self.shape(p).1, d);
                let n = ns[pi];
                v[off..off + n * d].copy_from_slice(&self.val(p)[bb * n * d..(bb + 1) * n * d]);
                off += n * d;
            }
        }
        let need = parts.iter().any(|&p| self.needs(p));
        self.push(v, b * total, d, need, Op::Cat { parts: parts.to_vec(), b })
    }

    /// Positions `start..start+len` of each batch of `[B·n, d]`.
    pub fn narrow(&mut self, x: Id, b: usize, start: usize, len: usize) -> Id {
        let (r, d) = self.shape(x);
        let n = r / b;
        assert!(start + len <= n);
        let mut v = vec![0f32; b * len * d];
        let xv = self.val(x);
        for bb in 0..b {
            v[bb * len * d..(bb + 1) * len * d].copy_from_slice(&xv[(bb * n + start) * d..(bb * n + start + len) * d]);
        }
        let need = self.needs(x);
        self.push(v, b * len, d, need, Op::Narrow { x, b, n, start })
    }

    /// `Σ_i w_i · (−log softmax(logits_i)[t_i])`, a scalar.
    pub fn nll(&mut self, logits: Id, targets: &[u32], w: Vec<f32>) -> Id {
        let (r, c) = self.shape(logits);
        assert!(targets.len() == r && w.len() == r);
        let (lse, probs) = softmax_rows(self.nt, self.val(logits), c);
        let lv = self.val(logits);
        let mut loss = 0f64;
        for i in 0..r {
            loss += (w[i] * (lse[i] - lv[i * c + targets[i] as usize])) as f64;
        }
        let need = self.needs(logits);
        let probs = if need && self.grad { probs } else { Vec::new() };
        self.push(vec![loss as f32], 1, 1, need, Op::Nll { logits, targets: targets.to_vec(), w, probs })
    }

    /// Mean of `(a − b)²`, a scalar.
    pub fn mse(&mut self, a: Id, b: Id) -> Id {
        assert_eq!(self.shape(a), self.shape(b));
        let n = self.val(a).len();
        let mut s = 0f64;
        for (&x, &y) in self.val(a).iter().zip(self.val(b).iter()) {
            s += ((x - y) * (x - y)) as f64;
        }
        let need = self.needs(a) || self.needs(b);
        self.push(vec![(s / n as f64) as f32], 1, 1, need, Op::Mse(a, b))
    }

    /// Gradients of the scalar `loss` with respect to every parameter used.
    pub fn backward(&self, loss: Id) -> Grads {
        let nt = self.nt;
        let mut g: Vec<Option<Vec<f32>>> = (0..self.nodes.len()).map(|_| None).collect();
        let mut pg: Grads = (0..self.ps.len()).map(|_| None).collect();
        g[loss.0] = Some(vec![1.0; self.nodes[loss.0].v.len()]);
        let mut i = loss.0 + 1;
        while i > 0 {
            i -= 1;
            let gi = match g[i].take() {
                Some(v) => v,
                None => continue,
            };
            let node = &self.nodes[i];
            if !node.need {
                continue;
            }
            match &node.op {
                Op::Const => {}
                Op::Linear { x, w, b } => {
                    let (m, k) = self.shape(*x);
                    let n = node.c;
                    if self.needs(*x) {
                        let wt = transpose(&self.ps.vals[*w], k, n);
                        let dx = matmul(nt, &gi, &wt, None, m, n, k);
                        add_into(acc(&mut g, *x, m * k), &dx);
                    }
                    let dw = matmul_tn(nt, self.val(*x), &gi, m, k, n);
                    add_into(pacc(&mut pg, self.ps, *w), &dw);
                    let db = pacc(&mut pg, self.ps, *b);
                    for r in 0..m {
                        add_into(db, &gi[r * n..(r + 1) * n]);
                    }
                }
                Op::Embed { table, ids } => {
                    let d = node.c;
                    let dt = pacc(&mut pg, self.ps, *table);
                    for (r, &id) in ids.iter().enumerate() {
                        let id = id as usize;
                        add_into(&mut dt[id * d..(id + 1) * d], &gi[r * d..(r + 1) * d]);
                    }
                }
                Op::ParamRows { p, start } => {
                    let c = node.c;
                    let dp = pacc(&mut pg, self.ps, *p);
                    add_into(&mut dp[start * c..(start + node.r) * c], &gi);
                }
                Op::Add(a, b) => {
                    if self.needs(*a) {
                        add_into(acc(&mut g, *a, gi.len()), &gi);
                    }
                    if self.needs(*b) {
                        add_into(acc(&mut g, *b, gi.len()), &gi);
                    }
                }
                Op::Sub(a, b) => {
                    if self.needs(*a) {
                        add_into(acc(&mut g, *a, gi.len()), &gi);
                    }
                    if self.needs(*b) {
                        let db = acc(&mut g, *b, gi.len());
                        for (d, &s) in db.iter_mut().zip(gi.iter()) {
                            *d -= s;
                        }
                    }
                }
                Op::AddTiled(x, y) => {
                    if self.needs(*x) {
                        add_into(acc(&mut g, *x, gi.len()), &gi);
                    }
                    if self.needs(*y) {
                        let (yr, c) = self.shape(*y);
                        let dy = acc(&mut g, *y, yr * c);
                        for r in 0..node.r {
                            add_into(&mut dy[(r % yr) * c..(r % yr + 1) * c], &gi[r * c..(r + 1) * c]);
                        }
                    }
                }
                Op::Scale(x, s) => {
                    let dx = acc(&mut g, *x, gi.len());
                    for (d, &v) in dx.iter_mut().zip(gi.iter()) {
                        *d += s * v;
                    }
                }
                Op::MaskRows(x, m) => {
                    let c = node.c;
                    let dx = acc(&mut g, *x, gi.len());
                    for r in 0..node.r {
                        for j in 0..c {
                            dx[r * c + j] += m[r] * gi[r * c + j];
                        }
                    }
                }
                Op::Norm { x, g: gp, b } => {
                    let (r, c) = (node.r, node.c);
                    let xv = self.val(*x);
                    let gv = &self.ps.vals[*gp];
                    {
                        let mut dg = vec![0f32; c];
                        let mut dbv = vec![0f32; c];
                        for i in 0..r {
                            let xr = &xv[i * c..(i + 1) * c];
                            let (mean, inv) = norm_row_stats(xr, NORM_EPS);
                            let gr = &gi[i * c..(i + 1) * c];
                            for j in 0..c {
                                dg[j] += gr[j] * (xr[j] - mean) * inv;
                                dbv[j] += gr[j];
                            }
                        }
                        add_into(pacc(&mut pg, self.ps, *gp), &dg);
                        add_into(pacc(&mut pg, self.ps, *b), &dbv);
                    }
                    if self.needs(*x) {
                        let mut dx = vec![0f32; r * c];
                        par_rows(nt, &mut dx, c, c * 12, |r0, chunk| {
                            let rows = chunk.len() / c;
                            for ii in 0..rows {
                                let xr = &xv[(r0 + ii) * c..(r0 + ii + 1) * c];
                                let gr = &gi[(r0 + ii) * c..(r0 + ii + 1) * c];
                                let (mean, inv) = norm_row_stats(xr, NORM_EPS);
                                let mut a = 0f32;
                                let mut cc = 0f32;
                                for j in 0..c {
                                    let dxh = gr[j] * gv[j];
                                    a += dxh;
                                    cc += dxh * (xr[j] - mean) * inv;
                                }
                                a /= c as f32;
                                cc /= c as f32;
                                let orow = &mut chunk[ii * c..(ii + 1) * c];
                                for j in 0..c {
                                    let xh = (xr[j] - mean) * inv;
                                    orow[j] = inv * (gr[j] * gv[j] - a - xh * cc);
                                }
                            }
                        });
                        add_into(acc(&mut g, *x, r * c), &dx);
                    }
                }
                Op::Gelu(x) => {
                    let c = node.c;
                    let xv = self.val(*x);
                    let mut dx = vec![0f32; gi.len()];
                    par_rows(nt, &mut dx, c, c * 20, |r0, chunk| {
                        let xs = &xv[r0 * c..r0 * c + chunk.len()];
                        let gs = &gi[r0 * c..r0 * c + chunk.len()];
                        for ((o, &a), &gg) in chunk.iter_mut().zip(xs.iter()).zip(gs.iter()) {
                            let cdf = 0.5 * (1.0 + erf(a * INV_SQRT2));
                            let pdf = INV_SQRT_2PI * (-0.5 * a * a).exp();
                            *o = gg * (cdf + a * pdf);
                        }
                    });
                    add_into(acc(&mut g, *x, gi.len()), &dx);
                }
                Op::Dropout(x, mask) => {
                    let dx = acc(&mut g, *x, gi.len());
                    for ((d, &v), &m) in dx.iter_mut().zip(gi.iter()).zip(mask.iter()) {
                        *d += v * m;
                    }
                }
                Op::Attn { qkv, b, heads, pat, probs } => {
                    let dim = node.c;
                    let d = attn_backward(nt, self.val(*qkv), probs, &gi, *b, dim, *heads, pat);
                    add_into(acc(&mut g, *qkv, d.len()), &d);
                }
                Op::SeqMix { x, m, b } => {
                    let d = node.c;
                    let dx = seq_mix(nt, &m.t, m.c, m.r, &gi, *b, d);
                    add_into(acc(&mut g, *x, dx.len()), &dx);
                }
                Op::Cat { parts, b } => {
                    let d = node.c;
                    let total = node.r / b;
                    for bb in 0..*b {
                        let mut off = bb * total * d;
                        for &p in parts.iter() {
                            let (pr, _) = self.shape(p);
                            let n = pr / b;
                            if self.needs(p) {
                                let dp = acc(&mut g, p, pr * d);
                                add_into(&mut dp[bb * n * d..(bb + 1) * n * d], &gi[off..off + n * d]);
                            }
                            off += n * d;
                        }
                    }
                }
                Op::Narrow { x, b, n, start } => {
                    let d = node.c;
                    let len = node.r / b;
                    let dx = acc(&mut g, *x, b * n * d);
                    for bb in 0..*b {
                        add_into(&mut dx[(bb * n + start) * d..(bb * n + start + len) * d], &gi[bb * len * d..(bb + 1) * len * d]);
                    }
                }
                Op::Nll { logits, targets, w, probs } => {
                    let (r, c) = self.shape(*logits);
                    let g0 = gi[0];
                    let mut dl = probs.clone();
                    for row in 0..r {
                        let s = g0 * w[row];
                        let dr = &mut dl[row * c..(row + 1) * c];
                        for v in dr.iter_mut() {
                            *v *= s;
                        }
                        dr[targets[row] as usize] -= s;
                    }
                    add_into(acc(&mut g, *logits, r * c), &dl);
                }
                Op::Mse(a, b) => {
                    let n = self.val(*a).len();
                    let k = 2.0 * gi[0] / n as f32;
                    let diff: Vec<f32> = self.val(*a).iter().zip(self.val(*b).iter()).map(|(&x, &y)| k * (x - y)).collect();
                    if self.needs(*a) {
                        add_into(acc(&mut g, *a, n), &diff);
                    }
                    if self.needs(*b) {
                        let db = acc(&mut g, *b, n);
                        for (d, &s) in db.iter_mut().zip(diff.iter()) {
                            *d -= s;
                        }
                    }
                }
            }
        }
        pg
    }
}

fn acc(g: &mut [Option<Vec<f32>>], id: Id, len: usize) -> &mut Vec<f32> {
    if g[id.0].is_none() {
        g[id.0] = Some(vec![0f32; len]);
    }
    match g[id.0].as_mut() {
        Some(v) => v,
        None => unreachable!(),
    }
}

fn pacc<'a>(pg: &'a mut Grads, ps: &Params, p: usize) -> &'a mut Vec<f32> {
    if pg[p].is_none() {
        pg[p] = Some(vec![0f32; ps.vals[p].len()]);
    }
    match pg[p].as_mut() {
        Some(v) => v,
        None => unreachable!(),
    }
}

// ---------------------------------------------------------------------------
// Tests: every gradient against central finite differences
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_vec(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal() as f32).collect()
    }

    /// Check d(loss)/d(param) against finite differences for a few entries.
    fn check<F: Fn(&mut Tape) -> Id>(ps: &mut Params, f: F) {
        let loss_of = |ps: &Params| -> f64 {
            let mut t = Tape::new(ps, false, false, Rng::new(0));
            let l = f(&mut t);
            t.scalar(l) as f64
        };
        let grads = {
            let mut t = Tape::new(ps, true, false, Rng::new(0));
            let l = f(&mut t);
            t.backward(l)
        };
        let mut rng = Rng::new(99);
        for p in 0..ps.len() {
            let n = ps.vals[p].len();
            for _ in 0..6 {
                let j = rng.below(n);
                let orig = ps.vals[p][j];
                let h = 1e-2f32;
                ps.vals[p][j] = orig + h;
                let lp = loss_of(ps);
                ps.vals[p][j] = orig - h;
                let lm = loss_of(ps);
                ps.vals[p][j] = orig;
                let num = (lp - lm) / (2.0 * h as f64);
                let ana = grads[p].as_ref().map(|g| g[j] as f64).unwrap_or(0.0);
                let tol = 2e-2 * (1.0 + num.abs().max(ana.abs()));
                assert!((num - ana).abs() < tol, "param {} [{}]: numeric {num} vs analytic {ana}", ps.names[p], j);
            }
        }
    }

    #[test]
    fn gradients_match_finite_differences() {
        let mut rng = Rng::new(1);
        let (b, n, d, heads) = (2usize, 5usize, 8usize, 2usize);
        let mut ps = Params::new();
        let x = ps.add("x", b * n, d, Init::Normal(1.0), &mut rng);
        let w = ps.add("w", d, 3 * d, Init::Normal(0.3), &mut rng);
        let bias = ps.add("b", 1, 3 * d, Init::Normal(0.1), &mut rng);
        let g = ps.add("g", 1, 3 * d, Init::Normal(1.0), &mut rng);
        let gb = ps.add("gb", 1, 3 * d, Init::Normal(0.1), &mut rng);
        let w2 = ps.add("w2", d, 4, Init::Normal(0.3), &mut rng);
        let b2 = ps.add("b2", 1, 4, Init::Normal(0.1), &mut rng);
        let emb = ps.add("emb", 6, d, Init::Normal(1.0), &mut rng);
        let pos = ps.add("pos", n, d, Init::Normal(1.0), &mut rng);
        let mix = Rc::new(Mat::new(rand_vec(&mut rng, 3 * n), 3, n));
        let pat = Rc::new(Pattern::from_fn(n, |i, j| j < 2 || j <= i));
        let targets: Vec<u32> = (0..b * 3).map(|i| (i % 4) as u32).collect();
        check(&mut ps, |t| {
            let ids: Vec<u32> = (0..b * n).map(|i| (i % 6) as u32).collect();
            let e = t.embed(emb, &ids);
            let xx = t.param_rows(x, 0, b * n);
            let pp = t.param_rows(pos, 0, n);
            let h = t.add(xx, e);
            let h = t.add_tiled(h, pp);
            let qkv = t.linear(h, w, bias);
            let qkv = t.norm(qkv, g, gb);
            let a = t.attention(qkv, b, heads, &pat);
            let a = t.gelu(a);
            let a2 = t.scale(a, 0.5);
            let a = t.sub(a, a2);
            let a = t.mask_rows(a, (0..b * n).map(|i| 1.0 + i as f32 * 0.1).collect());
            let m = t.seq_mix(&mix, a, b);
            let c = t.cat(&[m, a], b);
            let c = t.narrow(c, b, 1, 3);
            let logits = t.linear(c, w2, b2);
            let w8: Vec<f32> = (0..b * 3).map(|i| 0.1 + 0.05 * i as f32).collect();
            let l1 = t.nll(logits, &targets, w8);
            let det = t.detach(c);
            let l2 = t.mse(c, det);
            let l3 = t.mse(e, xx);
            let l = t.add(l1, l2);
            t.add(l, l3)
        });
    }

    #[test]
    fn matmul_kernels_agree() {
        let mut rng = Rng::new(2);
        let (m, k, n) = (37, 19, 23);
        let x = rand_vec(&mut rng, m * k);
        let w = rand_vec(&mut rng, k * n);
        let y = matmul(4, &x, &w, None, m, k, n);
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f32;
                for t in 0..k {
                    s += x[i * k + t] * w[t * n + j];
                }
                assert!((s - y[i * n + j]).abs() < 1e-4);
            }
        }
        let dy = rand_vec(&mut rng, m * n);
        let dw = matmul_tn(4, &x, &dy, m, k, n);
        for t in 0..k {
            for j in 0..n {
                let mut s = 0f32;
                for i in 0..m {
                    s += x[i * k + t] * dy[i * n + j];
                }
                assert!((s - dw[t * n + j]).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn erf_is_accurate() {
        for (x, want) in [(0.0f32, 0.0f32), (0.5, 0.5204999), (1.0, 0.8427008), (-1.5, -0.9661051), (3.0, 0.9999779)] {
            assert!((erf(x) - want).abs() < 2e-6, "erf({x}) = {}", erf(x));
        }
    }
}
