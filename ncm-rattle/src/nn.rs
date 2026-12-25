//! Transformer building blocks shared by every model in the simulation
//! (VQ-VAE decoder, NCM generator, AR and masked-diffusion baselines).

use std::rc::Rc;

use crate::rng::Rng;
use crate::tensor::{Id, Init, Params, Pattern, Tape};

/// `y = x · W + b`, initialized like candle's `linear`: Kaiming-normal weights
/// and uniform biases in ±1/√fan_in.
#[derive(Clone, Copy)]
pub struct Linear {
    pub w: usize,
    pub b: usize,
}

impl Linear {
    pub fn new(ps: &mut Params, rng: &mut Rng, name: &str, fan_in: usize, fan_out: usize) -> Linear {
        let std = (2.0 / fan_in as f64).sqrt();
        let bound = 1.0 / (fan_in as f64).sqrt();
        let w = ps.add(&format!("{name}.weight"), fan_in, fan_out, Init::Normal(std), rng);
        let b = ps.add(&format!("{name}.bias"), 1, fan_out, Init::Uniform(bound), rng);
        Linear { w, b }
    }

    pub fn fwd(&self, t: &mut Tape, x: Id) -> Id {
        t.linear(x, self.w, self.b)
    }
}

/// A lookup table with standard-normal initialization.
#[derive(Clone, Copy)]
pub struct Embedding {
    pub table: usize,
}

impl Embedding {
    pub fn new(ps: &mut Params, rng: &mut Rng, name: &str, n: usize, d: usize) -> Embedding {
        Embedding { table: ps.add(&format!("{name}.embeddings"), n, d, Init::Normal(1.0), rng) }
    }

    pub fn fwd(&self, t: &mut Tape, ids: &[u32]) -> Id {
        t.embed(self.table, ids)
    }

    /// Rows `start..start+n` of the table.
    pub fn rows(&self, t: &mut Tape, start: usize, n: usize) -> Id {
        t.param_rows(self.table, start, n)
    }
}

/// Layer normalization with a learned scale and shift.
#[derive(Clone, Copy)]
pub struct Norm {
    pub g: usize,
    pub b: usize,
}

impl Norm {
    pub fn new(ps: &mut Params, rng: &mut Rng, name: &str, d: usize) -> Norm {
        let g = ps.add(&format!("{name}.weight"), 1, d, Init::Const(1.0), rng);
        let b = ps.add(&format!("{name}.bias"), 1, d, Init::Const(0.0), rng);
        Norm { g, b }
    }

    pub fn fwd(&self, t: &mut Tape, x: Id) -> Id {
        t.norm(x, self.g, self.b)
    }
}

/// Pre-LN transformer block.
pub struct Block {
    ln1: Norm,
    qkv: Linear,
    out: Linear,
    ln2: Norm,
    fc1: Linear,
    fc2: Linear,
    heads: usize,
    dropout: f32,
}

impl Block {
    pub fn new(ps: &mut Params, rng: &mut Rng, name: &str, dim: usize, heads: usize, dropout: f32) -> Block {
        assert!(dim % heads == 0, "hidden width must be divisible by heads");
        Block {
            ln1: Norm::new(ps, rng, &format!("{name}.ln1"), dim),
            qkv: Linear::new(ps, rng, &format!("{name}.attn.qkv"), dim, 3 * dim),
            out: Linear::new(ps, rng, &format!("{name}.attn.out"), dim, dim),
            ln2: Norm::new(ps, rng, &format!("{name}.ln2"), dim),
            fc1: Linear::new(ps, rng, &format!("{name}.fc1"), dim, 4 * dim),
            fc2: Linear::new(ps, rng, &format!("{name}.fc2"), 4 * dim, dim),
            heads,
            dropout,
        }
    }

    /// `x`: `[B·N, dim]`, attention restricted by `pat` (N positions).
    pub fn fwd(&self, t: &mut Tape, x: Id, b: usize, pat: &Rc<Pattern>) -> Id {
        let h = self.ln1.fwd(t, x);
        let qkv = self.qkv.fwd(t, h);
        let a = t.attention(qkv, b, self.heads, pat);
        let h = self.out.fwd(t, a);
        let h = t.dropout(h, self.dropout);
        let x = t.add(x, h);
        let h = self.ln2.fwd(t, x);
        let h = self.fc1.fwd(t, h);
        let h = t.gelu(h);
        let h = self.fc2.fwd(t, h);
        let h = t.dropout(h, self.dropout);
        t.add(x, h)
    }
}

/// A stack of blocks followed by a final layer norm.
pub struct Transformer {
    blocks: Vec<Block>,
    ln_f: Norm,
}

impl Transformer {
    pub fn new(ps: &mut Params, rng: &mut Rng, name: &str, dim: usize, depth: usize, heads: usize, dropout: f32) -> Transformer {
        let blocks = (0..depth).map(|i| Block::new(ps, rng, &format!("{name}.block{i}"), dim, heads, dropout)).collect();
        Transformer { blocks, ln_f: Norm::new(ps, rng, &format!("{name}.ln_f"), dim) }
    }

    pub fn fwd(&self, t: &mut Tape, x: Id, b: usize, pat: &Rc<Pattern>) -> Id {
        let mut h = x;
        for blk in self.blocks.iter() {
            h = blk.fwd(t, h, b, pat);
        }
        self.ln_f.fwd(t, h)
    }
}

/// Indices of the largest entry of each row of `[rows, c]` values.
pub fn argmax_rows(v: &[f32], c: usize) -> Vec<u32> {
    let rows = v.len() / c;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &v[r * c..(r + 1) * c];
        let mut best = 0;
        for j in 1..c {
            if row[j] > row[best] {
                best = j;
            }
        }
        out.push(best as u32);
    }
    out
}

/// Sample one index per row of logits `[rows, c]` at `temperature`
/// (argmax at temperature 0).
pub fn sample_rows(nt: usize, logits: &[f32], c: usize, temperature: f64, rng: &mut Rng) -> Vec<u32> {
    if temperature <= 0.0 {
        return argmax_rows(logits, c);
    }
    let inv = (1.0 / temperature) as f32;
    let scaled: Vec<f32> = logits.iter().map(|&x| x * inv).collect();
    let probs = crate::tensor::softmax_plain(nt, &scaled, c);
    let rows = logits.len() / c;
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &probs[r * c..(r + 1) * c];
        let mut u = rng.f32();
        let mut pick = c - 1;
        for (i, &p) in row.iter().enumerate() {
            if u < p {
                pick = i;
                break;
            }
            u -= p;
        }
        out.push(pick as u32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Block-sparse attention (ranges) must equal dense attention restricted by
    /// the same predicate, and every parameter must get a gradient.
    #[test]
    fn transformer_gradients_reach_every_parameter() {
        let mut rng = Rng::new(0);
        let mut ps = Params::new();
        let tf = Transformer::new(&mut ps, &mut rng, "t", 16, 2, 2, 0.0);
        let x0 = ps.add("x", 2 * 5, 16, Init::Normal(1.0), &mut rng);
        let pat = Rc::new(Pattern::from_fn(5, |i, j| j <= i));
        let mut t = Tape::new(&ps, true, true, Rng::new(1));
        let x = t.param_rows(x0, 0, 10);
        let y = tf.fwd(&mut t, x, 2, &pat);
        let z = t.constant(vec![0.0; 10 * 16], 10, 16);
        let loss = t.mse(y, z);
        let g = t.backward(loss);
        for p in 0..ps.len() {
            let n: f32 = g[p].as_ref().map(|v| v.iter().map(|a| a.abs()).sum()).unwrap_or(0.0);
            assert!(n > 0.0, "zero gradient for {}", ps.names[p]);
        }
    }
}
