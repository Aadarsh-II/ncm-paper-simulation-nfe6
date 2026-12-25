//! Stage 2 of NCM: the next-concept transformer (paper §3.3, Algorithms 1–2).
//!
//! Input sequence = [prefix (P positions) | level-1 block | … | level-K block].
//! Block k has ℓ_k positions whose inputs are Down_k(z̃^(k-1)) projected to the
//! hidden width, plus level and position embeddings; it predicts the ℓ_k codes
//! r_k in parallel. Attention is prefix-LM / block-diagonal: prefix positions
//! attend to the prefix; each block attends to the prefix and to itself.
//!
//! Training predicts all K levels in one forward pass with a level-weighted
//! cross-entropy (w_k ∝ ℓ_k^{-α}) and conditioning corruption. Generation runs
//! K forward passes (NFE = K), coarse to fine.

use std::rc::Rc;

use crate::nn::{Embedding, Linear, Transformer, sample_rows};
use crate::rng::Rng;
use crate::tensor::{Id, Params, Pattern, Tape};
use crate::train::Trainer;
use crate::vqvae::{VqVae, flat};

#[derive(Clone)]
pub struct NcmConfig {
    pub hidden: usize,
    pub depth: usize,
    pub heads: usize,
    pub dropout: f32,
    /// Prefix length (1 = BOS for unconditional generation).
    pub prefix: usize,
    /// Loss weighting exponent α (w_k ∝ ℓ_k^{-α}).
    pub alpha: f64,
    /// Corruption rate for the coarsest conditioning level; decreases linearly
    /// to `corrupt_min` at level K-1 (level K is never used as conditioning).
    pub corrupt_max: f64,
    pub corrupt_min: f64,
    /// The prompt is aligned cell by cell with the output (prefix == L, e.g.
    /// Sudoku). Prefix cell i then gets cell embedding E_i, and level k's
    /// positions get Down_k(E), the cell embeddings area-resized to ℓ_k with
    /// the tokenizer's own resize operator, so every level knows which prompt
    /// cells it covers. Otherwise positions are learned per sequence slot.
    pub aligned_prefix: bool,
}

pub struct Ncm {
    pub cfg: NcmConfig,
    pub ps: Params,
    ladder: Vec<usize>,
    offsets: Vec<usize>,
    codebook: usize,
    latent: usize,
    in_proj: Linear,
    prefix_proj: Linear,
    bos: Embedding,
    level_emb: Embedding,
    pos_emb: Embedding,
    body: Transformer,
    head: Linear,
    /// Training attention: the prefix sees itself; block k sees the prefix and
    /// itself (block-sparse, so the masked-out pairs cost nothing).
    train_pat: Rc<Pattern>,
    /// Generation of level k: the sequence is [prefix | block k].
    level_pats: Vec<Rc<Pattern>>,
    weights: Vec<f32>,
}

impl Ncm {
    pub fn new(cfg: NcmConfig, vq: &VqVae, rng: &mut Rng) -> Ncm {
        let mut ps = Params::new();
        let ladder = vq.cfg.ladder.clone();
        let k = ladder.len();
        let p = cfg.prefix;
        let mut offsets = vec![p];
        for &l in ladder.iter() {
            let last = offsets[offsets.len() - 1];
            offsets.push(last + l);
        }
        let n = offsets[k];
        let h = cfg.hidden;
        assert!(!cfg.aligned_prefix || p == ladder[k - 1], "aligned_prefix needs prefix == L");

        let mut keys: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n);
        for _ in 0..p {
            keys.push(vec![(0, p)]);
        }
        for blk in 0..k {
            for _ in offsets[blk]..offsets[blk + 1] {
                keys.push(vec![(0, p), (offsets[blk], offsets[blk + 1])]);
            }
        }
        let train_pat = Rc::new(Pattern::from_ranges(keys));
        let level_pats = ladder.iter().map(|&l| Rc::new(Pattern::from_fn(p + l, |i, j| j < p || i >= p))).collect();

        // w_k = ℓ_k^{-α} / Σ_j ℓ_j^{1-α}
        let norm: f64 = ladder.iter().map(|&l| (l as f64).powf(1.0 - cfg.alpha)).sum();
        let weights = ladder.iter().map(|&l| ((l as f64).powf(-cfg.alpha) / norm) as f32).collect();

        let in_proj = Linear::new(&mut ps, rng, "in_proj", vq.cfg.dim, h);
        let prefix_proj = Linear::new(&mut ps, rng, "prefix_proj", vq.cfg.dim, h);
        let bos = Embedding::new(&mut ps, rng, "bos", 1, h);
        let level_emb = Embedding::new(&mut ps, rng, "level_emb", k, h);
        let pos_emb = Embedding::new(&mut ps, rng, "pos_emb", n, h);
        let body = Transformer::new(&mut ps, rng, "body", h, cfg.depth, cfg.heads, cfg.dropout);
        let head = Linear::new(&mut ps, rng, "head", h, vq.cfg.codebook);
        Ncm {
            codebook: vq.cfg.codebook,
            latent: vq.cfg.dim,
            cfg,
            ps,
            ladder,
            offsets,
            in_proj,
            prefix_proj,
            bos,
            level_emb,
            pos_emb,
            body,
            head,
            train_pat,
            level_pats,
            weights,
        }
    }

    pub fn k(&self) -> usize {
        self.ladder.len()
    }

    /// Position embeddings of level k (ℓ_k rows).
    fn level_pos(&self, t: &mut Tape, vq: &VqVae, k: usize) -> Id {
        if self.cfg.aligned_prefix {
            let cells = self.pos_emb.rows(t, 0, self.cfg.prefix);
            t.seq_mix(&vq.rs.down[k], cells, 1)
        } else {
            self.pos_emb.rows(t, self.offsets[k], self.ladder[k])
        }
    }

    /// Prefix states: prompt tokens embedded with the frozen VQ-VAE table, or BOS.
    fn prefix_states(&self, t: &mut Tape, vq: &VqVae, prompt: Option<&[Vec<u32>]>, b: usize) -> Id {
        let p = self.cfg.prefix;
        let pos = self.pos_emb.rows(t, 0, p);
        let x = match prompt {
            Some(rows) => {
                let e = t.constant(vq.embed_plain(&flat(rows)), b * p, self.latent);
                self.prefix_proj.fwd(t, e)
            }
            None => self.bos.fwd(t, &vec![0u32; b * p]),
        };
        t.add_tiled(x, pos)
    }

    /// Inputs of level k from the cumulative reconstruction of levels < k.
    fn level_inputs(&self, t: &mut Tape, vq: &VqVae, k: usize, zprev: &[f32], b: usize) -> Id {
        let x = t.constant(vq.down_plain(k, zprev, b), b * self.ladder[k], self.latent);
        let x = self.in_proj.fwd(t, x);
        let pos = self.level_pos(t, vq, k);
        let x = t.add_tiled(x, pos);
        let lvl = self.level_emb.rows(t, k, 1);
        t.add_tiled(x, lvl)
    }

    /// Conditioning corruption rate for level k (0-based; last level unused).
    pub fn corrupt_rate(&self, k: usize) -> f64 {
        let km = if self.k() > 2 { self.k() - 1 } else { 1 };
        if k + 1 >= self.k() {
            return 0.0;
        }
        let t = if km <= 1 { 0.0 } else { k as f64 / (km - 1) as f64 };
        self.cfg.corrupt_max + (self.cfg.corrupt_min - self.cfg.corrupt_max) * t
    }

    fn corrupt(&self, codes: &[Vec<u32>], rng: &mut Rng) -> Vec<Vec<u32>> {
        let mut out = Vec::with_capacity(codes.len());
        for (k, c) in codes.iter().enumerate() {
            let rate = self.corrupt_rate(k);
            let mut v = c.clone();
            if rate > 0.0 {
                for x in v.iter_mut() {
                    if rng.bool(rate) {
                        *x = rng.below(self.codebook) as u32;
                    }
                }
            }
            out.push(v);
        }
        out
    }

    /// Algorithm 1: one training step on target rows and optional prompts.
    pub fn train_step(&mut self, vq: &VqVae, rows: &[Vec<u32>], prompt: Option<&[Vec<u32>]>, trainer: &mut Trainer, rng: &mut Rng) -> f32 {
        let b = rows.len();
        let k = self.k();
        let p = self.cfg.prefix;
        let codes = vq.tokenize(rows);
        let noisy = self.corrupt(&codes, rng);
        let cum = vq.cumulative(&noisy, b);
        let n_tgt = self.offsets[k] - p;
        let mut targets = Vec::with_capacity(b * n_tgt);
        let mut w = Vec::with_capacity(b * n_tgt);
        for bb in 0..b {
            for lvl in 0..k {
                let l = self.ladder[lvl];
                targets.extend_from_slice(&codes[lvl][bb * l..(bb + 1) * l]);
                for _ in 0..l {
                    w.push(self.weights[lvl] / b as f32);
                }
            }
        }
        let (loss_v, grads) = {
            let mut t = Tape::new(&self.ps, true, true, rng.fork());
            let mut parts = vec![self.prefix_states(&mut t, vq, prompt, b)];
            for lvl in 0..k {
                parts.push(self.level_inputs(&mut t, vq, lvl, &cum[lvl], b));
            }
            let h = t.cat(&parts, b);
            let h = self.body.fwd(&mut t, h, b, &self.train_pat);
            let h = t.narrow(h, b, p, n_tgt);
            let logits = self.head.fwd(&mut t, h);
            let loss = t.nll(logits, &targets, w);
            (t.scalar(loss), t.backward(loss))
        };
        trainer.apply(&mut self.ps, &grads);
        loss_v
    }

    /// Algorithm 2: coarse-to-fine generation in K forward passes.
    /// Returns generated tokens and, if `trace`, the decoded output after every level.
    pub fn generate(&self, vq: &VqVae, b: usize, prompt: Option<&[Vec<u32>]>, temperature: f64, rng: &mut Rng, trace: bool) -> (Vec<Vec<u32>>, Vec<Vec<Vec<u32>>>) {
        let mut zhat = vec![0f32; b * vq.l() * vq.cfg.dim];
        let mut traj = Vec::new();
        for k in 0..self.k() {
            let codes = {
                let mut t = Tape::new(&self.ps, false, false, Rng::new(0));
                let prefix = self.prefix_states(&mut t, vq, prompt, b);
                let lv = self.level_inputs(&mut t, vq, k, &zhat, b);
                let inp = t.cat(&[prefix, lv], b);
                let h = self.body.fwd(&mut t, inp, b, &self.level_pats[k]);
                let h = t.narrow(h, b, self.cfg.prefix, self.ladder[k]);
                let logits = self.head.fwd(&mut t, h);
                sample_rows(t.threads(), t.val(logits), self.codebook, temperature, rng)
            };
            let rec = vq.reconstruct_plain(k, &vq.lookup(k, &codes), b);
            for (x, &y) in zhat.iter_mut().zip(rec.iter()) {
                *x += y;
            }
            if trace {
                traj.push(vq.decode_tokens(&zhat, b));
            }
        }
        (vq.decode_tokens(&zhat, b), traj)
    }
}
