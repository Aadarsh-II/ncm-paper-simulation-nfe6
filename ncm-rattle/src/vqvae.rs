//! Stage 1 of NCM: the multiscale residual VQ-VAE tokenizer (paper §3.2).
//!
//! Encoder E: token embedding (the paper uses 0 encoder blocks).
//! For k = 1..K:
//!     u_k   = Down_k(z^(k-1))                 ∈ R^{ℓ_k × d}
//!     r_k,i = argmin_j ‖u_k,i − e_k,j‖²
//!     ẑ^(k) = ẑ^(k-1) + R_k(e_k(r_k))
//!     z^(k) = z^(k-1) − R_k(e_k(r_k))
//! with R_k(e) = h + ½·φ_k(h), h = Up_k(e)  (an interpolation followed by a
//! learned per-level refinement, as in next-scale prediction for images).
//! Decoder D: bidirectional transformer mapping ẑ^(k) to token logits.
//!
//! Training uses nested dropout over the cutoff level, a straight-through
//! estimator, EMA codebooks with dead-code restarts and the loss
//!     CE(x | ẑ^(k)) + β·MSE(z, sg[ẑ^(k)]) + MSE(sg[z], ẑ^(k)).

use std::rc::Rc;

use crate::nn::{Embedding, Linear, Transformer, argmax_rows};
use crate::rng::Rng;
use crate::scales::Resizers;
use crate::tensor::{Id, Params, Pattern, Tape, matmul, par_rows, seq_mix};
use crate::train::Trainer;

#[derive(Clone)]
pub struct VqConfig {
    pub vocab: usize,
    pub ladder: Vec<usize>,
    pub codebook: usize,
    pub dim: usize,
    pub dec_depth: usize,
    pub dec_heads: usize,
    pub dropout: f32,
    pub beta: f64,
    pub ema_decay: f32,
    /// Probability of truncating the hierarchy at a random level (nested dropout).
    pub nested_dropout: f64,
    /// Evaluate the VQ (commitment + quantization) terms on the full hierarchy
    /// instead of at the nested-dropout cutoff.
    pub vq_loss_full: bool,
}

pub struct VqVae {
    pub cfg: VqConfig,
    pub ps: Params,
    pub rs: Resizers,
    tok_emb: Embedding,
    phi: Vec<Linear>,
    dec_pos: Embedding,
    decoder: Transformer,
    head: Linear,
    /// EMA codebooks, one `[V, d]` matrix per level (not trained by gradients).
    pub codebooks: Vec<Vec<f32>>,
    ema_count: Vec<Vec<f32>>,
    ema_sum: Vec<Vec<f32>>,
    initialized: bool,
    dense: Rc<Pattern>,
}

pub fn flat(rows: &[Vec<u32>]) -> Vec<u32> {
    let mut v = Vec::with_capacity(rows.len() * rows[0].len());
    for r in rows.iter() {
        v.extend_from_slice(r);
    }
    v
}

impl VqVae {
    pub fn new(cfg: VqConfig, rng: &mut Rng) -> VqVae {
        let mut ps = Params::new();
        let d = cfg.dim;
        let k = cfg.ladder.len();
        let l = cfg.ladder[k - 1];
        let tok_emb = Embedding::new(&mut ps, rng, "tok_emb", cfg.vocab, d);
        let phi = (0..k).map(|i| Linear::new(&mut ps, rng, &format!("phi{i}"), d, d)).collect();
        let dec_pos = Embedding::new(&mut ps, rng, "dec_pos", l, d);
        let decoder = Transformer::new(&mut ps, rng, "dec", d, cfg.dec_depth, cfg.dec_heads, cfg.dropout);
        let head = Linear::new(&mut ps, rng, "head", d, cfg.vocab);
        let rs = Resizers::new(&cfg.ladder);
        let codebooks = (0..k).map(|_| (0..cfg.codebook * d).map(|_| rng.normal() as f32).collect()).collect();
        VqVae {
            ema_count: vec![vec![1.0; cfg.codebook]; k],
            ema_sum: vec![vec![0.0; cfg.codebook * d]; k],
            dense: Rc::new(Pattern::dense(l)),
            cfg,
            ps,
            rs,
            tok_emb,
            phi,
            dec_pos,
            decoder,
            head,
            codebooks,
            initialized: false,
        }
    }

    pub fn k(&self) -> usize {
        self.cfg.ladder.len()
    }

    pub fn l(&self) -> usize {
        self.cfg.ladder[self.k() - 1]
    }

    fn nt(&self) -> usize {
        self.ps.threads
    }

    /// Token embeddings `[len(ids), d]` without a tape (the NCM prompt encoder
    /// reuses the frozen table).
    pub fn embed_plain(&self, ids: &[u32]) -> Vec<f32> {
        let d = self.cfg.dim;
        let t = &self.ps.vals[self.tok_emb.table];
        let mut v = vec![0f32; ids.len() * d];
        for (r, &id) in ids.iter().enumerate() {
            let id = id as usize;
            v[r * d..(r + 1) * d].copy_from_slice(&t[id * d..(id + 1) * d]);
        }
        v
    }

    /// Codebook lookup e_k(r_k): `[len(codes), d]`.
    pub fn lookup(&self, k: usize, codes: &[u32]) -> Vec<f32> {
        let d = self.cfg.dim;
        let cb = &self.codebooks[k];
        let mut v = vec![0f32; codes.len() * d];
        for (r, &c) in codes.iter().enumerate() {
            let c = c as usize;
            v[r * d..(r + 1) * d].copy_from_slice(&cb[c * d..(c + 1) * d]);
        }
        v
    }

    /// R_k on a tape: `[B·ℓ_k, d]` -> `[B·L, d]`.
    pub fn reconstruct_level(&self, t: &mut Tape, k: usize, e: Id, b: usize) -> Id {
        let h = t.seq_mix(&self.rs.up[k], e, b);
        let p = self.phi[k].fwd(t, h);
        let p = t.scale(p, 0.5);
        t.add(h, p)
    }

    /// R_k without a tape.
    pub fn reconstruct_plain(&self, k: usize, e: &[f32], b: usize) -> Vec<f32> {
        let d = self.cfg.dim;
        let up = &self.rs.up[k];
        let h = seq_mix(self.nt(), &up.v, up.r, up.c, e, b, d);
        let lin = self.phi[k];
        let p = matmul(self.nt(), &h, &self.ps.vals[lin.w], Some(&self.ps.vals[lin.b]), b * up.r, d, d);
        h.iter().zip(p.iter()).map(|(&a, &c)| a + 0.5 * c).collect()
    }

    /// Down_k without a tape: `[B·L, d]` -> `[B·ℓ_k, d]`.
    pub fn down_plain(&self, k: usize, z: &[f32], b: usize) -> Vec<f32> {
        let m = &self.rs.down[k];
        seq_mix(self.nt(), &m.v, m.r, m.c, z, b, self.cfg.dim)
    }

    fn nearest(&self, k: usize, u: &[f32]) -> Vec<u32> {
        let d = self.cfg.dim;
        let v = self.cfg.codebook;
        let cb = &self.codebooks[k];
        let norms: Vec<f32> = (0..v).map(|c| cb[c * d..(c + 1) * d].iter().map(|x| x * x).sum()).collect();
        let rows = u.len() / d;
        let mut out = vec![0u32; rows];
        par_rows(self.nt(), &mut out, 1, v * d, |r0, chunk| {
            for (i, o) in chunk.iter_mut().enumerate() {
                let ur = &u[(r0 + i) * d..(r0 + i + 1) * d];
                let mut best = 0;
                let mut best_d = f32::INFINITY;
                for c in 0..v {
                    let er = &cb[c * d..(c + 1) * d];
                    let mut dot = 0f32;
                    for (a, e) in ur.iter().zip(er.iter()) {
                        dot += a * e;
                    }
                    let dist = norms[c] - 2.0 * dot;
                    if dist < best_d {
                        best_d = dist;
                        best = c;
                    }
                }
                *o = best as u32;
            }
        });
        out
    }

    /// Residual quantization of z `[B·L, d]` (no gradients). Returns each
    /// level's codes `[B·ℓ_k]` and the downsampled residuals u_k.
    pub fn quantize(&self, z: &[f32], b: usize) -> (Vec<Vec<u32>>, Vec<Vec<f32>>) {
        let mut resid = z.to_vec();
        let mut codes = Vec::new();
        let mut us = Vec::new();
        for k in 0..self.k() {
            let u = self.down_plain(k, &resid, b);
            let r = self.nearest(k, &u);
            let e = self.lookup(k, &r);
            let rec = self.reconstruct_plain(k, &e, b);
            for (x, &y) in resid.iter_mut().zip(rec.iter()) {
                *x -= y;
            }
            codes.push(r);
            us.push(u);
        }
        (codes, us)
    }

    /// Cumulative reconstructions ẑ^(0..=K) `[B·L, d]` from (possibly
    /// corrupted) codes; entry 0 is all zeros.
    pub fn cumulative(&self, codes: &[Vec<u32>], b: usize) -> Vec<Vec<f32>> {
        let mut acc = vec![0f32; b * self.l() * self.cfg.dim];
        let mut out = vec![acc.clone()];
        for (k, r) in codes.iter().enumerate() {
            let rec = self.reconstruct_plain(k, &self.lookup(k, r), b);
            for (x, &y) in acc.iter_mut().zip(rec.iter()) {
                *x += y;
            }
            out.push(acc.clone());
        }
        out
    }

    /// Decoder: ẑ `[B·L, d]` -> logits `[B·L, vocab]`.
    pub fn decode_logits(&self, t: &mut Tape, zhat: Id, b: usize) -> Id {
        let pos = self.dec_pos.rows(t, 0, self.l());
        let h = t.add_tiled(zhat, pos);
        let h = self.decoder.fwd(t, h, b, &self.dense);
        self.head.fwd(t, h)
    }

    /// Greedy decode: ẑ -> B rows of L tokens.
    pub fn decode_tokens(&self, zhat: &[f32], b: usize) -> Vec<Vec<u32>> {
        let mut t = Tape::new(&self.ps, false, false, Rng::new(0));
        let z = t.constant(zhat.to_vec(), b * self.l(), self.cfg.dim);
        let logits = self.decode_logits(&mut t, z, b);
        let ids = argmax_rows(t.val(logits), self.cfg.vocab);
        ids.chunks(self.l()).map(|c| c.to_vec()).collect()
    }

    /// Initialize each level's codebook from random downsampled residuals.
    fn init_codebooks(&mut self, ids: &[u32], b: usize, rng: &mut Rng) {
        let d = self.cfg.dim;
        let v = self.cfg.codebook;
        let mut resid = self.embed_plain(ids);
        for k in 0..self.k() {
            let u = self.down_plain(k, &resid, b);
            let m = u.len() / d;
            let mut cb = vec![0f32; v * d];
            for c in 0..v {
                let src = rng.below(m);
                for j in 0..d {
                    cb[c * d + j] = u[src * d + j] + rng.uniform(-0.01, 0.01) as f32;
                }
            }
            self.ema_sum[k] = cb.clone();
            self.ema_count[k] = vec![1.0; v];
            self.codebooks[k] = cb;
            let r = self.nearest(k, &u);
            let e = self.lookup(k, &r);
            let rec = self.reconstruct_plain(k, &e, b);
            for (x, &y) in resid.iter_mut().zip(rec.iter()) {
                *x -= y;
            }
        }
        self.initialized = true;
    }

    /// EMA codebook update with dead-code restarts.
    fn ema_update(&mut self, codes: &[Vec<u32>], us: &[Vec<f32>], rng: &mut Rng) {
        let d = self.cfg.dim;
        let v = self.cfg.codebook;
        let g = self.cfg.ema_decay;
        for k in 0..self.k() {
            let (ck, uk) = (&codes[k], &us[k]);
            let mut cnt = vec![0f32; v];
            let mut sum = vec![0f32; v * d];
            for (i, &c) in ck.iter().enumerate() {
                let c = c as usize;
                cnt[c] += 1.0;
                for j in 0..d {
                    sum[c * d + j] += uk[i * d + j];
                }
            }
            let ec = &mut self.ema_count[k];
            let es = &mut self.ema_sum[k];
            for c in 0..v {
                ec[c] = g * ec[c] + (1.0 - g) * cnt[c];
                for j in 0..d {
                    es[c * d + j] = g * es[c * d + j] + (1.0 - g) * sum[c * d + j];
                }
            }
            let n: f32 = ec.iter().sum();
            let mut cb = vec![0f32; v * d];
            for c in 0..v {
                // Dead code: re-seed from a random vector of this batch.
                if ec[c] < 1e-3 * n / v as f32 {
                    let src = rng.below(ck.len());
                    for j in 0..d {
                        es[c * d + j] = uk[src * d + j];
                    }
                    ec[c] = 1.0;
                }
                let smoothed = (ec[c] + 1e-5) / (n + v as f32 * 1e-5) * n;
                for j in 0..d {
                    cb[c * d + j] = es[c * d + j] / smoothed;
                }
            }
            self.codebooks[k] = cb;
        }
    }

    /// One tokenizer training step on a batch of token sequences.
    pub fn train_step(&mut self, rows: &[Vec<u32>], trainer: &mut Trainer, rng: &mut Rng) -> (f32, f32) {
        let b = rows.len();
        let l = self.l();
        let ids = flat(rows);
        if !self.initialized {
            self.init_codebooks(&ids, b, rng);
        }
        let k = self.k();
        let (codes, us) = self.quantize(&self.embed_plain(&ids), b);

        // Per-sample nested-dropout cutoff: keep levels 1..=cut.
        let cuts: Vec<usize> = (0..b).map(|_| if rng.bool(self.cfg.nested_dropout) { rng.range_incl(1, k) } else { k }).collect();
        let (loss_v, ce_v, grads) = {
            let mut t = Tape::new(&self.ps, true, true, rng.fork());
            let z = self.tok_emb.fwd(&mut t, &ids);
            let mut zhat: Option<Id> = None;
            let mut zfull: Option<Id> = None;
            for lvl in 0..k {
                let e = t.constant(self.lookup(lvl, &codes[lvl]), b * self.cfg.ladder[lvl], self.cfg.dim);
                let contrib = self.reconstruct_level(&mut t, lvl, e, b);
                let keep: Vec<f32> = (0..b * l).map(|r| if lvl < cuts[r / l] { 1.0 } else { 0.0 }).collect();
                let kept = t.mask_rows(contrib, keep);
                zhat = Some(match zhat {
                    Some(acc) => t.add(acc, kept),
                    None => kept,
                });
                zfull = Some(match zfull {
                    Some(acc) => t.add(acc, contrib),
                    None => contrib,
                });
            }
            let (zhat, zfull) = match (zhat, zfull) {
                (Some(a), Some(c)) => (a, c),
                _ => unreachable!(),
            };
            // Straight-through: forward value ẑ, gradient also flows to z.
            let zd = t.detach(z);
            let st = t.sub(z, zd);
            let dec_in = t.add(zhat, st);
            let logits = self.decode_logits(&mut t, dec_in, b);
            let ce = t.nll(logits, &ids, vec![1.0 / (b * l) as f32; b * l]);
            let target = if self.cfg.vq_loss_full { zfull } else { zhat };
            let td = t.detach(target);
            let commit = t.mse(z, td);
            let qloss = t.mse(zd, target);
            let commit = t.scale(commit, self.cfg.beta as f32);
            let loss = t.add(ce, commit);
            let loss = t.add(loss, qloss);
            (t.scalar(loss), t.scalar(ce), t.backward(loss))
        };
        trainer.apply(&mut self.ps, &grads);
        self.ema_update(&codes, &us, rng);
        (loss_v, ce_v)
    }

    /// Encode token sequences into codes (inference).
    pub fn tokenize(&self, rows: &[Vec<u32>]) -> Vec<Vec<u32>> {
        let ids = flat(rows);
        self.quantize(&self.embed_plain(&ids), rows.len()).0
    }
}

/// Tokenizer evaluation: exact token reconstruction, exact sequence
/// reconstruction, and mean codebook utilization across levels (Table 1).
pub struct TokenizerReport {
    pub token_acc: f64,
    pub seq_acc: f64,
    pub utilization: Vec<f64>,
    /// Token accuracy when decoding from the first k levels only.
    pub partial_acc: Vec<f64>,
}

pub fn evaluate_tokenizer(vq: &VqVae, data: &[Vec<u32>], batch: usize) -> TokenizerReport {
    let k = vq.k();
    let mut used = vec![vec![false; vq.cfg.codebook]; k];
    let (mut tok_ok, mut tok_n, mut seq_ok) = (0usize, 0usize, 0usize);
    let mut part_ok = vec![0usize; k];
    for chunk in data.chunks(batch) {
        let codes = vq.tokenize(chunk);
        for (lvl, c) in codes.iter().enumerate() {
            for &id in c.iter() {
                used[lvl][id as usize] = true;
            }
        }
        let cum = vq.cumulative(&codes, chunk.len());
        for lvl in 0..k {
            let out = vq.decode_tokens(&cum[lvl + 1], chunk.len());
            for (row, tgt) in out.iter().zip(chunk.iter()) {
                let ok = row.iter().zip(tgt.iter()).filter(|(a, b)| a == b).count();
                part_ok[lvl] += ok;
                if lvl == k - 1 {
                    tok_ok += ok;
                    tok_n += tgt.len();
                    if ok == tgt.len() {
                        seq_ok += 1;
                    }
                }
            }
        }
    }
    TokenizerReport {
        token_acc: tok_ok as f64 / tok_n as f64,
        seq_acc: seq_ok as f64 / data.len() as f64,
        utilization: used.iter().map(|u| u.iter().filter(|&&x| x).count() as f64 / u.len() as f64).collect(),
        partial_acc: part_ok.iter().map(|&o| o as f64 / tok_n as f64).collect(),
    }
}
