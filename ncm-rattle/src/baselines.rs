//! Baselines the paper compares against, at small scale:
//!  * `Ar`   – autoregressive prefix-LM transformer (NFE = L).
//!  * `Mdlm` – absorbing-state masked diffusion (MDLM-style ELBO training,
//!    confidence-ordered unmasking; NFE = number of sampling steps T).
//!
//! The AR model is also used, trained separately, as the *reference model*
//! that scores generative perplexity (the paper uses GPT-2 Large for this).

use std::rc::Rc;

use crate::nn::{Embedding, Linear, Transformer, sample_rows};
use crate::rng::Rng;
use crate::tensor::{Id, Params, Pattern, Tape, nll_rows, softmax_plain};
use crate::train::Trainer;
use crate::vqvae::flat;

#[derive(Clone, Copy, PartialEq)]
pub enum Kind {
    Ar,
    Mdlm,
}

#[derive(Clone)]
pub struct SeqConfig {
    pub kind: Kind,
    pub vocab: usize,
    pub prompt_vocab: usize,
    pub prefix: usize,
    pub len: usize,
    pub hidden: usize,
    pub depth: usize,
    pub heads: usize,
    pub dropout: f32,
    /// Prefix and target are aligned cell by cell (needs prefix == len, e.g. a
    /// Sudoku puzzle and its solution): prefix cell i and target cell i share a
    /// position embedding, and a segment embedding tells them apart.
    pub aligned_prefix: bool,
}

pub struct SeqModel {
    pub cfg: SeqConfig,
    pub ps: Params,
    tok_emb: Embedding,
    prompt_emb: Embedding,
    pos_emb: Embedding,
    seg_emb: Option<Embedding>,
    pos_ids: Vec<u32>,
    body: Transformer,
    head: Linear,
    pat: Rc<Pattern>,
}

impl SeqModel {
    pub fn new(cfg: SeqConfig, rng: &mut Rng) -> SeqModel {
        let mut ps = Params::new();
        let (p, n) = (cfg.prefix, cfg.prefix + cfg.len);
        let pat = match cfg.kind {
            Kind::Ar => Pattern::from_fn(n, |i, j| j < p || (i >= p && j <= i)),
            Kind::Mdlm => Pattern::dense(n),
        };
        assert!(!cfg.aligned_prefix || p == cfg.len, "aligned_prefix needs prefix == len");
        let pos_ids: Vec<u32> = if cfg.aligned_prefix {
            (0..p).chain(0..cfg.len).map(|i| i as u32).collect()
        } else {
            (0..n).map(|i| i as u32).collect()
        };
        let h = cfg.hidden;
        let seg_emb = if cfg.aligned_prefix { Some(Embedding::new(&mut ps, rng, "seg_emb", 2, h)) } else { None };
        // Extra id = BOS (AR) or MASK (MDLM).
        let tok_emb = Embedding::new(&mut ps, rng, "tok_emb", cfg.vocab + 1, h);
        let pv = if cfg.prompt_vocab > 0 { cfg.prompt_vocab } else { 1 };
        let prompt_emb = Embedding::new(&mut ps, rng, "prompt_emb", pv, h);
        let pos_emb = Embedding::new(&mut ps, rng, "pos_emb", n, h);
        let body = Transformer::new(&mut ps, rng, "body", h, cfg.depth, cfg.heads, cfg.dropout);
        let head = Linear::new(&mut ps, rng, "head", h, cfg.vocab);
        SeqModel { cfg, ps, tok_emb, prompt_emb, pos_emb, seg_emb, pos_ids, body, head, pat: Rc::new(pat) }
    }

    fn special(&self) -> u32 {
        self.cfg.vocab as u32
    }

    /// Logits `[B·L, vocab]` at the L target positions; `tgt_in` is `[B·L]`.
    fn forward(&self, t: &mut Tape, prompt: Option<&[Vec<u32>]>, tgt_in: &[u32], b: usize) -> Id {
        let p = self.cfg.prefix;
        let l = self.cfg.len;
        let pre = match prompt {
            Some(rows) => self.prompt_emb.fwd(t, &flat(rows)),
            None => self.prompt_emb.fwd(t, &vec![0u32; b * p]),
        };
        let tok = self.tok_emb.fwd(t, tgt_in);
        let x = t.cat(&[pre, tok], b);
        let mut pos = self.pos_emb.fwd(t, &self.pos_ids);
        if let Some(seg) = self.seg_emb {
            let ids: Vec<u32> = (0..p + l).map(|i| if i >= p { 1 } else { 0 }).collect();
            let s = seg.fwd(t, &ids);
            pos = t.add(pos, s);
        }
        let x = t.add_tiled(x, pos);
        let h = self.body.fwd(t, x, b, &self.pat);
        let h = t.narrow(h, b, p, l);
        self.head.fwd(t, h)
    }

    /// AR teacher-forcing input: [BOS, y_1 .. y_{L-1}] for each row.
    fn shift_right(&self, rows: &[Vec<u32>]) -> Vec<u32> {
        let l = self.cfg.len;
        let mut v = Vec::with_capacity(rows.len() * l);
        for r in rows.iter() {
            v.push(self.special());
            v.extend_from_slice(&r[..l - 1]);
        }
        v
    }

    pub fn train_step(&mut self, rows: &[Vec<u32>], prompt: Option<&[Vec<u32>]>, trainer: &mut Trainer, rng: &mut Rng) -> f32 {
        let b = rows.len();
        let l = self.cfg.len;
        let x = flat(rows);
        let (inp, w) = match self.cfg.kind {
            Kind::Ar => (self.shift_right(rows), vec![1.0 / (b * l) as f32; b * l]),
            Kind::Mdlm => {
                // t ~ U(ε, 1); mask each token w.p. t; ELBO weight 1/t on masked tokens.
                let mut inp = x.clone();
                let mut w = vec![0f32; b * l];
                for i in 0..b {
                    let t = rng.uniform(1e-3, 1.0);
                    for j in 0..l {
                        if rng.bool(t) {
                            inp[i * l + j] = self.special();
                            w[i * l + j] = (1.0 / t) as f32 / (b * l) as f32;
                        }
                    }
                }
                (inp, w)
            }
        };
        let (loss_v, grads) = {
            let mut t = Tape::new(&self.ps, true, true, rng.fork());
            let logits = self.forward(&mut t, prompt, &inp, b);
            let loss = t.nll(logits, &x, w);
            (t.scalar(loss), t.backward(loss))
        };
        trainer.apply(&mut self.ps, &grads);
        loss_v
    }

    fn logits_eval(&self, prompt: Option<&[Vec<u32>]>, inp: &[u32], b: usize) -> Vec<f32> {
        let mut t = Tape::new(&self.ps, false, false, Rng::new(0));
        let logits = self.forward(&mut t, prompt, inp, b);
        t.take_val(logits)
    }

    /// Generate `b` sequences. For AR, `steps` is ignored (NFE = L).
    /// For MDLM, `steps` = T denoising steps with confidence-ordered unmasking.
    pub fn generate(&self, b: usize, prompt: Option<&[Vec<u32>]>, steps: usize, temperature: f64, rng: &mut Rng) -> Vec<Vec<u32>> {
        let l = self.cfg.len;
        let v = self.cfg.vocab;
        let nt = self.ps.threads;
        let mut cur = vec![vec![self.special(); l]; b];
        match self.cfg.kind {
            Kind::Ar => {
                // No KV cache: every step re-runs the full (causally masked) sequence.
                for t in 0..l {
                    let mut inp = vec![self.special(); b * l];
                    for (i, row) in cur.iter().enumerate() {
                        inp[i * l + 1..i * l + 1 + t].copy_from_slice(&row[..t]);
                    }
                    let logits = self.logits_eval(prompt, &inp, b);
                    let mut at_t = Vec::with_capacity(b * v);
                    for i in 0..b {
                        at_t.extend_from_slice(&logits[(i * l + t) * v..(i * l + t + 1) * v]);
                    }
                    let next = sample_rows(nt, &at_t, v, temperature, rng);
                    for (row, &tok) in cur.iter_mut().zip(next.iter()) {
                        row[t] = tok;
                    }
                }
            }
            Kind::Mdlm => {
                let steps = if steps < 1 { 1 } else if steps > l { l } else { steps };
                for s in 1..=steps {
                    let inp = flat(&cur);
                    let logits = self.logits_eval(prompt, &inp, b);
                    let pick = sample_rows(nt, &logits, v, temperature, rng);
                    let probs = softmax_plain(nt, &logits, v);
                    let target = (l * s + steps - 1) / steps;
                    for i in 0..b {
                        let row = &mut cur[i];
                        let done = row.iter().filter(|&&t| t != self.special()).count();
                        let mut masked: Vec<usize> = (0..l).filter(|&j| row[j] == self.special()).collect();
                        let conf = |j: usize| probs[(i * l + j) * v + pick[i * l + j] as usize];
                        masked.sort_by(|&a, &c| {
                            let (ca, cc) = (conf(a), conf(c));
                            if cc < ca {
                                std::cmp::Ordering::Less
                            } else if cc > ca {
                                std::cmp::Ordering::Greater
                            } else {
                                std::cmp::Ordering::Equal
                            }
                        });
                        let take = if target > done { target - done } else { 0 };
                        for &j in masked.iter().take(take) {
                            row[j] = pick[i * l + j];
                        }
                    }
                }
            }
        }
        cur
    }

    /// Per-token negative log-likelihood (AR only; used for Gen. PPL).
    pub fn token_nll(&self, rows: &[Vec<u32>], prompt: Option<&[Vec<u32>]>) -> Vec<Vec<f32>> {
        assert!(self.cfg.kind == Kind::Ar);
        let b = rows.len();
        let l = self.cfg.len;
        let logits = self.logits_eval(prompt, &self.shift_right(rows), b);
        let nll = nll_rows(&logits, self.cfg.vocab, &flat(rows));
        nll.chunks(l).map(|c| c.to_vec()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both baselines must memorize a tiny dataset and reproduce it greedily.
    #[test]
    fn baselines_memorize_and_generate() {
        let mut rng = Rng::new(0);
        let seq: Vec<u32> = vec![3, 1, 4, 1, 5, 9, 2, 6, 5, 3];
        for kind in [Kind::Ar, Kind::Mdlm] {
            let cfg = SeqConfig { kind, vocab: 10, prompt_vocab: 1, prefix: 1, len: 10, hidden: 32, depth: 2, heads: 2, dropout: 0.0, aligned_prefix: false };
            let mut m = SeqModel::new(cfg, &mut rng);
            let mut tr = Trainer::new(&m.ps, 3e-3, 0.0, 0.99, 10, 300);
            let rows = vec![seq.clone(); 8];
            for _ in 0..300 {
                m.train_step(&rows, None, &mut tr, &mut rng);
            }
            let out = m.generate(2, None, 10, 0.0, &mut rng);
            assert_eq!(out[0], seq, "{}", if kind == Kind::Ar { "ar" } else { "mdlm" });
        }
    }
}
