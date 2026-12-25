//! AdamW with linear warmup and cosine decay to a 10% floor, and global-norm
//! gradient clipping (paper Tables 5 and 6). Matches candle's AdamW: weight
//! decay applies to every parameter, decoupled from the gradient.

use crate::tensor::{Grads, Params};

pub struct Trainer {
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pub peak_lr: f64,
    pub floor_lr: f64,
    pub warmup: usize,
    pub total: usize,
    pub weight_decay: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub clip: f64,
    pub step: usize,
}

impl Trainer {
    pub fn new(ps: &Params, peak_lr: f64, weight_decay: f64, beta2: f64, warmup: usize, total: usize) -> Trainer {
        Trainer {
            m: ps.vals.iter().map(|p| vec![0f32; p.len()]).collect(),
            v: ps.vals.iter().map(|p| vec![0f32; p.len()]).collect(),
            peak_lr,
            floor_lr: peak_lr / 10.0,
            warmup,
            total,
            weight_decay,
            beta1: 0.9,
            beta2,
            clip: 1.0,
            step: 0,
        }
    }

    pub fn lr_at(&self, step: usize) -> f64 {
        if step < self.warmup {
            return self.peak_lr * (step + 1) as f64 / self.warmup as f64;
        }
        let span = if self.total > self.warmup { self.total - self.warmup } else { 1 };
        let t = ((step - self.warmup) as f64 / span as f64).min(1.0);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * t).cos());
        self.floor_lr + (self.peak_lr - self.floor_lr) * cos
    }

    /// Clip by global norm and take one AdamW step. Returns the pre-clip norm.
    pub fn apply(&mut self, ps: &mut Params, grads: &Grads) -> f64 {
        let mut sq = 0f64;
        for g in grads.iter().flatten() {
            for &x in g.iter() {
                sq += (x as f64) * (x as f64);
            }
        }
        let norm = sq.sqrt();
        let gscale = if norm > self.clip { (self.clip / (norm + 1e-6)) as f32 } else { 1.0 };
        let lr = self.lr_at(self.step);
        self.step += 1;
        let t = self.step as i32;
        let (b1, b2) = (self.beta1 as f32, self.beta2 as f32);
        let bc1 = 1.0 - self.beta1.powi(t);
        let bc2 = 1.0 - self.beta2.powi(t);
        let decay = (1.0 - lr * self.weight_decay) as f32;
        let step_size = (lr / bc1) as f32;
        let bc2_sqrt = bc2.sqrt() as f32;
        for (p, g) in grads.iter().enumerate() {
            let g = match g {
                Some(g) => g,
                None => continue,
            };
            let (w, m, v) = (&mut ps.vals[p], &mut self.m[p], &mut self.v[p]);
            for i in 0..w.len() {
                let gi = g[i] * gscale;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                w[i] = w[i] * decay - step_size * m[i] / (v[i].sqrt() / bc2_sqrt + 1e-8);
            }
        }
        norm
    }
}
