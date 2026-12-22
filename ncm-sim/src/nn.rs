//! Small transformer building blocks shared by every model in the simulation
//! (VQ-VAE decoder, NCM generator, AR and masked-diffusion baselines).

use candle_core::backend::BackendStorage;
use candle_core::{CpuStorage, CudaStorage, CustomOp2, D, Device, Layout, MetalStorage, Module, Result, Shape, Tensor};
use candle_nn::{Init, Linear, VarBuilder, linear, ops};

pub const NEG_INF: f32 = -1e9;

/// A set of queries that may attend to every key in `keys` (and no other).
/// Used for block-sparse attention: NCM's training sequence is a prefix plus
/// K level blocks, and each block sees only the prefix and itself, so most of
/// a dense N×N score matrix would be masked out anyway.
#[derive(Clone, Debug)]
pub struct Group {
    pub queries: std::ops::Range<usize>,
    pub keys: Vec<std::ops::Range<usize>>,
}

/// How attention is restricted.
#[derive(Clone, Copy)]
pub enum Attn<'a> {
    /// Dense scores with an optional additive [N, N] mask.
    Dense(Option<&'a Tensor>),
    /// Block-sparse: the groups' query ranges must tile 0..N in order.
    Groups(&'a [Group]),
}

/// Gather the key/value rows of `ranges` along the sequence axis (dim 2).
fn gather_rows(t: &Tensor, ranges: &[std::ops::Range<usize>]) -> Result<Tensor> {
    let parts = ranges.iter().map(|r| t.narrow(2, r.start, r.len())).collect::<Result<Vec<_>>>()?;
    if parts.len() == 1 { parts[0].contiguous() } else { Tensor::cat(&parts, 2) }
}

/// Multi-head self-attention with an additive mask.
pub struct Attention {
    qkv: Linear,
    out: Linear,
    heads: usize,
    head_dim: usize,
}

impl Attention {
    pub fn new(dim: usize, heads: usize, vb: VarBuilder) -> Result<Self> {
        assert!(dim % heads == 0, "hidden width must be divisible by heads");
        Ok(Self {
            qkv: linear(dim, 3 * dim, vb.pp("qkv"))?,
            out: linear(dim, dim, vb.pp("out"))?,
            heads,
            head_dim: dim / heads,
        })
    }

    /// `x`: [B, N, dim]. With `Attn::Dense`, the mask is additive [N, N]
    /// (0 = attend, NEG_INF = blocked).
    pub fn forward_attn(&self, x: &Tensor, attn: Attn) -> Result<Tensor> {
        let (b, n, dim) = x.dims3()?;
        let qkv = self
            .qkv
            .forward(x)?
            .reshape((b, n, 3, self.heads, self.head_dim))?
            .permute((2, 0, 3, 1, 4))?; // [3, B, H, N, hd]
        // Scale q (B·H·N·hd values) rather than the scores (B·H·N·N values).
        let scale = 1.0 / (self.head_dim as f64).sqrt();
        let q = (qkv.get(0)? * scale)?.contiguous()?;
        let k = qkv.get(1)?.contiguous()?;
        let v = qkv.get(2)?.contiguous()?;
        let y = match attn {
            Attn::Dense(mask) => {
                let mut att = q.matmul(&k.t()?)?; // [B, H, N, N]
                if let Some(m) = mask {
                    att = att.broadcast_add(m)?;
                }
                softmax(&att)?.matmul(&v)? // [B, H, N, hd]
            }
            Attn::Groups(groups) => {
                debug_assert_eq!(groups.first().map(|g| g.queries.start), Some(0));
                debug_assert_eq!(groups.last().map(|g| g.queries.end), Some(n));
                debug_assert!(groups.windows(2).all(|w| w[0].queries.end == w[1].queries.start));
                let ys = groups
                    .iter()
                    .map(|g| {
                        let qg = q.narrow(2, g.queries.start, g.queries.len())?.contiguous()?;
                        let (kg, vg) = (gather_rows(&k, &g.keys)?, gather_rows(&v, &g.keys)?);
                        softmax(&qg.matmul(&kg.t()?)?)?.matmul(&vg)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Tensor::cat(&ys, 2)?
            }
        };
        let y = y.transpose(1, 2)?.contiguous()?.reshape((b, n, dim))?;
        self.out.forward(&y)
    }
}

/// Attach an analytic backward pass to a result computed by one of candle's
/// fused kernels.
///
/// candle's fused `softmax_last_dim` and `layer_norm` kernels are applied with
/// `apply_op*_no_bwd`: they are fast, but their result carries no gradient.
/// Used on their own they silently froze every parameter below them. Here the
/// fused result `y` is computed first, then `x.apply_op2(&y, op)` returns `y`
/// again (sharing its buffer) while recording `op.bwd` for backprop. The
/// backward only needs `y` (plus `x` for the norm), so far fewer intermediate
/// tensors are kept than with a composite of elementary ops.
macro_rules! passthrough_fwd {
    () => {
        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, y: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
            Ok((y.try_clone(l)?, l.shape().clone()))
        }
        fn cuda_fwd(&self, _: &CudaStorage, _: &Layout, y: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
            Ok((y.try_clone(l)?, l.shape().clone()))
        }
        fn metal_fwd(&self, _: &MetalStorage, _: &Layout, y: &MetalStorage, l: &Layout) -> Result<(MetalStorage, Shape)> {
            Ok((y.try_clone(l)?, l.shape().clone()))
        }
    };
}

/// Softmax over the last dimension: ∂x = y ⊙ (g − Σ g ⊙ y).
struct SoftmaxBwd;

impl CustomOp2 for SoftmaxBwd {
    fn name(&self) -> &'static str {
        "softmax-last-dim-with-bwd"
    }
    passthrough_fwd!();
    fn bwd(&self, _x: &Tensor, _y: &Tensor, y: &Tensor, g: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let gy = (g * y)?;
        let gx = (&gy - y.broadcast_mul(&gy.sum_keepdim(D::Minus1)?)?)?;
        Ok((Some(gx), None))
    }
}

/// Differentiable softmax over the last dimension using candle's fused kernel.
pub fn softmax(x: &Tensor) -> Result<Tensor> {
    let y = ops::softmax_last_dim(&x.contiguous()?)?;
    x.apply_op2(&y, SoftmaxBwd)
}

/// Normalization over the last dimension, x̂ = (x − μ)/σ:
/// ∂x = (g − mean(g) − x̂ ⊙ mean(g ⊙ x̂)) / σ.
struct NormalizeBwd {
    eps: f64,
}

impl CustomOp2 for NormalizeBwd {
    fn name(&self) -> &'static str {
        "normalize-last-dim-with-bwd"
    }
    passthrough_fwd!();
    fn bwd(&self, x: &Tensor, _y: &Tensor, xhat: &Tensor, g: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let xc = x.broadcast_sub(&x.mean_keepdim(D::Minus1)?)?;
        let inv_std = (xc.sqr()?.mean_keepdim(D::Minus1)? + self.eps)?.sqrt()?.recip()?;
        let a = g.mean_keepdim(D::Minus1)?;
        let c = (g * xhat)?.mean_keepdim(D::Minus1)?;
        let gx = g.broadcast_sub(&a)?.sub(&xhat.broadcast_mul(&c)?)?.broadcast_mul(&inv_std)?;
        Ok((Some(gx), None))
    }
}

/// Layer normalization that supports backprop.
///
/// `candle_nn::LayerNorm` sends contiguous inputs to a fused kernel with no
/// backward pass, which once froze every model below its final norm. Here the
/// normalization uses the fused kernel with an analytic backward
/// (`NormalizeBwd`), and the affine part `x̂·w + b` uses ordinary tensor ops.
pub struct Norm {
    weight: Tensor,
    bias: Tensor,
    ones: Tensor,
    zeros: Tensor,
    eps: f32,
}

impl Norm {
    pub fn new(dim: usize, eps: f32, vb: VarBuilder) -> Result<Self> {
        let dev = vb.device().clone();
        Ok(Self {
            weight: vb.get_with_hints(dim, "weight", Init::Const(1.0))?,
            bias: vb.get_with_hints(dim, "bias", Init::Const(0.0))?,
            ones: Tensor::ones(dim, candle_core::DType::F32, &dev)?,
            zeros: Tensor::zeros(dim, candle_core::DType::F32, &dev)?,
            eps,
        })
    }
}

impl Module for Norm {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = x.contiguous()?;
        let y = ops::layer_norm(&x, &self.ones, &self.zeros, self.eps)?;
        let xhat = x.apply_op2(&y, NormalizeBwd { eps: self.eps as f64 })?;
        xhat.broadcast_mul(&self.weight)?.broadcast_add(&self.bias)
    }
}

/// Pre-LN transformer block.
pub struct Block {
    ln1: Norm,
    attn: Attention,
    ln2: Norm,
    fc1: Linear,
    fc2: Linear,
    dropout: f32,
}

impl Block {
    pub fn new(dim: usize, heads: usize, dropout: f32, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ln1: Norm::new(dim, 1e-5, vb.pp("ln1"))?,
            attn: Attention::new(dim, heads, vb.pp("attn"))?,
            ln2: Norm::new(dim, 1e-5, vb.pp("ln2"))?,
            fc1: linear(dim, 4 * dim, vb.pp("fc1"))?,
            fc2: linear(4 * dim, dim, vb.pp("fc2"))?,
            dropout,
        })
    }

    pub fn forward(&self, x: &Tensor, attn: Attn, train: bool) -> Result<Tensor> {
        let h = self.attn.forward_attn(&self.ln1.forward(x)?, attn)?;
        let h = drop(&h, self.dropout, train)?;
        let x = (x + h)?;
        let h = self.fc2.forward(&self.fc1.forward(&self.ln2.forward(&x)?)?.gelu_erf()?)?;
        let h = drop(&h, self.dropout, train)?;
        x + h
    }
}

pub fn drop(x: &Tensor, p: f32, train: bool) -> Result<Tensor> {
    if train && p > 0.0 { ops::dropout(x, p) } else { Ok(x.clone()) }
}

/// A stack of blocks followed by a final layer norm.
pub struct Transformer {
    blocks: Vec<Block>,
    ln_f: Norm,
}

impl Transformer {
    pub fn new(dim: usize, depth: usize, heads: usize, dropout: f32, vb: VarBuilder) -> Result<Self> {
        let blocks = (0..depth)
            .map(|i| Block::new(dim, heads, dropout, vb.pp(format!("block{i}"))))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { blocks, ln_f: Norm::new(dim, 1e-5, vb.pp("ln_f"))? })
    }

    pub fn forward(&self, x: &Tensor, mask: Option<&Tensor>, train: bool) -> Result<Tensor> {
        self.forward_attn(x, Attn::Dense(mask), train)
    }

    pub fn forward_attn(&self, x: &Tensor, attn: Attn, train: bool) -> Result<Tensor> {
        let mut h = x.clone();
        for b in &self.blocks {
            h = b.forward(&h, attn, train)?;
        }
        self.ln_f.forward(&h)
    }
}

/// Build an additive [N, N] mask from a boolean "may attend" predicate.
pub fn mask_from_fn(n: usize, dev: &Device, allow: impl Fn(usize, usize) -> bool) -> Result<Tensor> {
    let mut m = vec![NEG_INF; n * n];
    for i in 0..n {
        for j in 0..n {
            if allow(i, j) {
                m[i * n + j] = 0.0;
            }
        }
    }
    Tensor::from_vec(m, (n, n), dev)
}

/// Per-row log-probability of `targets` under `logits`.
/// `logits`: [M, C]; `targets`: [M] (u32). Returns [M] of -log p.
pub fn nll_per_row(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let logp = ops::log_softmax(logits, D::Minus1)?;
    logp.gather(&targets.unsqueeze(1)?, 1)?.squeeze(1)?.neg()
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use candle_nn::VarMap;

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b).unwrap().abs().unwrap().max_all().unwrap().to_scalar::<f32>().unwrap()
    }

    /// The fused-forward ops must match candle's composite versions in value
    /// and gradient.
    #[test]
    fn fused_ops_match_composite_ops() {
        let dev = Device::Cpu;
        let x = candle_core::Var::randn(0f32, 2.0, (2, 3, 5, 7), &dev).unwrap();
        let w = Tensor::randn(0f32, 1.0, (2, 3, 5, 7), &dev).unwrap();
        let (gamma, beta) = (Tensor::randn(1f32, 0.5, 7, &dev).unwrap(), Tensor::randn(0f32, 0.5, 7, &dev).unwrap());
        type F<'a> = Box<dyn Fn(&Tensor) -> Tensor + 'a>;
        let pairs: Vec<(&str, F, F)> = vec![
            ("softmax", Box::new(|t| softmax(t).unwrap()), Box::new(|t| ops::softmax(t, D::Minus1).unwrap())),
            (
                "layer norm",
                Box::new(|t| {
                    let y = ops::layer_norm(&t.contiguous().unwrap(), &Tensor::ones(7, candle_core::DType::F32, &dev).unwrap(), &Tensor::zeros(7, candle_core::DType::F32, &dev).unwrap(), 1e-5).unwrap();
                    let xh = t.apply_op2(&y, NormalizeBwd { eps: 1e-5 }).unwrap();
                    xh.broadcast_mul(&gamma).unwrap().broadcast_add(&beta).unwrap()
                }),
                Box::new(|t| ops::layer_norm_slow(t, &gamma, &beta, 1e-5).unwrap()),
            ),
        ];
        for (name, fused, composite) in pairs {
            let (yf, yc) = (fused(x.as_tensor()), composite(x.as_tensor()));
            assert!(max_abs_diff(&yf, &yc) < 1e-5, "{name} forward");
            let gf = (&yf * &w).unwrap().sum_all().unwrap().backward().unwrap();
            let gc = (&yc * &w).unwrap().sum_all().unwrap().backward().unwrap();
            let d = max_abs_diff(gf.get(x.as_tensor()).unwrap(), gc.get(x.as_tensor()).unwrap());
            assert!(d < 1e-4, "{name} gradient differs by {d}");
        }
    }

    /// Block-sparse attention must equal dense attention with the matching mask.
    #[test]
    fn grouped_attention_matches_masked_attention() {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let t = Transformer::new(16, 2, 2, 0.0, vb.pp("t")).unwrap();
        // NCM-style layout: prefix of 3, then blocks of 1, 2 and 4.
        let (p, blocks) = (3, [1usize, 2, 4]);
        let mut groups = vec![Group { queries: 0..p, keys: vec![0..p] }];
        let mut start = p;
        for l in blocks {
            groups.push(Group { queries: start..start + l, keys: vec![0..p, start..start + l] });
            start += l;
        }
        let n = start;
        let block_of = |i: usize| groups.iter().position(|g| g.queries.contains(&i)).unwrap();
        let mask = mask_from_fn(n, &dev, |i, j| block_of(j) == 0 || block_of(i) == block_of(j)).unwrap();
        let x = candle_core::Var::randn(0f32, 1.0, (2, n, 16), &dev).unwrap();
        let w = Tensor::randn(0f32, 1.0, (2, n, 16), &dev).unwrap();
        let yd = t.forward(x.as_tensor(), Some(&mask), true).unwrap();
        let yg = t.forward_attn(x.as_tensor(), Attn::Groups(&groups), true).unwrap();
        assert!(max_abs_diff(&yd, &yg) < 1e-5);
        let gd = (&yd * &w).unwrap().sum_all().unwrap().backward().unwrap();
        let gg = (&yg * &w).unwrap().sum_all().unwrap().backward().unwrap();
        for (name, v) in varmap.data().lock().unwrap().iter() {
            let d = max_abs_diff(gd.get(v.as_tensor()).unwrap(), gg.get(v.as_tensor()).unwrap());
            assert!(d < 1e-4, "{name} gradient differs by {d}");
        }
        assert!(max_abs_diff(gd.get(x.as_tensor()).unwrap(), gg.get(x.as_tensor()).unwrap()) < 1e-4);
    }

    /// Every parameter of a masked transformer must receive a gradient.
    /// (Regression test: candle's fused layer-norm and softmax kernels have
    /// no backward pass, which once froze everything below the output head.)
    #[test]
    fn gradients_reach_every_parameter() {
        let dev = Device::Cpu;
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, DType::F32, &dev);
        let t = Transformer::new(16, 2, 2, 0.0, vb.pp("t")).unwrap();
        let x = Tensor::randn(0f32, 1.0, (2, 5, 16), &dev).unwrap();
        let mask = mask_from_fn(5, &dev, |i, j| j <= i).unwrap();
        let loss = t.forward(&x, Some(&mask), true).unwrap().sqr().unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        for (name, v) in varmap.data().lock().unwrap().iter() {
            let g = grads.get(v.as_tensor()).unwrap_or_else(|| panic!("no gradient for {name}"));
            let n = g.abs().unwrap().sum_all().unwrap().to_scalar::<f32>().unwrap();
            assert!(n > 0.0, "zero gradient for {name}");
        }
    }
}
