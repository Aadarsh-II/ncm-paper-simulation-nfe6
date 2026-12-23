# ncm-sim: Next-Concept Modeling in Rust

A small, CPU-only Rust simulation of

> **Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation**
> Kumbong, Khare, Mlauzi, Woen, Ding, Buchanan, Arora, Mirhoseini, Ré. arXiv:2610.14162 (Oct 2026).

The project implements the paper's two-stage method from scratch on top of
[candle](https://github.com/huggingface/candle). It compares NCM against
masked-diffusion and autoregressive baselines on two tasks that need no
downloads: a synthetic story language and Sudoku.

## What NCM is

Diffusion LMs sample in parallel, but they process all `L` positions at every
step and degrade with few steps. NCM instead:

1. **Stage 1: multiscale residual VQ-VAE** (`src/vqvae.rs`). This encodes a
   length-`L` token sequence into `K` levels of discrete codes with lengths
   `ℓ_1 < … < ℓ_K = L`, from coarse to fine. Level `k` quantizes the
   *residual* left by earlier levels:

   ```text
   u_k   = Down_k(z^(k-1))                        (area-resize L → ℓ_k)
   r_k,i = argmin_j ‖u_k,i − e_k,j‖²              (codebook V_k)
   ẑ^(k) = ẑ^(k-1) + R_k(e_k(r_k))                (R_k: interpolate ℓ_k → L, then refine with φ_k)
   z^(k) = z^(k-1) − R_k(e_k(r_k))
   ```

   The tokenizer is trained with **nested dropout**: the hierarchy is cut off
   at a random level, so coarse levels have to carry meaning on their own.
   It also uses a straight-through estimator, EMA codebooks with dead-code
   restarts, and `CE + β·MSE(z, sg ẑ) + MSE(sg z, ẑ)`.
2. **Stage 2: the NCM transformer** (`src/ncm.rs`). With the tokenizer frozen,
   one transformer predicts **all codes of level `k` in parallel** from the
   cumulative reconstruction `ẑ^(k-1)` resized to `ℓ_k` positions.
   - *Training (Algorithm 1)*: all levels are predicted in **one forward
     pass**. Prefix-LM, block-diagonal attention lets each level's block see
     the prompt and itself. The loss is a level-weighted cross-entropy with
     `w_k ∝ ℓ_k^(−α)`. **Conditioning corruption** replaces a share of the
     input codes with random codes, at a rate that falls linearly across
     levels, so the model stays robust to its own sampling errors.
   - *Generation (Algorithm 2)*: `K` forward passes, from coarse to fine, so
     **NFE = K ≪ L**. Early passes are cheap because `ℓ_k` is short. The
     tokenizer decoder maps `ẑ^(K)` to tokens.

Baselines (`src/baselines.rs`):
- **MDLM-style masked diffusion**: absorbing-state ELBO training (1/t
  weighting) and confidence-ordered unmasking in `T` steps (NFE = T).
- **Autoregressive**: a prefix-LM transformer (NFE = L). It has no KV cache,
  so its wall-clock time is pessimistic.
- An independently trained AR model serves as the **reference model for
  generative perplexity**. The paper uses GPT-2 Large for this.

## Tasks

| Task | Paper analogue | Data | Metrics |
|---|---|---|---|
| `stories` | TinyStories / LM1B unconditional generation | A synthetic grammar (`src/data/stories.rs`) with long-range constraints: the hero's name is repeated, pronoun and noun agree with gender, and a later sentence must reuse the object found earlier. L = 48. | Gen. PPL (reference AR), **story%** (whole story exactly grammatical), **sent%** (share of well-formed sentences consistent with the hero and object), unigram entropy H, distinct %, NFE, ms/sample |
| `sudoku` | Sudoku (S-FLM setup) | Generated in Rust (`src/data/sudoku.rs`): random full grids, puzzles carved down to a target clue count with a unique solution. Easy, medium and hard puzzles have 40, 35 and 30 clues. | Completely solved boards %, blank-cell accuracy %, NFE, ms/puzzle |

The tokenizer report mirrors Table 1 of the paper: held-out token and
sequence reconstruction, per-level codebook utilization, and accuracy when
decoding from only the first `k` levels.

## Usage

```bash
cargo build --release
cargo test --release

# Print a multiscale ladder
./target/release/ncm-sim ladder --len 81 --levels 8

# Unconditional generation: tokenizer → NCM → MDLM / AR baselines → reference model → table
./target/release/ncm-sim stories

# Sudoku reasoning
./target/release/ncm-sim sudoku

# Useful knobs (see --help): --levels K, --codebook, --latent, --hidden, --depth,
# --steps, --vq-steps, --batch, --alpha, --corrupt-max/--corrupt-min,
# --nested-dropout, --vq-loss-full, --ncm-only, --seed
./target/release/ncm-sim stories --levels 8 --steps 4000 --alpha 1.0
```

### GPU

GPU support uses candle's CUDA or Metal backend, chosen at build time:

```bash
cargo build --release --features cuda    # NVIDIA (needs the CUDA toolkit / nvcc)
cargo build --release --features cudnn   # NVIDIA with cuDNN
cargo build --release --features metal   # Apple silicon
./target/release/ncm-sim stories                 # --device auto: GPU if present, else CPU
./target/release/ncm-sim sudoku --device cuda --gpu 1
```

The default build is CPU-only. `--device auto` falls back to the CPU when no
GPU backend is compiled in or no GPU is found; `--device cuda` or `metal`
fails with an error instead. At these model sizes a GPU mainly pays off with
a larger `--batch`, `--hidden` and `--depth`.

All three generators (NCM, MDLM and AR) share the hidden width, depth,
batch size, step count and learning-rate schedule (AdamW, warmup, cosine to
a 10% floor, clipping at 1.0).

## Results

### Stories (unconditional generation)

Default settings: K = 6 levels, 4,000 generator steps, CPU (4 threads).
Single run, one seed. Full log:
[`results/stories.txt`](results/stories.txt).

**Tokenizer (held-out).** 100% token and exact-sequence reconstruction,
90.9% mean codebook utilization. Decoding from only the first `k` levels
gives 76.9% token accuracy for k = 1 (a single token for 48 words), 98.5%
for k = 2 and 99.7% for k = 3. This matches the paper's Table 1 trend: the
coarse levels carry most of the content.

| method | NFE | Gen. PPL ↓ | story% ↑ | sent% ↑ | H | ms/sample ↓ |
|---|---:|---:|---:|---:|---:|---:|
| data | – | 1.58 | 100.0 | 100.0 | 3.00 | – |
| **NCM** | **6** | **5.27** | **8.6** | **48.6** | 2.98 | **7.9** |
| MDLM T=6 | 6 | 7.38 | 2.7 | 43.2 | 3.01 | 10.0 |
| MDLM T=16 | 16 | 4.15 | 9.0 | 64.2 | 2.92 | 26.3 |
| MDLM T=48 | 48 | 1.67 | 98.8 | 99.7 | 2.91 | 78.3 |
| AR (no KV cache) | 48 | 1.59 | 96.1 | 98.8 | 3.00 | 92.5 |

Distinct-sample rate is 99–100% for every method.

What this shows:

- **At the same NFE, NCM beats MDLM.** With 6 passes, NCM has lower Gen. PPL
  (5.27 vs 7.38), about 3× as many fully grammatical stories (8.6% vs 2.7%),
  more valid sentences, and is slightly faster per sample.
- **NCM with 6 passes is roughly level with MDLM with 16.** It produces as
  many fully grammatical stories (8.6% vs 9.0%) in 2.7× fewer passes and 3.3×
  less time. MDLM T=16 is still better on Gen. PPL and sent%.
- **The paper's headline claim does not reproduce at this scale.** The paper
  reports NCM at about K passes close to many-step baselines. Here MDLM with
  48 passes and AR reach 96–99% fully grammatical stories, while NCM reaches
  8.6%.
- **Generation is coarse to fine, as in the paper.** Decoding after each
  level, level 1 (one token) already fixes the story's template and hero.
  Levels 2–5 repair local words, for example `she day to read` → `she liked
  to read`. Level 6 changes nothing (see the trajectory in the log).

Caveats:

- **NCM trained 5.2–5.5× longer in wall time.** All models share steps and
  batch size, but an NCM training sequence holds 148 tokens (1 prefix + Σℓ =
  147) against 49 for MDLM and AR. Training took 13,458 s for NCM, against
  2,428 s for MDLM and 2,567 s for AR.
- **NCM looks undertrained.** Its loss was still falling at step 4,000 (7.27
  → about 1.2). Its errors are global: stories run too long, repeat
  segments, or switch the hero's name or gender. The tokenizer is perfect, so
  these errors come from the generator.
- **Level 1 is underused.** It uses only 51% of its codebook (the other levels
  use 98–100%).

### Sudoku

Pending. The run needs a GPU or a long CPU run and will be added here.

### Earlier results were invalid

Up to commit `7a4d950`, no model actually trained below its output head.
candle's `LayerNorm` sends contiguous inputs to a fused kernel applied with
`apply_op3_no_bwd`, and `softmax_last_dim` is applied with
`apply_op1_no_bwd`, so the backward pass stopped at the final layer norm.
Every transformer layer and embedding kept its random initialization: each
model was a linear readout over random features. `src/nn.rs` now pairs the
fused kernels with analytic backward passes, and
`nn::tests::gradients_reach_every_parameter` guards against a repeat. The
old logs are kept in `results/pre-fix/` for reference only.

## Differences from the paper (scale and simplifications)

- **Scale.** Models have about 0.5–1M parameters and train for a few
  thousand steps on 4 CPU cores. The paper trains about 100M-parameter
  models on GPUs for 50k–350k steps. Absolute numbers are not comparable;
  the simulation reproduces the *mechanism* and the *trends* (NFE, cost per
  step, quality versus steps).
- **Data.** Synthetic stories stand in for TinyStories, LM1B and OWT, so
  validity can be checked exactly. A small AR model replaces GPT-2 Large as
  the Gen. PPL judge. XSum and WMT14 are not simulated.
- **Encoder.** It is a token-embedding table, as in the paper (0 encoder
  blocks). `R_k` is linear interpolation followed by a learned per-level
  linear refinement `h + ½φ_k(h)`. The paper does not fully specify this, so
  the form follows next-scale prediction for images.
- **Corruption.** Rates fall linearly from `--corrupt-max` (0.6) to
  `--corrupt-min` (0.1); the paper's selected recipe has a mean of about 0.5.
- **Determinism.** Data and sampling are seeded. Candle's CPU backend does not
  seed weight initialization, so runs vary slightly.
