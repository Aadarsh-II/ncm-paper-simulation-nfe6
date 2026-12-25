# ncm-rattle: Next-Concept Modeling in Rattle

A rewrite of [`../ncm-sim`](../ncm-sim) in
[Rattle](https://github.com/anthropics/rattle), Anthropic's Rust-like,
dependently typed language with machine-checked proofs. Like the original,
it is a small-scale simulation of

> **Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation**
> Kumbong, Khare et al., Stanford, arXiv:2610.14162

It has the same two stages and experiments: a multiscale residual VQ-VAE
tokenizer, the NCM generator that emits all codes of a level in one forward
pass (NFE = K), MDLM and autoregressive baselines, and a separately trained
AR model that scores generative perplexity. See `../ncm-sim/README.md` for
the method and the experiments.

## What changed in the rewrite

Rattle has no package registry, so nothing from crates.io is used:

| Rust version | Rattle version |
|---|---|
| candle (tensors, autodiff, CPU/CUDA/Metal) | `src/tensor.rs`: f32 matrices with a tape-based reverse-mode autodiff. Matmul, block-sparse multi-head attention, layer norm, exact GELU, cross-entropy and MSE are fused kernels with hand-written backward passes, split across threads with `std::thread::scope`. |
| rand | `src/rng.rs`: xoshiro256** seeded by SplitMix64, with Box–Muller normals |
| clap | a small hand-written parser in `src/main.rs` (same flags, minus `--device` and `--gpu`) |
| f64 ladder, solver-based Sudoku check | `checks/`: plain Rattle with contracts, proved in AnTT (below) |

Rattle targets only x86-64 Linux, and it has no GPU backend. This version
therefore runs on the CPU only, and not natively on macOS or Apple silicon.

Every kernel's gradient is checked against central finite differences
(`tensor::tests::gradients_match_finite_differences`), and the AR and MDLM
baselines must memorize and reproduce a sequence
(`baselines::tests::baselines_memorize_and_generate`).

## Layout

| Path | Contents |
|---|---|
| `src/*.rs` | The simulation, in Rattle's Rust dialect. Overflow and bad indices abort, as in Rust, and Rattle proves the code memory-safe without hand-written proofs. |
| `checks/src/lib.rt` | Plain Rattle with contracts: `linear_ladder` (length K, starts at 1, ends at L, strictly increasing) and `is_solved` (true exactly when the board is a valid grid that keeps every clue). |
| `checks/specs/` | The definitions that those contracts use, in AnTT |
| `checks/proofs/` | Loop invariants and proofs, in AnTT |
| `BUILD.bazel`, `MODULE.bazel` | Rattle's Bazel rules, which build and verify everything |
| `dev/` | A Cargo shim that builds the same `.rs` sources with rustc, plus a contract-free copy of `checks`, so the code can be unit-tested where Rattle isn't available |

## Building

Rattle has no prebuilt compiler. Build it from source (about 4–6 h on 12
cores with 32 GB, more on a smaller machine), from a checkout of
`github.com/anthropics/rattle`:

```sh
cd rattle/antt && rustup target add x86_64-unknown-linux-musl
cd ../rattle && ./bootstrap.sh          # writes build/rattle
```

Then, from this folder:

```sh
# Verified build: every proof is checked, then an optimized executable
bazel build :ncm
./bazel-bin/ncm stories

# Quick build without proofs, with the compiler directly
R=/path/to/rattle/rattle
(cd $R && bazel build --output_groups=code //library/{core,os,access,heap,global,alloc,std})
$R/build/rattle build --unproved -O3 --crate-name ncm --output ncm \
    --library-crates core,os,access,heap,global,alloc,std \
    $(for c in core os access heap global alloc std; do echo $c=$R/bazel-bin/library/$c/$c.rti; done) \
    checks=checks/src/lib.rt,core,std ncm=src/main.rs,core,std,checks
./ncm stories
```

`MODULE.bazel` expects the Rattle checkout at `../../anthropics/rattle`;
change `local_path_override`, or set `--override_module` in `user.bazelrc`.

Without Rattle, the development shim runs the same code under rustc:

```sh
cd dev && cargo test --release && cargo run --release -- stories
```

## Usage

```
ncm stories [options]     unconditional generation on a synthetic story language
ncm sudoku  [options]     conditional generation / reasoning on Sudoku
ncm ladder [--len 81] [--levels 8]
```

The options are those of `../ncm-sim` (`--levels`, `--codebook`, `--latent`,
`--hidden`, `--depth`, `--heads`, `--vq-steps`, `--steps`, `--batch`, `--lr`,
`--train-size`, `--eval`, `--alpha`, `--corrupt-max`, `--corrupt-min`,
`--nested-dropout`, `--vq-loss-full`, `--ncm-only`, `--seed`,
`--log-every`); `ncm --help` lists them.

## Status

See the end of this file for which builds and proofs have been run.
