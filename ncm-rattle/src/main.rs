//! ncm-rattle: a small-scale Rattle simulation of
//! "Next-Concept Modeling: Fast, Parallel Coarse-to-Fine Text Generation"
//! (Kumbong, Khare et al., arXiv:2610.14162).
//!
//! The simulation is written in Rattle's Rust dialect (`.rs` files), which
//! Rattle proves memory-safe without hand-written proofs; the result checkers
//! and the multiscale ladder live in the `checks` crate, plain Rattle with
//! contracts and machine-checked proofs.
//!
//! Experiments:
//!   stories  – unconditional generation on a synthetic story language
//!              (NCM vs. masked diffusion vs. autoregressive).
//!   sudoku   – conditional reasoning on Sudoku (solved % by difficulty).
//!   ladder   – print a multiscale ladder ℓ_1..ℓ_K.

mod baselines;
mod data;
mod metrics;
mod ncm;
mod nn;
mod rng;
mod scales;
mod tensor;
mod train;
mod vqvae;

use std::time::Instant;

use baselines::{Kind, SeqConfig, SeqModel};
use data::{stories, sudoku};
use ncm::{Ncm, NcmConfig};
use rng::Rng;
use train::Trainer;
use vqvae::{VqConfig, VqVae, evaluate_tokenizer};

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Common {
    levels: Option<usize>,
    codebook: Option<usize>,
    latent: Option<usize>,
    hidden: usize,
    depth: usize,
    heads: usize,
    vq_steps: Option<usize>,
    steps: Option<usize>,
    batch: usize,
    lr: f64,
    train_size: Option<usize>,
    eval: Option<usize>,
    alpha: f64,
    corrupt_max: f64,
    corrupt_min: f64,
    nested_dropout: f64,
    vq_loss_full: bool,
    ncm_only: bool,
    seed: u64,
    log_every: usize,
}

impl Common {
    fn defaults() -> Common {
        Common {
            levels: None,
            codebook: None,
            latent: None,
            hidden: 128,
            depth: 4,
            heads: 4,
            vq_steps: None,
            steps: None,
            batch: 64,
            lr: 1e-3,
            train_size: None,
            eval: None,
            alpha: 0.5,
            corrupt_max: 0.6,
            corrupt_min: 0.1,
            nested_dropout: 0.5,
            vq_loss_full: false,
            ncm_only: false,
            seed: 42,
            log_every: 100,
        }
    }
}

const USAGE: &str = "ncm-rattle: Rattle simulation of Next-Concept Modeling (NCM, arXiv:2610.14162)

usage:
  ncm-rattle stories [options]     unconditional generation on a synthetic story language
  ncm-rattle sudoku  [options]     conditional generation / reasoning on Sudoku
  ncm-rattle ladder [--len 81] [--levels 8]

options:
  --levels K          number of levels K (= NCM sampling steps / NFE)
  --codebook V        codes per level codebook |V_k|
  --latent d          tokenizer latent width
  --hidden H          hidden width of the generators (default 128)
  --depth D           transformer depth of the generators (default 4)
  --heads N           attention heads (default 4)
  --vq-steps S        tokenizer training steps
  --steps S           generator training steps (shared by NCM and baselines)
  --batch B           batch size (default 64)
  --lr LR             peak learning rate (default 1e-3)
  --train-size N      training-set size
  --eval N            evaluation samples (stories) or puzzles per difficulty (sudoku)
  --alpha A           loss weighting exponent (default 0.5)
  --corrupt-max R     conditioning corruption at the coarsest level (default 0.6)
  --corrupt-min R     ... at the finest conditioning level (default 0.1)
  --nested-dropout P  probability of truncating the hierarchy (default 0.5)
  --vq-loss-full      VQ losses on the full hierarchy instead of the cutoff
  --ncm-only          skip the baselines
  --seed S            random seed (default 42)
  --log-every N       log every N steps (default 100)";

fn fail(msg: &str) -> ! {
    eprintln!("error: {msg}\n\n{USAGE}");
    std::process::exit(2)
}

fn num<T: std::str::FromStr>(flag: &str, v: Option<&String>) -> T {
    match v {
        Some(s) => match s.parse::<T>() {
            Ok(x) => x,
            Err(_) => fail(&format!("bad value {s:?} for {flag}")),
        },
        None => fail(&format!("{flag} needs a value")),
    }
}

fn parse_common(args: &[String]) -> Common {
    let mut c = Common::defaults();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].as_str();
        let v = args.get(i + 1);
        let mut takes = true;
        match flag {
            "--levels" => c.levels = Some(num(flag, v)),
            "--codebook" => c.codebook = Some(num(flag, v)),
            "--latent" => c.latent = Some(num(flag, v)),
            "--hidden" => c.hidden = num(flag, v),
            "--depth" => c.depth = num(flag, v),
            "--heads" => c.heads = num(flag, v),
            "--vq-steps" => c.vq_steps = Some(num(flag, v)),
            "--steps" => c.steps = Some(num(flag, v)),
            "--batch" => c.batch = num(flag, v),
            "--lr" => c.lr = num(flag, v),
            "--train-size" => c.train_size = Some(num(flag, v)),
            "--eval" => c.eval = Some(num(flag, v)),
            "--alpha" => c.alpha = num(flag, v),
            "--corrupt-max" => c.corrupt_max = num(flag, v),
            "--corrupt-min" => c.corrupt_min = num(flag, v),
            "--nested-dropout" => c.nested_dropout = num(flag, v),
            "--seed" => c.seed = num(flag, v),
            "--log-every" => c.log_every = num(flag, v),
            "--vq-loss-full" => {
                c.vq_loss_full = true;
                takes = false;
            }
            "--ncm-only" => {
                c.ncm_only = true;
                takes = false;
            }
            _ => fail(&format!("unknown option {flag}")),
        }
        i += if takes { 2 } else { 1 };
    }
    if c.log_every == 0 {
        c.log_every = 1;
    }
    c
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        println!("{USAGE}");
        return;
    }
    match args[0].as_str() {
        "ladder" => {
            let (mut len, mut levels) = (81usize, 8usize);
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--len" => len = num("--len", args.get(i + 1)),
                    "--levels" => levels = num("--levels", args.get(i + 1)),
                    f => fail(&format!("unknown option {f}")),
                }
                i += 2;
            }
            if levels < 1 || levels > len {
                fail("need 1 <= levels <= len");
            }
            let lad = scales::linear_ladder(len, levels);
            let sum: usize = lad.iter().sum();
            println!("ladder (K={levels}, L={len}): {lad:?}  Σℓ = {sum}");
        }
        "stories" => run_stories(parse_common(&args[1..])),
        "sudoku" => run_sudoku(parse_common(&args[1..])),
        other => fail(&format!("unknown command {other}")),
    }
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

fn header(s: &str) {
    let pad = if s.len() < 70 { 70 - s.len() } else { 0 };
    println!("\n=== {s} {}", "=".repeat(pad));
}

fn sample_batch<T: Clone>(data: &[T], b: usize, rng: &mut Rng) -> Vec<T> {
    (0..b).map(|_| data[rng.below(data.len())].clone()).collect()
}

fn pct(x: f64) -> String {
    format!("{:.1}%", 100.0 * x)
}

/// Train the multiscale residual VQ-VAE on target sequences and report Table 1-style metrics.
fn train_tokenizer(cfg: VqConfig, data: &[Vec<u32>], test: &[Vec<u32>], c: &Common, steps: usize, rng: &mut Rng) -> VqVae {
    header("Stage 1: multiscale residual VQ-VAE tokenizer");
    let mut vq = VqVae::new(cfg, rng);
    let sum: usize = vq.cfg.ladder.iter().sum();
    println!(
        "ladder ℓ = {:?} (K={}, Σℓ={}), |V_k|={}, d={}, params={}",
        vq.cfg.ladder,
        vq.k(),
        sum,
        vq.cfg.codebook,
        vq.cfg.dim,
        vq.ps.count()
    );
    let mut tr = Trainer::new(&vq.ps, c.lr, 0.01, 0.99, steps / 20 + 1, steps);
    let t0 = Instant::now();
    for step in 0..steps {
        let rows = sample_batch(data, c.batch, rng);
        let (loss, ce) = vq.train_step(&rows, &mut tr, rng);
        if step % c.log_every == 0 || step + 1 == steps {
            println!("  vq step {step:5}  loss {loss:.4}  recon-CE {ce:.4}  ({:.0}s)", t0.elapsed().as_secs_f64());
        }
    }
    let rep = evaluate_tokenizer(&vq, test, 128);
    let mean_util = rep.utilization.iter().sum::<f64>() / rep.utilization.len() as f64;
    println!(
        "Tokenizer (held-out): token recon acc {:.2}%  exact-sequence recon {:.2}%  mean utilization {:.1}%",
        100.0 * rep.token_acc,
        100.0 * rep.seq_acc,
        100.0 * mean_util
    );
    let parts: Vec<String> = rep.partial_acc.iter().enumerate().map(|(k, a)| format!("k={}:{}", k + 1, pct(*a))).collect();
    println!("  token acc decoding from first k levels: {}", parts.join("  "));
    let utils: Vec<String> = rep.utilization.iter().map(|u| format!("{:.0}%", 100.0 * u)).collect();
    println!("  per-level utilization: {}", utils.join(" "));
    vq
}

fn log_step(name: &str, step: usize, steps: usize, every: usize, loss: f32, t0: &Instant) {
    if step % every == 0 || step + 1 == steps {
        println!("  {name} step {step:5}  loss {loss:.4}  ({:.0}s)", t0.elapsed().as_secs_f64());
    }
}

fn ncm_config(c: &Common, prefix: usize, aligned_prefix: bool) -> NcmConfig {
    NcmConfig {
        aligned_prefix,
        hidden: c.hidden,
        depth: c.depth,
        heads: c.heads,
        dropout: 0.1,
        prefix,
        alpha: c.alpha,
        corrupt_max: c.corrupt_max,
        corrupt_min: c.corrupt_min,
    }
}

// ---------------------------------------------------------------------------
// Unconditional generation: synthetic stories
// ---------------------------------------------------------------------------

struct GenRow {
    name: String,
    nfe: usize,
    samples: Vec<Vec<u32>>,
    secs_per_seq: f64,
}

fn train_seq(m: &mut SeqModel, name: &str, steps: usize, data: &[Vec<u32>], c: &Common, rng: &mut Rng) {
    let mut tr = Trainer::new(&m.ps, c.lr, 0.1, 0.95, steps / 20 + 1, steps);
    println!("{name} params={}", m.ps.count());
    let t0 = Instant::now();
    for step in 0..steps {
        let rows = sample_batch(data, c.batch, rng);
        let loss = m.train_step(&rows, None, &mut tr, rng);
        log_step(name, step, steps, c.log_every, loss, &t0);
    }
    println!("  {name} training time {:.0}s", t0.elapsed().as_secs_f64());
}

/// Generate `n` samples in batches of `bs` and time them.
fn time_gen<F: FnMut(usize) -> Vec<Vec<u32>>>(n: usize, bs: usize, mut f: F) -> (Vec<Vec<u32>>, f64) {
    let t0 = Instant::now();
    let mut out: Vec<Vec<u32>> = Vec::new();
    while out.len() < n {
        let want = if n - out.len() < bs { n - out.len() } else { bs };
        out.extend(f(want));
    }
    (out, t0.elapsed().as_secs_f64() / n as f64)
}

fn run_stories(c: Common) {
    println!("device: CPU ({} threads)", tensor::Params::new().threads);
    let mut rng = Rng::new(c.seed);
    let vocab = stories::Vocab::new();
    let l = stories::LEN;
    let train = stories::dataset(c.train_size.unwrap_or(20_000), &vocab, &mut rng);
    let test = stories::dataset(1_000, &vocab, &mut rng);
    let k = c.levels.unwrap_or(6);
    let steps = c.steps.unwrap_or(4_000);
    let n_eval = c.eval.unwrap_or(256);
    println!("Synthetic stories: vocab {}, L = {l}, train {} / test {}", vocab.len(), train.len(), test.len());
    println!("example: {}", vocab.decode(&train[0]));

    let vq_cfg = VqConfig {
        vocab: vocab.len(),
        ladder: scales::linear_ladder(l, k),
        codebook: c.codebook.unwrap_or(512),
        dim: c.latent.unwrap_or(128),
        dec_depth: 2,
        dec_heads: 4,
        dropout: 0.1,
        beta: 0.25,
        ema_decay: 0.99,
        nested_dropout: c.nested_dropout,
        vq_loss_full: c.vq_loss_full,
    };
    let vq = train_tokenizer(vq_cfg, &train, &test, &c, c.vq_steps.unwrap_or(1_500), &mut rng);

    header("Stage 2: NCM generator");
    let mut ncm = Ncm::new(ncm_config(&c, 1, false), &vq, &mut rng);
    println!(
        "NCM params={}  K={}  α={}  corruption {:.2}→{:.2}",
        ncm.ps.count(),
        ncm.k(),
        c.alpha,
        ncm.corrupt_rate(0),
        ncm.corrupt_rate(if ncm.k() >= 2 { ncm.k() - 2 } else { 0 })
    );
    let mut tr = Trainer::new(&ncm.ps, c.lr, 0.1, 0.95, steps / 20 + 1, steps);
    let t0 = Instant::now();
    for step in 0..steps {
        let rows = sample_batch(&train, c.batch, &mut rng);
        let loss = ncm.train_step(&vq, &rows, None, &mut tr, &mut rng);
        log_step("ncm", step, steps, c.log_every, loss, &t0);
    }
    println!("  NCM training time {:.0}s", t0.elapsed().as_secs_f64());

    let mk = |kind| SeqConfig {
        kind,
        vocab: vocab.len(),
        prompt_vocab: 1,
        prefix: 1,
        len: l,
        hidden: c.hidden,
        depth: c.depth,
        heads: c.heads,
        dropout: 0.1,
        aligned_prefix: false,
    };

    let mut rows: Vec<GenRow> = Vec::new();
    let eval_bs = 64;
    let (s, t) = time_gen(n_eval, eval_bs, |b| ncm.generate(&vq, b, None, 1.0, &mut rng, false).0);
    rows.push(GenRow { name: "NCM (ours)".to_string(), nfe: ncm.k(), samples: s, secs_per_seq: t });

    if !c.ncm_only {
        header("Baselines (same width/depth/steps/batch)");
        let mut mdlm = SeqModel::new(mk(Kind::Mdlm), &mut rng);
        train_seq(&mut mdlm, "mdlm", steps, &train, &c, &mut rng);
        for t_steps in [ncm.k(), 16, l] {
            let (s, t) = time_gen(n_eval, eval_bs, |b| mdlm.generate(b, None, t_steps, 1.0, &mut rng));
            rows.push(GenRow { name: format!("MDLM T={t_steps}"), nfe: t_steps, samples: s, secs_per_seq: t });
        }
        let mut ar = SeqModel::new(mk(Kind::Ar), &mut rng);
        train_seq(&mut ar, "ar", steps, &train, &c, &mut rng);
        let (s, t) = time_gen(n_eval, eval_bs, |b| ar.generate(b, None, 0, 1.0, &mut rng));
        rows.push(GenRow { name: "AR (no KV cache)".to_string(), nfe: l, samples: s, secs_per_seq: t });
    }

    header("Reference model for Gen. PPL (independent AR, 2× steps)");
    let mut judge = SeqModel::new(mk(Kind::Ar), &mut rng);
    train_seq(&mut judge, "judge", 2 * steps, &train, &c, &mut rng);

    header("Results: unconditional generation");
    let n_data = if n_eval < test.len() { n_eval } else { test.len() };
    let data_rows: Vec<Vec<u32>> = test[..n_data].to_vec();
    let score = |samples: &[Vec<u32>]| -> f64 {
        let mut nll = Vec::new();
        for ch in samples.chunks(128) {
            nll.extend(judge.token_nll(ch, None));
        }
        metrics::gen_ppl(samples, &nll, 0)
    };
    let valid = |samples: &[Vec<u32>]| -> f64 {
        let ok = samples.iter().filter(|s| stories::is_valid(&vocab.words_of(s))).count();
        ok as f64 / samples.len() as f64
    };
    let sent_valid = |samples: &[Vec<u32>]| -> f64 {
        let (mut ok, mut n) = (0, 0);
        for s in samples.iter() {
            let (a, b) = stories::sentence_validity(&vocab.words_of(s));
            ok += a;
            n += b;
        }
        ok as f64 / (if n == 0 { 1 } else { n }) as f64
    };
    let v = vocab.len();
    println!("{:<18} {:>5} {:>10} {:>9} {:>9} {:>7} {:>9} {:>12}", "method", "NFE", "Gen.PPL↓", "story%↑", "sent%↑", "H", "distinct", "ms/sample↓");
    println!(
        "{:<18} {:>5} {:>10.3} {:>9.1} {:>9.1} {:>7.3} {:>9.2} {:>12}",
        "data",
        "-",
        score(&data_rows),
        100.0 * valid(&data_rows),
        100.0 * sent_valid(&data_rows),
        metrics::unigram_entropy(&data_rows, Some(0), v),
        metrics::distinct(&data_rows),
        "-"
    );
    for r in rows.iter() {
        println!(
            "{:<18} {:>5} {:>10.3} {:>9.1} {:>9.1} {:>7.3} {:>9.2} {:>12.2}",
            r.name,
            r.nfe,
            score(&r.samples),
            100.0 * valid(&r.samples),
            100.0 * sent_valid(&r.samples),
            metrics::unigram_entropy(&r.samples, Some(0), v),
            metrics::distinct(&r.samples),
            1e3 * r.secs_per_seq
        );
    }
    println!("story% = whole story exactly grammatical; sent% = well-formed, consistent sentences");

    header("NCM generation trajectory (decoded after each level, coarse → fine)");
    let (_, traj) = ncm.generate(&vq, 1, None, 1.0, &mut rng, true);
    for (k, out) in traj.iter().enumerate() {
        println!("  level {:2} (ℓ={:2}): {}", k + 1, vq.cfg.ladder[k], vocab.decode(&out[0]));
    }
    for r in rows.iter() {
        println!("\n{} samples:", r.name);
        for s in r.samples.iter().take(3) {
            println!("  - {}", vocab.decode(s));
        }
    }
}

// ---------------------------------------------------------------------------
// Reasoning: Sudoku
// ---------------------------------------------------------------------------

struct SudokuRow {
    name: String,
    nfe: usize,
    solved: Vec<f64>,
    cells: Vec<f64>,
    ms: f64,
}

fn eval_sudoku<F: FnMut(&[Vec<u32>]) -> Vec<Vec<u32>>>(name: &str, nfe: usize, tests: &[(&str, usize, Vec<sudoku::Puzzle>)], mut gen_fn: F) -> SudokuRow {
    let mut solved = Vec::new();
    let mut cells = Vec::new();
    let t0 = Instant::now();
    let mut total = 0;
    for (_, _, set) in tests.iter() {
        let (mut ok, mut cell_ok, mut cell_n) = (0usize, 0usize, 0usize);
        for ch in set.chunks(50) {
            let clues: Vec<Vec<u32>> = ch.iter().map(|p| p.clues.clone()).collect();
            let out = gen_fn(&clues);
            for (p, o) in ch.iter().zip(out.iter()) {
                if sudoku::is_solved(&p.clues, o) {
                    ok += 1;
                }
                for i in 0..sudoku::CELLS {
                    if p.clues[i] == 0 {
                        if o[i] == p.solution[i] {
                            cell_ok += 1;
                        }
                        cell_n += 1;
                    }
                }
            }
            total += ch.len();
        }
        solved.push(100.0 * ok as f64 / set.len() as f64);
        cells.push(100.0 * cell_ok as f64 / cell_n as f64);
    }
    SudokuRow { name: name.to_string(), nfe, solved, cells, ms: 1e3 * t0.elapsed().as_secs_f64() / total as f64 }
}

fn run_sudoku(c: Common) {
    let threads = tensor::Params::new().threads;
    println!("device: CPU ({threads} threads)");
    let mut rng = Rng::new(c.seed);
    let n_train = c.train_size.unwrap_or(20_000);
    let n_eval = c.eval.unwrap_or(100);
    let k = c.levels.unwrap_or(8);
    let steps = c.steps.unwrap_or(3_000);

    header("Data");
    let t0 = Instant::now();
    let train = sudoku::dataset(n_train, (30, 45), c.seed, threads);
    let mut tests: Vec<(&str, usize, Vec<sudoku::Puzzle>)> = Vec::new();
    for (i, (name, clues)) in [("easy", 40usize), ("medium", 35), ("hard", 30)].iter().enumerate() {
        tests.push((name, *clues, sudoku::dataset(n_eval, (*clues, *clues), c.seed + 1000 + i as u64, threads)));
    }
    println!(
        "{} training puzzles (30–45 clues, unique solutions) + {}×3 test puzzles in {:.1}s",
        train.len(),
        n_eval,
        t0.elapsed().as_secs_f64()
    );
    let solutions: Vec<Vec<u32>> = train.iter().map(|p| p.solution.clone()).collect();
    let mut test_solutions: Vec<Vec<u32>> = Vec::new();
    for t in tests.iter() {
        for p in t.2.iter() {
            test_solutions.push(p.solution.clone());
        }
    }

    let vq_cfg = VqConfig {
        vocab: sudoku::VOCAB,
        ladder: scales::linear_ladder(sudoku::CELLS, k),
        codebook: c.codebook.unwrap_or(16),
        dim: c.latent.unwrap_or(64),
        dec_depth: 1,
        dec_heads: 4,
        dropout: 0.0,
        beta: 0.25,
        ema_decay: 0.99,
        nested_dropout: c.nested_dropout,
        vq_loss_full: c.vq_loss_full,
    };
    let vq = train_tokenizer(vq_cfg, &solutions, &test_solutions, &c, c.vq_steps.unwrap_or(1_000), &mut rng);

    let batch = |rng: &mut Rng| -> (Vec<Vec<u32>>, Vec<Vec<u32>>) {
        let ps = sample_batch(&train, c.batch, rng);
        (ps.iter().map(|p| p.solution.clone()).collect(), ps.iter().map(|p| p.clues.clone()).collect())
    };

    header("Stage 2: NCM generator (prefix = puzzle)");
    let mut ncm = Ncm::new(ncm_config(&c, sudoku::CELLS, true), &vq, &mut rng);
    println!("NCM params={}  K={}", ncm.ps.count(), ncm.k());
    let mut tr = Trainer::new(&ncm.ps, c.lr, 0.1, 0.95, steps / 20 + 1, steps);
    let t0 = Instant::now();
    for step in 0..steps {
        let (x, p) = batch(&mut rng);
        let loss = ncm.train_step(&vq, &x, Some(&p), &mut tr, &mut rng);
        log_step("ncm", step, steps, c.log_every, loss, &t0);
    }

    let mut results: Vec<SudokuRow> = Vec::new();
    results.push(eval_sudoku("NCM (ours)", ncm.k(), &tests, |p| ncm.generate(&vq, p.len(), Some(p), 0.0, &mut Rng::new(0), false).0));

    if !c.ncm_only {
        let mk = |kind| SeqConfig {
            kind,
            vocab: sudoku::VOCAB,
            prompt_vocab: sudoku::VOCAB,
            prefix: sudoku::CELLS,
            len: sudoku::CELLS,
            hidden: c.hidden,
            depth: c.depth,
            heads: c.heads,
            dropout: 0.1,
            aligned_prefix: true,
        };
        for kind in [Kind::Mdlm, Kind::Ar] {
            let name = if kind == Kind::Ar { "ar" } else { "mdlm" };
            header(&format!("Baseline: {name}"));
            let mut m = SeqModel::new(mk(kind), &mut rng);
            println!("{name} params={}", m.ps.count());
            let mut tr = Trainer::new(&m.ps, c.lr, 0.1, 0.95, steps / 20 + 1, steps);
            let t0 = Instant::now();
            for step in 0..steps {
                let (x, p) = batch(&mut rng);
                let loss = m.train_step(&x, Some(&p), &mut tr, &mut rng);
                log_step(name, step, steps, c.log_every, loss, &t0);
            }
            if kind == Kind::Ar {
                results.push(eval_sudoku("AR (greedy)", sudoku::CELLS, &tests, |p| m.generate(p.len(), Some(p), 0, 0.0, &mut rng)));
            } else {
                for t in [ncm.k(), 16, 32] {
                    results.push(eval_sudoku(&format!("MDLM T={t}"), t, &tests, |p| m.generate(p.len(), Some(p), t, 0.0, &mut rng)));
                }
            }
        }
    }

    header("Results: Sudoku — solved boards % (blank-cell accuracy %)");
    println!("{:<14} {:>5} {:>15} {:>15} {:>15} {:>11}", "method", "NFE", "easy (40)", "medium (35)", "hard (30)", "ms/puzzle");
    for r in results.iter() {
        let f = |i: usize| format!("{:.1} ({:.1})", r.solved[i], r.cells[i]);
        println!("{:<14} {:>5} {:>15} {:>15} {:>15} {:>11.2}", r.name, r.nfe, f(0), f(1), f(2), r.ms);
    }

    header("NCM trajectory on a hard puzzle (decoded after each level)");
    let p = &tests[2].2[0];
    println!("puzzle ({} clues):\n{}", tests[2].1, sudoku::render(&p.clues));
    let prompt = vec![p.clues.clone()];
    let (out, traj) = ncm.generate(&vq, 1, Some(&prompt), 0.0, &mut rng, true);
    for (k, b) in traj.iter().enumerate() {
        let wrong = b[0].iter().zip(p.solution.iter()).filter(|(a, s)| a != s).count();
        println!("level {:2} (ℓ={:2}): {wrong:2} cells differ from the unique solution", k + 1, vq.cfg.ladder[k]);
    }
    let verdict = if sudoku::is_solved(&p.clues, &out[0]) { "solved" } else { "not solved" };
    println!("final ({verdict}):\n{}", sudoku::render(&out[0]));
}
