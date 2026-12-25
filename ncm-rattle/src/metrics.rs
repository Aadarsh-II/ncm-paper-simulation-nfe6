//! Evaluation metrics used in the paper: generative perplexity under a
//! reference model, mean per-sample unigram entropy, plus exact checks.

/// Mean per-sample unigram entropy (nats) over tokens other than `pad`.
pub fn unigram_entropy(samples: &[Vec<u32>], pad: Option<u32>, vocab: usize) -> f64 {
    let mut total = 0.0;
    let mut counts = vec![0usize; vocab];
    for s in samples.iter() {
        for c in counts.iter_mut() {
            *c = 0;
        }
        let mut n = 0usize;
        for &t in s.iter() {
            if Some(t) != pad && (t as usize) < vocab {
                counts[t as usize] += 1;
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        for &c in counts.iter() {
            if c > 0 {
                let p = c as f64 / n as f64;
                total -= p * p.ln();
            }
        }
    }
    let n = if samples.is_empty() { 1 } else { samples.len() };
    total / n as f64
}

/// Fraction of distinct samples.
pub fn distinct(samples: &[Vec<u32>]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sorted: Vec<&Vec<u32>> = samples.iter().collect();
    sorted.sort_by(|a, b| cmp_seq(a, b));
    let mut unique = 1;
    for i in 1..sorted.len() {
        if cmp_seq(sorted[i - 1], sorted[i]) != std::cmp::Ordering::Equal {
            unique += 1;
        }
    }
    unique as f64 / samples.len() as f64
}

fn cmp_seq(a: &[u32], b: &[u32]) -> std::cmp::Ordering {
    let n = if a.len() < b.len() { a.len() } else { b.len() };
    for i in 0..n {
        if a[i] < b[i] {
            return std::cmp::Ordering::Less;
        }
        if a[i] > b[i] {
            return std::cmp::Ordering::Greater;
        }
    }
    if a.len() < b.len() {
        std::cmp::Ordering::Less
    } else if a.len() > b.len() {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

/// Corpus-level perplexity from per-token NLLs, counting tokens up to and
/// including the first pad (the end-of-story marker).
pub fn gen_ppl(samples: &[Vec<u32>], nll: &[Vec<f32>], pad: u32) -> f64 {
    let (mut sum, mut n) = (0f64, 0usize);
    for (s, l) in samples.iter().zip(nll.iter()) {
        let stop = match s.iter().position(|&t| t == pad) {
            Some(p) => p + 1,
            None => s.len(),
        };
        for &x in l[..stop].iter() {
            sum += x as f64;
        }
        n += stop;
    }
    let n = if n == 0 { 1 } else { n };
    (sum / n as f64).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_on_small_cases() {
        let s = vec![vec![1, 2, 0, 0], vec![1, 2, 0, 0], vec![3, 3, 3, 0]];
        assert!((distinct(&s) - 2.0 / 3.0).abs() < 1e-12);
        let h = unigram_entropy(&s, Some(0), 4);
        assert!((h - 2.0 * (2f64).ln() / 3.0).abs() < 1e-12);
        let nll = vec![vec![1.0f32; 4]; 3];
        assert!((gen_ppl(&s, &nll, 0) - 1f64.exp()).abs() < 1e-9);
    }
}
