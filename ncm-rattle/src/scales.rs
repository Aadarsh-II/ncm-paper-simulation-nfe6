//! The fixed resize operators between length L and length ℓ_k of the
//! multiscale ladder ℓ_1 < ℓ_2 < … < ℓ_K = L. The ladder itself comes from
//! the verified `checks` crate, whose contract proves it strictly increasing
//! from 1 to L.
//!
//! Down_k averages (area-interpolates) a length-L sequence to ℓ_k vectors and
//! Up_k linearly interpolates ℓ_k vectors back to L positions. Both are dense
//! matrices applied along the sequence axis.

use std::rc::Rc;

use crate::tensor::Mat;

/// Linear ladder from 1 to `l` with `k` levels (Appendix F.1 of the paper).
pub fn linear_ladder(l: usize, k: usize) -> Vec<usize> {
    assert!(k >= 1 && k <= l, "need 1 <= K <= L");
    checks::linear_ladder(l, k)
}

/// Area-average matrix of shape [m, l] mapping length l -> m (m <= l).
pub fn down_matrix(l: usize, m: usize) -> Vec<f32> {
    let mut w = vec![0f32; m * l];
    let ratio = l as f64 / m as f64;
    for i in 0..m {
        let (a, b) = (i as f64 * ratio, (i + 1) as f64 * ratio);
        let mut total = 0.0;
        for j in 0..l {
            let (ja, jb) = (j as f64, (j + 1) as f64);
            let overlap = b.min(jb) - a.max(ja);
            if overlap > 0.0 {
                w[i * l + j] = overlap as f32;
                total += overlap;
            }
        }
        for j in 0..l {
            w[i * l + j] /= total as f32;
        }
    }
    w
}

/// Linear-interpolation matrix of shape [l, m] mapping length m -> l
/// (align_corners = false, as in torch's `F.interpolate(mode="linear")`).
pub fn up_matrix(l: usize, m: usize) -> Vec<f32> {
    let mut w = vec![0f32; l * m];
    let scale = m as f64 / l as f64;
    let top = (m - 1) as f64;
    for i in 0..l {
        let mut src = (i as f64 + 0.5) * scale - 0.5;
        if src < 0.0 {
            src = 0.0;
        }
        if src > top {
            src = top;
        }
        let lo = src.floor() as usize;
        let hi = if lo + 1 < m { lo + 1 } else { m - 1 };
        let t = (src - lo as f64) as f32;
        w[i * m + lo] += 1.0 - t;
        w[i * m + hi] += t;
    }
    w
}

/// All resize operators for a ladder.
pub struct Resizers {
    /// down[k]: [ℓ_k, L]
    pub down: Vec<Rc<Mat>>,
    /// up[k]: [L, ℓ_k]
    pub up: Vec<Rc<Mat>>,
}

impl Resizers {
    pub fn new(ladder: &[usize]) -> Resizers {
        let l = ladder[ladder.len() - 1];
        let mut down = Vec::new();
        let mut up = Vec::new();
        for &m in ladder.iter() {
            down.push(Rc::new(Mat::new(down_matrix(l, m), m, l)));
            up.push(Rc::new(Mat::new(up_matrix(l, m), l, m)));
        }
        Resizers { down, up }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_is_strict_and_ends_at_l() {
        for (l, k) in [(81, 8), (81, 12), (64, 8), (128, 32), (10, 10), (48, 6), (7, 1)] {
            let lad = linear_ladder(l, k);
            assert_eq!(lad.len(), k);
            if k > 1 {
                assert_eq!(lad[0], 1);
            }
            assert_eq!(lad[k - 1], l);
            assert!(lad.windows(2).all(|w| w[0] < w[1]), "{lad:?}");
        }
        // The same ladders as the Rust version (which rounded in f64).
        assert_eq!(linear_ladder(48, 6), vec![1, 10, 20, 29, 39, 48]);
        assert_eq!(linear_ladder(81, 8), vec![1, 12, 24, 35, 47, 58, 70, 81]);
    }

    #[test]
    fn resize_rows_sum_to_one_and_identity_at_full_length() {
        let d = down_matrix(10, 3);
        for i in 0..3 {
            let s: f32 = d[i * 10..(i + 1) * 10].iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
        let u = up_matrix(10, 3);
        for i in 0..10 {
            let s: f32 = u[i * 3..(i + 1) * 3].iter().sum();
            assert!((s - 1.0).abs() < 1e-5);
        }
        let id = up_matrix(5, 5);
        for i in 0..5 {
            for j in 0..5 {
                assert!((id[i * 5 + j] - if i == j { 1.0 } else { 0.0 }).abs() < 1e-6);
            }
        }
    }
}
