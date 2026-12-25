//! Development stand-in for the verified `checks` crate, so the simulation's
//! Rust-dialect sources can also be built and unit-tested with plain rustc
//! while the Rattle toolchain is unavailable. The bodies are the same as in
//! `checks/src/lib.rt`; only the contracts and proofs are missing here.

/// Linear ladder 1 = ℓ_1 < … < ℓ_K = L: ℓ_i = 1 + round((L−1)·i/(K−1)).
pub fn linear_ladder(l: usize, k: usize) -> Vec<usize> {
    let mut out = Vec::new();
    if k <= 1 {
        out.push(l);
        return out;
    }
    let b = k - 1;
    let mut i = 0;
    while i < k {
        let a = (l - 1) * i;
        out.push(1 + (2 * a + b) / (2 * b));
        i += 1;
    }
    out
}

/// Whether cells `i` and `j` of an 81-cell board share a row, column or box.
fn same_unit(i: usize, j: usize) -> bool {
    i / 9 == j / 9 || i % 9 == j % 9 || ((i / 27) == (j / 27) && (i % 9) / 3 == (j % 9) / 3)
}

/// Whether `board` is a complete valid Sudoku grid that keeps every clue.
pub fn is_solved(clues: &[u32], board: &[u32]) -> bool {
    if clues.len() != 81 || board.len() != 81 {
        return false;
    }
    let mut i = 0;
    while i < 81 {
        let v = board[i];
        if v < 1 || v > 9 {
            return false;
        }
        if clues[i] != 0 && clues[i] != v {
            return false;
        }
        i += 1;
    }
    let mut i = 0;
    while i < 81 {
        let mut j = i + 1;
        while j < 81 {
            if same_unit(i, j) && board[i] == board[j] {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}
