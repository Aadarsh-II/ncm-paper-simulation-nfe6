//! Sudoku data: random complete grids, puzzles with a unique solution and a
//! target number of clues (40 / 35 / 30 = easy / medium / hard, as in the
//! paper's S-FLM setup), and solution checking. The checker that scores the
//! results is the verified `checks::is_solved`.
//!
//! Token ids: 0 = blank (prompt only), 1..=9 = digits. Boards are row-major, 81 cells.

use crate::rng::Rng;

pub const CELLS: usize = 81;
pub const VOCAB: usize = 10;

#[derive(Clone)]
pub struct Puzzle {
    pub clues: Vec<u32>,
    pub solution: Vec<u32>,
}

fn box_of(i: usize) -> usize {
    (i / 27) * 3 + (i % 9) / 3
}

/// Bitmask DFS solver. Counts solutions up to a limit; keeps the first one.
struct Solver {
    rows: [u16; 9],
    cols: [u16; 9],
    boxes: [u16; 9],
    grid: [u8; CELLS],
}

impl Solver {
    fn new(grid: &[u32]) -> Option<Solver> {
        let mut s = Solver { rows: [0; 9], cols: [0; 9], boxes: [0; 9], grid: [0; CELLS] };
        for (i, &v) in grid.iter().enumerate() {
            if v != 0 {
                let bit = 1u16 << v;
                let (r, c, b) = (i / 9, i % 9, box_of(i));
                if s.rows[r] & bit != 0 || s.cols[c] & bit != 0 || s.boxes[b] & bit != 0 {
                    return None;
                }
                s.rows[r] |= bit;
                s.cols[c] |= bit;
                s.boxes[b] |= bit;
                s.grid[i] = v as u8;
            }
        }
        Some(s)
    }

    fn candidates(&self, i: usize) -> u16 {
        !(self.rows[i / 9] | self.cols[i % 9] | self.boxes[box_of(i)]) & 0b11_1111_1110
    }

    fn count(&mut self, limit: usize, first: &mut Option<[u8; CELLS]>, rng: &mut Option<&mut Rng>) -> usize {
        // Most-constrained empty cell.
        let mut best = CELLS;
        let mut best_n = 10;
        for i in 0..CELLS {
            if self.grid[i] == 0 {
                let n = self.candidates(i).count_ones();
                if n < best_n {
                    best_n = n;
                    best = i;
                    if n <= 1 {
                        break;
                    }
                }
            }
        }
        if best == CELLS {
            if first.is_none() {
                *first = Some(self.grid);
            }
            return 1;
        }
        let i = best;
        let cand = self.candidates(i);
        let mut digits: Vec<u8> = (1..=9u8).filter(|d| cand & (1u16 << *d) != 0).collect();
        if let Some(r) = rng.as_mut() {
            r.shuffle(&mut digits);
        }
        let (r, c, b) = (i / 9, i % 9, box_of(i));
        let mut total = 0;
        for d in digits {
            let bit = 1u16 << d;
            self.rows[r] |= bit;
            self.cols[c] |= bit;
            self.boxes[b] |= bit;
            self.grid[i] = d;
            total += self.count(limit - total, first, rng);
            self.rows[r] &= !bit;
            self.cols[c] &= !bit;
            self.boxes[b] &= !bit;
            self.grid[i] = 0;
            if total >= limit {
                break;
            }
        }
        total
    }
}

/// Number of solutions of `grid` (capped at `limit`).
pub fn count_solutions(grid: &[u32], limit: usize) -> usize {
    match Solver::new(grid) {
        Some(mut s) => s.count(limit, &mut None, &mut None),
        None => 0,
    }
}

/// A uniformly shuffled complete valid grid.
pub fn random_grid(rng: &mut Rng) -> Vec<u32> {
    let mut s = match Solver::new(&[0; CELLS]) {
        Some(s) => s,
        None => unreachable!(),
    };
    let mut first = None;
    s.count(1, &mut first, &mut Some(rng));
    match first {
        Some(g) => g.iter().map(|&v| v as u32).collect(),
        None => unreachable!(),
    }
}

/// Remove clues in random order while the solution stays unique, until
/// `clues` remain (or no further cell can be removed).
pub fn make_puzzle(rng: &mut Rng, clues: usize) -> Puzzle {
    loop {
        let solution = random_grid(rng);
        let mut grid = solution.clone();
        let mut order: Vec<usize> = (0..CELLS).collect();
        rng.shuffle(&mut order);
        let mut filled = CELLS;
        for i in order {
            if filled == clues {
                break;
            }
            let v = grid[i];
            grid[i] = 0;
            if count_solutions(&grid, 2) == 1 {
                filled -= 1;
            } else {
                grid[i] = v;
            }
        }
        if filled == clues {
            return Puzzle { clues: grid, solution };
        }
    }
}

/// Generate `n` puzzles on `threads` threads with clue counts drawn from
/// `clue_range`. Each thread fills its own share of the output.
pub fn dataset(n: usize, clue_range: (usize, usize), seed: u64, threads: usize) -> Vec<Puzzle> {
    let threads = if threads == 0 { 1 } else { threads };
    let per = (n + threads - 1) / threads;
    let empty = Puzzle { clues: Vec::new(), solution: Vec::new() };
    let mut out: Vec<Puzzle> = vec![empty; per * threads];
    std::thread::scope(|s| {
        for (t, chunk) in out.chunks_mut(per).enumerate() {
            s.spawn(move || {
                let mut rng = Rng::new(seed.wrapping_mul(1_000_003).wrapping_add(t as u64));
                for slot in chunk.iter_mut() {
                    let c = rng.range_incl(clue_range.0, clue_range.1);
                    *slot = make_puzzle(&mut rng, c);
                }
            });
        }
    });
    out.truncate(n);
    out
}

/// A board solves a puzzle if it is a valid complete grid that keeps every
/// clue. This is the verified checker of the `checks` crate.
pub fn is_solved(clues: &[u32], board: &[u32]) -> bool {
    checks::is_solved(clues, board)
}

/// Pretty-print a board (0 shown as '.').
pub fn render(board: &[u32]) -> String {
    let mut s = String::new();
    for r in 0..9 {
        if r % 3 == 0 && r > 0 {
            s.push_str("------+-------+------\n");
        }
        for c in 0..9 {
            if c % 3 == 0 && c > 0 {
                s.push_str("| ");
            }
            let v = board[r * 9 + c];
            if v == 0 {
                s.push('.');
            } else if v <= 9 {
                s.push((b'0' + v as u8) as char);
            } else {
                s.push('?');
            }
            s.push(' ');
        }
        s.push('\n');
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn puzzles_are_unique_and_solution_checks() {
        let mut rng = Rng::new(7);
        for clues in [40, 35, 30] {
            let p = make_puzzle(&mut rng, clues);
            assert_eq!(p.clues.iter().filter(|&&v| v != 0).count(), clues);
            assert_eq!(count_solutions(&p.clues, 2), 1);
            assert!(is_solved(&p.clues, &p.solution));
            let mut bad = p.solution.clone();
            bad.swap(0, 1);
            assert!(!is_solved(&p.clues, &bad));
            let mut wrong_clue = p.clues.clone();
            let i = wrong_clue.iter().position(|&v| v != 0).unwrap();
            wrong_clue[i] = wrong_clue[i] % 9 + 1;
            assert!(!is_solved(&wrong_clue, &p.solution));
        }
    }

    #[test]
    fn parallel_dataset_is_deterministic() {
        let a = dataset(6, (35, 40), 3, 3);
        let b = dataset(6, (35, 40), 3, 3);
        assert_eq!(a.len(), 6);
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.clues, y.clues);
        }
    }
}
