//! Live MIP Handoff structures extracted from a presolved (or raw) `LpProblem`.
//!
//! Exports variable upper/lower bounds (VUB/VLB), complemented binary literal
//! cliques (`2n` representation: `2*j` = `x_j == 1`, `2*j+1` = `x_j == 0`),
//! binary implication edges, and implied-integer column flags directly into
//! `xepa-mip` (`domain`, `separation`, `cmir`, `general_cuts`).

use xepa_core::{Integrality, LpProblem};

/// Variable bound relating a variable `var` to a binary variable `bin`:
/// - If `is_upper`: `var <= slope * x_bin + intercept`
/// - If `!is_upper`: `var >= slope * x_bin + intercept`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VarBound {
    pub var: usize,
    pub bin: usize,
    pub slope: f64,
    pub intercept: f64,
    pub is_upper: bool,
}

/// Persistent structural handoff from presolve to `xepa-mip`.
#[derive(Debug, Clone, Default)]
pub struct PresolveHandoff {
    /// Variable upper bounds (`x_var <= slope * x_bin + intercept`).
    pub vubs: Vec<VarBound>,
    /// Variable lower bounds (`x_var >= slope * x_bin + intercept`).
    pub vlbs: Vec<VarBound>,
    /// Binary literal cliques (`sum_{l in C} lit(l) <= 1`), where
    /// `l = 2 * j` means `x_j` and `l = 2 * j + 1` means `1 - x_j`.
    pub cliques: Vec<Vec<usize>>,
    /// Directed binary implications `(a, b)` meaning `lit(a) == 1 => lit(b) == 1`.
    pub implications: Vec<(usize, usize)>,
    /// Per-column flag: true if the variable is explicitly integer/binary OR
    /// provably implied-integer via unit-pivot integer equalities.
    pub implied_integers: Vec<bool>,
}

#[inline]
fn is_binary(p: &LpProblem, j: usize) -> bool {
    p.integrality[j] != Integrality::Continuous && p.col_lower[j] == 0.0 && p.col_upper[j] == 1.0
}

#[inline]
fn is_exact_int(v: f64) -> bool {
    v.is_finite() && v.abs() <= (1u64 << 45) as f64 && v.fract() == 0.0
}

impl PresolveHandoff {
    /// Extract VUB/VLBs, `2n` complemented binary cliques, binary implications,
    /// and fixed-point implied-integer flags from `p` (typically `PresolveResult::reduced`).
    pub fn extract(p: &LpProblem) -> Self {
        let mut out = Self {
            implied_integers: p
                .integrality
                .iter()
                .map(|&t| t != Integrality::Continuous)
                .collect(),
            ..Self::default()
        };
        if p.num_cols == 0 || p.num_rows == 0 || p.a_matrix.nnz() > 5_000_000 {
            return out;
        }
        let csr = p.a_matrix.to_csr();

        // 1. Fixed-point implied-integer detection:
        //    In an equality row `sum a_j x_j = b` with integer RHS and integer
        //    coefficients, if exactly one variable is currently non-integer and
        //    has |a_k| == 1, then x_k is provably implied-integer.
        let mut eq_rows = Vec::new();
        for i in 0..p.num_rows {
            if p.row_lower[i] == p.row_upper[i] && is_exact_int(p.row_lower[i]) {
                let (js, vals) = csr.row_slice(i);
                if js.len() >= 2 && js.len() <= 128 && vals.iter().all(|&v| is_exact_int(v)) {
                    eq_rows.push(i);
                }
            }
        }
        for _ in 0..64 {
            let mut changed = false;
            for &i in &eq_rows {
                let (js, vals) = csr.row_slice(i);
                let mut missing: Option<(usize, f64)> = None;
                let mut ok = true;
                for (&j, &v) in js.iter().zip(vals.iter()) {
                    if !out.implied_integers[j] {
                        if missing.is_some() {
                            ok = false;
                            break;
                        }
                        missing = Some((j, v));
                    }
                }
                if ok {
                    if let Some((j, v)) = missing {
                        if v.abs() == 1.0 {
                            out.implied_integers[j] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        // 2. Scan rows for VUB/VLBs, 2n complemented binary cliques, and binary implications.
        let mut terms: Vec<(usize, f64)> = Vec::with_capacity(64);
        for i in 0..p.num_rows {
            let (js, vals) = csr.row_slice(i);
            if js.len() < 2 || js.len() > 256 {
                continue;
            }
            // Check for duplicate column indices defensively.
            if js.windows(2).any(|w| w[0] >= w[1]) {
                continue;
            }

            for (sign, rhs) in [(1.0, p.row_upper[i]), (-1.0, -p.row_lower[i])] {
                if !rhs.is_finite() {
                    continue;
                }

                // 2a. Variable upper/lower bounds from 2-term rows:
                //     c_var * x_var + c_bin * x_bin <= rhs
                if js.len() == 2 && out.vubs.len() + out.vlbs.len() < 200_000 {
                    for k in 0..2 {
                        let bin = js[k];
                        let var = js[1 - k];
                        if !is_binary(p, bin) {
                            continue;
                        }
                        let c_bin = sign * vals[k];
                        let c_var = sign * vals[1 - k];
                        if c_var.abs() < 1e-12 || !c_bin.is_finite() || !c_var.is_finite() {
                            continue;
                        }
                        if c_var > 0.0 {
                            // x_var <= (-c_bin / c_var) * x_bin + (rhs / c_var)
                            let slope = -c_bin / c_var;
                            let intercept = rhs / c_var;
                            if slope.is_finite() && intercept.is_finite() && intercept.abs() < 1e12
                            {
                                out.vubs.push(VarBound {
                                    var,
                                    bin,
                                    slope,
                                    intercept,
                                    is_upper: true,
                                });
                            }
                        } else {
                            // (-c_var) * x_var >= c_bin * x_bin - rhs
                            let denom = -c_var;
                            let slope = c_bin / denom;
                            let intercept = -rhs / denom;
                            if slope.is_finite() && intercept.is_finite() && intercept.abs() < 1e12
                            {
                                out.vlbs.push(VarBound {
                                    var,
                                    bin,
                                    slope,
                                    intercept,
                                    is_upper: false,
                                });
                            }
                        }
                    }
                }

                // 2b. Complemented binary clique & implication extraction:
                //     Normalize all-binary row `sum a_j x_j <= rhs` into
                //     `sum w_k lit_k <= cap` with w_k > 0.
                if js.iter().all(|&j| is_binary(p, j)) {
                    terms.clear();
                    let mut cap = rhs;
                    let mut ok = true;
                    for (&j, &v) in js.iter().zip(vals.iter()) {
                        let a = sign * v;
                        if !a.is_finite() || a == 0.0 {
                            ok = false;
                            break;
                        }
                        if a > 0.0 {
                            terms.push((2 * j, a));
                        } else {
                            cap += -a;
                            terms.push((2 * j + 1, -a));
                        }
                    }
                    if !ok || terms.len() < 2 || !cap.is_finite() {
                        continue;
                    }
                    // Sort by descending weight so the strongest clique prefix is first.
                    terms.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

                    // Full-row clique check: smallest two weights exceed cap.
                    let n_t = terms.len();
                    if terms[n_t - 1].1 + terms[n_t - 2].1 > cap + 1e-9 {
                        if terms.len() == 2 {
                            if out.implications.len() < 300_000 {
                                let (l0, l1) = (terms[0].0, terms[1].0);
                                out.implications.push((l0, l1 ^ 1));
                                out.implications.push((l1, l0 ^ 1));
                            }
                        } else if out.cliques.len() < 50_000 {
                            out.cliques.push(terms.iter().map(|&(l, _)| l).collect());
                        }
                    } else if terms[0].1 + terms[1].1 > cap + 1e-9 {
                        // Partial clique prefix: find largest k such that terms[k-1] + terms[k-2] > cap.
                        let mut k = 2;
                        while k < n_t && terms[k - 1].1 + terms[k].1 > cap + 1e-9 {
                            k += 1;
                        }
                        if k >= 3 && out.cliques.len() < 50_000 {
                            out.cliques
                                .push(terms[..k].iter().map(|&(l, _)| l).collect());
                        } else if k == 2 && out.implications.len() < 300_000 {
                            let (l0, l1) = (terms[0].0, terms[1].0);
                            out.implications.push((l0, l1 ^ 1));
                            out.implications.push((l1, l0 ^ 1));
                        }
                        // Star implications: even when `terms[k-1] + terms[k] <= cap`,
                        // the heaviest literal `terms[0]` can still conflict with `terms[m]`
                        // for `m >= k` whenever `terms[0] + terms[m] > cap`.
                        let (l0, w0) = terms[0];
                        for &(lm, wm) in &terms[k..] {
                            if w0 + wm > cap + 1e-9 && out.implications.len() < 300_000 {
                                out.implications.push((l0, lm ^ 1));
                                out.implications.push((lm, l0 ^ 1));
                            } else {
                                break;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::make_lp;

    #[test]
    fn extracts_vubs_complemented_cliques_and_implied_integers() {
        // Variables: x0 (bin), x1 (bin), x2 (bin), x3 (cont), x4 (cont)
        // Row 0: x0 - x1 + x2 <= 0  -> (1-x1) + x0 + x2 <= 1 => complemented clique {2*0, 2*1+1, 2*2}
        // Row 1: x3 - 5*x0 <= 0     -> VUB: x3 <= 5 * x0 + 0
        // Row 2: x0 + 2*x1 - x4 = 3 -> x4 is implied integer!
        let mut lp = make_lp(
            3,
            5,
            &[
                (0, 0, 1.0),
                (0, 1, -1.0),
                (0, 2, 1.0),
                (1, 0, -5.0),
                (1, 3, 1.0),
                (2, 0, 1.0),
                (2, 1, 2.0),
                (2, 4, -1.0),
            ],
            vec![1.0; 5],
            vec![0.0; 5],
            vec![1.0, 1.0, 1.0, 10.0, 10.0],
            vec![f64::NEG_INFINITY, f64::NEG_INFINITY, 3.0],
            vec![0.0, 0.0, 3.0],
        );
        lp.integrality[0] = Integrality::Binary;
        lp.integrality[1] = Integrality::Binary;
        lp.integrality[2] = Integrality::Binary;

        let h = PresolveHandoff::extract(&lp);
        assert!(
            h.implied_integers[4],
            "x4 should be detected as implied integer"
        );
        assert!(!h.implied_integers[3], "x3 is genuinely continuous");
        assert_eq!(h.cliques.len(), 1);
        let mut c = h.cliques[0].clone();
        c.sort_unstable();
        assert_eq!(c, vec![0, 3, 4]); // x0 (0), 1-x1 (3), x2 (4)
        assert!(h.vubs.iter().any(|v| v.var == 3
            && v.bin == 0
            && (v.slope - 5.0).abs() < 1e-12
            && v.intercept == 0.0));
    }
}
