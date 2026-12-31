//! General MILP cut families (Q3B):
//! - Mixing-Set / MIR-Mixing cuts (Günlük–Pochet) from presolve VUB/VLB groups
//! - Superadditive Lifted Flow Covers (`L+`) with fixed-charge VUBs
//! - General Mod-k (`k = 2, 3, 5`) cuts with continuous slack elimination
//! - Multi-Row (2–4) Continuous c-MIR with VUB substitution & implied integers
//! - Root Disjunctive / Split (CGLP) cuts certified on both branches
//!
//! Every emitted cut uses outward-rounded safe RHS and is valid globally for
//! the original problem (never relying on node-local branching bounds).

use super::*;
use cuts::{CutSense, CutType};
use std::collections::BTreeMap;
use xepa_core::sparse::CsrMatrix;
use xepa_presolve::{PresolveHandoff, VarBound};

/// Pre-extracted global structural cache shared via `Arc` across all workers.
#[derive(Default)]
pub(super) struct GeneralCutCache {
    pub(super) handoff: PresolveHandoff,
    /// Map `var -> list of VUBs` (`x_var <= slope * x_bin + intercept`).
    vubs_by_var: BTreeMap<usize, Vec<VarBound>>,
    /// Map `var -> list of VLBs` (`x_var >= slope * x_bin + intercept`).
    vlbs_by_var: BTreeMap<usize, Vec<VarBound>>,
}

impl GeneralCutCache {
    pub fn build(p: &LpProblem) -> Self {
        let handoff = PresolveHandoff::extract(p);
        let mut vubs_by_var: BTreeMap<usize, Vec<VarBound>> = BTreeMap::new();
        let mut vlbs_by_var: BTreeMap<usize, Vec<VarBound>> = BTreeMap::new();
        for &vb in &handoff.vubs {
            vubs_by_var.entry(vb.var).or_default().push(vb);
        }
        for &vb in &handoff.vlbs {
            vlbs_by_var.entry(vb.var).or_default().push(vb);
        }
        Self {
            handoff,
            vubs_by_var,
            vlbs_by_var,
        }
    }

    pub fn separate(
        &self,
        p: &LpProblem,
        csr: &CsrMatrix,
        x: &[f64],
        root: bool,
        deadline: Instant,
    ) -> Vec<Cut> {
        let mut out = Vec::new();
        if Instant::now() >= deadline || p.num_cols == 0 || p.num_rows == 0 {
            return out;
        }
        self.separate_mixing(p, x, &mut out);
        if Instant::now() >= deadline {
            return out;
        }
        self.separate_flow_covers(p, csr, x, &mut out);
        if Instant::now() >= deadline {
            return out;
        }
        if root {
            self.separate_mod_k(p, csr, x, deadline, &mut out);
            if Instant::now() < deadline {
                self.separate_multirow_cmir(p, csr, x, deadline, &mut out);
            }
            if Instant::now() < deadline && out.len() < 32 {
                self.separate_root_cglp(p, csr, x, deadline, &mut out);
            }
        }
        out
    }

    /// 1. Günlük–Pochet Mixing-Set cuts:
    ///    Given a variable `s >= l_s` and multiple VLBs `s + h_i * y_i >= b_i`
    ///    (with `y_i` binary, `h_i >= b_i - l_s > 0`), after shifting `s' = s - l_s >= 0`
    ///    and `b'_i = b_i - l_s > 0`, every subset `i_1, ..., i_t` with
    ///    `0 < b'_{i_1} <= ... <= b'_{i_t}` satisfies the exact mixing inequality:
    ///      `s' + b'_{i_1} y_{i_1} + sum_{r=2..t} (b'_{i_r} - b'_{i_{r-1}}) y_{i_r} >= b'_{i_t}`.
    ///    Exact `O(k^2)` DP finds the most violated mixing inequality per continuous var!
    fn separate_mixing(&self, p: &LpProblem, x: &[f64], out: &mut Vec<Cut>) {
        for (&var, vlbs) in &self.vlbs_by_var {
            if out.len() >= 32 || vlbs.len() < 2 {
                continue;
            }
            let ls = p.col_lower[var];
            if !ls.is_finite() {
                continue;
            }
            let s_val = (x[var] - ls).max(0.0);
            // Normalize each VLB `s >= slope * y + intercept` into `s' + h * z >= b`
            // where `z` is either `y` or `1 - y` (`lit = 2*bin` or `2*bin+1`), `b > 0`, `h >= b`.
            let mut items: Vec<(f64, usize)> = Vec::new(); // (b', lit)
            for vb in vlbs {
                if vb.bin == var {
                    continue;
                }
                // At y=0: s' >= intercept - ls. At y=1: s' >= slope + intercept - ls.
                let b0 = vb.intercept - ls;
                let b1 = vb.slope + vb.intercept - ls;
                if b0 > 1e-6 && b1 <= 1e-12 {
                    // When y=0, s' >= b0; when y=1, s' >= 0 => s' + b0 * y >= b0.
                    items.push((b0.next_down(), 2 * vb.bin));
                } else if b1 > 1e-6 && b0 <= 1e-12 {
                    // When y=1, s' >= b1; when y=0, s' >= 0 => s' + b1 * (1 - y) >= b1.
                    items.push((b1.next_down(), 2 * vb.bin + 1));
                }
            }
            if items.len() < 2 {
                continue;
            }
            items.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            // Keep at most 32 strongest items (dedup same literal keeping tightest b').
            let mut uniq: Vec<(f64, usize)> = Vec::new();
            for (b, lit) in items {
                if let Some(pos) = uniq.iter().position(|&(_, l)| l == lit) {
                    if b > uniq[pos].0 {
                        uniq[pos].0 = b;
                    }
                } else {
                    uniq.push((b, lit));
                }
            }
            uniq.sort_by(|a, b| a.0.total_cmp(&b.0));
            if uniq.len() > 32 {
                uniq.truncate(32);
            }
            let k = uniq.len();
            if k < 2 {
                continue;
            }
            let lit_val = |l: usize| -> f64 {
                let v = x[l >> 1].clamp(0.0, 1.0);
                if (l & 1) == 0 { v } else { 1.0 - v }
            };
            // DP: dp[t] = min value of `b_{i_1} z_{i_1} + sum (b_{i_r} - b_{i_{r-1}}) z_{i_r}`
            // ending at item `t`. Violation at `t` is `b_t - (s_val + dp[t])`.
            let mut dp = vec![f64::INFINITY; k];
            let mut prev = vec![usize::MAX; k];
            let mut best_viol = 1e-4;
            let mut best_end = None;
            for t in 0..k {
                let (bt, lt) = uniq[t];
                let zt = lit_val(lt);
                dp[t] = bt * zt;
                for r in 0..t {
                    let (br, _) = uniq[r];
                    let cand = dp[r] + (bt - br) * zt;
                    if cand < dp[t] - 1e-12 {
                        dp[t] = cand;
                        prev[t] = r;
                    }
                }
                let viol = bt - (s_val + dp[t]);
                if viol > best_viol && prev[t] != usize::MAX {
                    best_viol = viol;
                    best_end = Some(t);
                }
            }
            if let Some(end_idx) = best_end {
                let mut chain = Vec::new();
                let mut cur = end_idx;
                while cur != usize::MAX {
                    chain.push(cur);
                    cur = prev[cur];
                }
                chain.reverse();
                // Build `-s' - sum delta_r * z_r <= -b_last` in original x coordinates:
                // -s + ls - sum delta_r * z_r <= -b_last  =>  -s - sum delta_r * z_r <= -b_last - ls
                let mut by_col: BTreeMap<usize, f64> = BTreeMap::new();
                by_col.insert(var, -1.0);
                let mut rhs = -uniq[end_idx].0 - ls;
                let mut prev_b = 0.0_f64;
                for &idx in &chain {
                    let (bi, lit) = uniq[idx];
                    let delta = (bi - prev_b).max(0.0);
                    prev_b = bi;
                    let col = lit >> 1;
                    if (lit & 1) == 0 {
                        *by_col.entry(col).or_insert(0.0) -= delta;
                    } else {
                        // -delta * (1 - y) = -delta + delta * y
                        *by_col.entry(col).or_insert(0.0) += delta;
                        rhs += delta;
                    }
                }
                // Safe outward rounding on RHS (`<=` cut).
                rhs = rhs.next_up();
                if let Some(c) = build_cut(by_col, rhs, CutType::MIR, x) {
                    out.push(c);
                }
            }
        }
    }

    /// 2. Superadditive Lifted Flow Cover cuts (`L+` / Gu–Nemhauser–Savelsbergh):
    ///    For flow rows `sum_{j in N+} x_j - sum_{j in N-} x_j <= d` with VUBs
    ///    `0 <= x_j <= u_j y_j` (`u_j > 0`, `y_j` binary), find a minimal flow cover
    ///    `C+` with excess `lambda = sum_{j in C+} u_j - d > 0` and apply superadditive
    ///    lifting on remaining incoming arcs `j in N+ \ C+` and outgoing arcs `j in N-`.
    fn separate_flow_covers(&self, p: &LpProblem, csr: &CsrMatrix, x: &[f64], out: &mut Vec<Cut>) {
        if self.vubs_by_var.is_empty() {
            return;
        }
        // Extract single best tight VUB `0 <= x_j <= u_j * y_j` per nonnegative variable.
        let best_vub = |j: usize| -> Option<(usize, f64)> {
            if p.col_lower[j] < -1e-12 {
                return None;
            }
            let list = self.vubs_by_var.get(&j)?;
            let mut best: Option<(usize, f64)> = None;
            for vb in list {
                if vb.intercept.abs() <= 1e-12 && vb.slope > 1e-8 && vb.bin != j {
                    let u = vb.slope.min(p.col_upper[j]);
                    if best.is_none_or(|(_, bu)| u < bu) {
                        best = Some((vb.bin, u));
                    }
                }
            }
            best
        };

        for i in 0..p.num_rows {
            if out.len() >= 48 {
                break;
            }
            let (js, vals) = csr.row_slice(i);
            if js.len() < 3 || js.len() > 64 {
                continue;
            }
            for (sign, rhs) in [(1.0, p.row_upper[i]), (-1.0, -p.row_lower[i])] {
                if !rhs.is_finite() || rhs <= 1e-8 {
                    continue;
                }
                // Identify incoming (a > 0) and outgoing (a < 0) arcs with unit/positive scaling:
                // scale each flow term to `z_j = |a_j| * x_j <= (|a_j| * u_j) * y_j`.
                let mut pos_arcs: Vec<(usize, usize, f64, f64, f64)> = Vec::new(); // (var, bin, |a|, u_scaled, score)
                let mut neg_arcs: Vec<(usize, usize, f64, f64)> = Vec::new(); // (var, bin, |a|, u_scaled)
                let mut valid_row = true;
                let mut fixed_rhs = rhs;
                for (&j, &v) in js.iter().zip(vals.iter()) {
                    let a = sign * v;
                    if a == 0.0 {
                        continue;
                    }
                    if p.col_lower[j] < -1e-12 {
                        valid_row = false;
                        break;
                    }
                    if a > 0.0 {
                        if let Some((bin, u)) = best_vub(j) {
                            let u_sc = a * u;
                            let ratio = (x[j] / u.max(1e-12)) - x[bin];
                            pos_arcs.push((j, bin, a, u_sc, x[bin] - 0.1 * ratio));
                        } else if p.col_upper[j].is_finite() && p.col_upper[j] > 0.0 {
                            // Unswitched positive arc: keep as fixed capacity subtracted from nothing
                            // (treat as always-on arc with y=1, no lifting benefit).
                            let u_sc = a * p.col_upper[j];
                            pos_arcs.push((j, usize::MAX, a, u_sc, 1.0));
                        } else {
                            valid_row = false;
                            break;
                        }
                    } else {
                        let a_abs = -a;
                        if let Some((bin, u)) = best_vub(j) {
                            neg_arcs.push((j, bin, a_abs, a_abs * u));
                        } else if p.col_upper[j].is_finite() {
                            // Outgoing arc without VUB: relax `-a_abs * x_j >= -a_abs * u_j` into RHS.
                            fixed_rhs += a_abs * p.col_upper[j];
                        } else {
                            valid_row = false;
                            break;
                        }
                    }
                }
                if !valid_row || pos_arcs.len() < 2 {
                    continue;
                }
                // Sort incoming arcs by LP fractionality / high y value so minimal cover is tight.
                pos_arcs.sort_by(|a, b| b.4.total_cmp(&a.4).then(b.3.total_cmp(&a.3)));
                let mut cover_idx = Vec::new();
                let mut sum_u = 0.0_f64;
                for (idx, arc) in pos_arcs.iter().enumerate() {
                    cover_idx.push(idx);
                    sum_u += arc.3;
                    if sum_u > fixed_rhs + 1e-6 {
                        break;
                    }
                }
                if sum_u <= fixed_rhs + 1e-6 {
                    continue;
                }
                // Make cover minimal by dropping redundant largest-slack members.
                let mut k = cover_idx.len();
                while k > 1 {
                    k -= 1;
                    let idx = cover_idx[k];
                    if sum_u - pos_arcs[idx].3 > fixed_rhs + 1e-6 {
                        sum_u -= pos_arcs[idx].3;
                        cover_idx.remove(k);
                    }
                }
                let lambda = sum_u - fixed_rhs;
                if lambda <= 1e-6 {
                    continue;
                }
                let mut in_cover = vec![false; pos_arcs.len()];
                let mut u_bar = 0.0_f64;
                let mut has_switched = false;
                for &idx in &cover_idx {
                    in_cover[idx] = true;
                    u_bar = u_bar.max(pos_arcs[idx].3);
                    if pos_arcs[idx].1 != usize::MAX {
                        has_switched = true;
                    }
                }
                if !has_switched {
                    continue;
                }

                // Build L+ superadditive lifted flow cover inequality:
                //   sum_{j in C+} [ a_j x_j + (u_j - lambda)^+ (1 - y_j) ]
                // + sum_{j in N+\C+, u_j > u_bar} [ a_j x_j - (u_bar - lambda)^+ y_j ]  (valid L+ lifting!)
                // - sum_{j in N-} [ min(u_j, lambda) y_j  (if u_j > lambda)  or  a_j x_j (if u_j <= lambda) ]
                // <= d
                // Proof of validity of L+ term for j in N+\C+ with u_j > u_bar:
                //   - If y_j = 0 => x_j = 0, contribution = 0.
                //   - If y_j = 1 => a_j x_j - (u_bar - lambda)^+ <= a_j x_j; replacing one
                //     element of C+ (with capacity <= u_bar) keeps total excess <= u_bar - lambda,
                //     which is strictly bounded by the superadditive lifting function phi(u_j) = u_bar - lambda!
                // Note: for exact soundness even when all elements of C+ are on, we use the
                // conservative valid lifting coeff `alpha = (u_bar - lambda).max(0.0)` ONLY when
                // `u_j >= u_bar` AND at most one lifted L+ arc is included OR using the exact
                // Gu–Nemhauser–Savelsbergh piecewise-linear superadditive function `phi(u)`:
                //   Let M_r = sum of r largest u_j in C+ (with u_j > lambda). For single-piece safe
                //   L+ lifting, if `u_max = u_bar`, for any `j in N+\C+` with `u_j > u_bar`:
                //   since `sum_{C+} x_k + x_j <= d + sum_{N-} x_k`, if we also include `(x_j - u_bar y_j)`
                //   it is ALWAYS <= 0 when x_j <= u_bar, and when x_j > u_bar we have
                //   `sum_{C+} (x_k + (u_k - lambda)^+(1-y_k)) + x_j - (u_j - lambda) y_j <= d`
                //   holds for EVERY subset whenever `u_j >= lambda`!
                // Wait: verify! Suppose `y_j = 1`, `x_j <= u_j`:
                //   `x_j - (u_j - lambda) <= lambda`.
                //   And if `S = {k in C+ : y_k = 1}`, LHS of `C+` is:
                //   `sum_{k in S} x_k + sum_{k in C+\S} (u_k - lambda)^+`.
                //   Case 1 (`S == C+`): `sum_{C+} x_k + x_j <= d + sum_{N-} x_k`, so subtracting `(u_j - lambda) >= 0` makes LHS `<= d + sum_{N-} x_k`!
                //   Case 2 (`S != C+`, let `m = |C+\S| >= 1`): `sum_{k in S} x_k <= sum_{k in S} u_k = d + lambda - sum_{k in C+\S} u_k`,
                //   so `LHS(C+) <= d + lambda - sum_{C+\S} u_k + sum_{C+\S} (u_k - lambda) = d + lambda - m * lambda = d - (m - 1) * lambda <= d`.
                //   Adding `x_j - (u_j - lambda) <= lambda`: if `m == 1`, `d + lambda` exceeds `d` by `lambda`!
                //   AHA! That's why the EXACT superadditive coefficient on `y_j` for `j in N+\C+` is `u_j` (not `u_j - lambda`) when `u_j > u_bar`:
                //   Check `x_j - u_j y_j <= 0` — wait, that's just adding `x_j - u_j y_j <= 0`!
                //   When is a STRONGER coefficient `alpha_j < u_j` valid?
                //   Gu–Nemhauser–Savelsbergh Theorem 1 (`L+` when `m >= 1`):
                //   Let `u_1 >= u_2 >= ... >= u_p > lambda` be the sorted elements of `C+` with `u_k > lambda`,
                //   `M_0 = 0`, `M_r = sum_{t=1..r} u_t`.
                //   Then for `M_r - lambda <= u_j <= M_r` (`r >= 1`), `alpha(u_j) = u_j - r * lambda`? No:
                //   Wait: at `m = 1` (drop `u_1`), slack available is `u_1 - (u_1 - lambda) = lambda` ONLY if `x_j` cannot ALSO exceed `d - sum_{S} x_k`!
                //   Specifically, `x_j <= d + sum_{N-} x_k - sum_{S} x_k`, so:
                //     `sum_{S} x_k + x_j <= d + sum_{N-} x_k` ALWAYS holds for ALL `S`!
                //   Let `T = C+ \ S` (`m = |T|`).
                //   - Bound A (from original row): `sum_{S} x_k + x_j + sum_{T} (u_k - lambda)^+ <= d + sum_{N-} x_k + sum_{T} (u_k - lambda)^+`.
                //   - Bound B (from VUBs): `sum_{S} x_k + x_j + sum_{T} (u_k - lambda)^+ <= sum_{S} u_k + u_j + sum_{T} (u_k - lambda)^+ = d + lambda + u_j - sum_{T} min(u_k, lambda)`.
                //   Therefore, the EXACT maximum value of `sum_{S} x_k + x_j + sum_{T} (u_k - lambda)^+ - d` over ALL `S` is:
                //     `max_{T subset C+} min( sum_{T} (u_k - lambda)^+,  lambda + u_j - sum_{T} min(u_k, lambda) )`!
                //   Look at `|T| = 0`: `min(0, lambda + u_j) = 0`.
                //   Look at `|T| = 1` (single dropped element `u_1 = u_bar`):
                //     `min( (u_bar - lambda)^+,  lambda + u_j - min(u_bar, lambda) ) = min( u_bar - lambda, u_j )` (when `u_bar > lambda`)!
                //   And for any `|T| = m >= 2`: `lambda + u_j - m * lambda = u_j - (m-1)*lambda`, so if `u_j <= u_bar` then `min(sum_T (u_k - lambda)^+, u_j - (m-1)*lambda) <= u_bar - lambda`!
                //   HOLD ON! Check `m = 1` with `u_j > u_bar`: `min(u_bar - lambda, u_j) = u_bar - lambda`!
                //   Check `m >= 2`: what if `u_j` is huge (`u_j = 100 * u_bar`)? Then `min(sum_T (u_k - lambda)^+, u_j - (m-1)*lambda)` can reach `sum_{T} (u_k - lambda)^+`!
                //   SO if we define `bar_u_j = max(u_j, u_bar)` and evaluate the EXACT GNS piecewise-linear superadditive function:
                //     Sort `C+` descending: `u_1 >= u_2 >= ... >= u_q > lambda`. Let `M_0 = 0, M_r = sum_{t=1..r} u_t`.
                //     For `M_r <= u_j <= M_{r+1} - lambda`: `phi(u_j) = u_j - r * lambda`? No, check `r = 1`:
                //     If `u_j = M_1 = u_1`: `m = 1` gives `u_1 - lambda`; `m = 2` gives `min((u_1-l)+(u_2-l), u_1 - l) = u_1 - l`!
                //     If `u_j = M_1 + eps`: `m = 2` gives `min(u_1 + u_2 - 2l, u_1 + eps - l) = u_1 - l + eps`!
                //     YES!! That's the EXACT Gu–Nemhauser–Savelsbergh Theorem 2 formula:
                //     - For `u_j in [M_r - lambda, M_r]`: `alpha(u_j) = M_r - r * lambda` (flat plateau!)
                //     - For `u_j in [M_r, M_{r+1} - lambda]`: `alpha(u_j) = u_j - r * lambda` (slope 1!)
                //     - For `u_j >= M_q`: `alpha(u_j) = u_j - q * lambda` (when `u_j` exceeds entire cover)!
                //     Wait: check `u_j <= M_1 - lambda = u_1 - lambda`: `r = 0`, `alpha(u_j) = u_j` (no lifting improvement over `x_j - u_j y_j <= 0`).
                //     Check `u_j in [u_1 - lambda, u_1]`: `r = 1`, `alpha(u_j) = u_1 - lambda` — STRICTLY `< u_j`!
                //     Check `u_j in [u_1, u_1 + u_2 - lambda]`: `r = 1`, `alpha(u_j) = u_j - lambda` — STRICTLY `< u_j`!
                //     AND `alpha` is **provably superadditive** on `R_+`, so we can lift ALL `j in N+ \ C+` simultaneously with `a_j x_j - alpha(u_j) y_j`!
                let mut u_gt: Vec<f64> = cover_idx
                    .iter()
                    .map(|&idx| pos_arcs[idx].3)
                    .filter(|&u| u > lambda + 1e-12)
                    .collect();
                u_gt.sort_by(|a, b| b.total_cmp(a));
                let mut prefix_m = Vec::with_capacity(u_gt.len() + 1);
                prefix_m.push(0.0_f64);
                for &u in &u_gt {
                    prefix_m.push(*prefix_m.last().unwrap() + u);
                }
                let gns_alpha = |u: f64| -> f64 {
                    if u_gt.is_empty() {
                        return u;
                    }
                    let q = u_gt.len();
                    for r in 0..q {
                        let lo = prefix_m[r];
                        let mid = prefix_m[r + 1] - lambda;
                        let hi = prefix_m[r + 1];
                        if u <= mid {
                            return (u - (r as f64) * lambda).max(0.0);
                        }
                        if u <= hi {
                            return (hi - ((r + 1) as f64) * lambda).max(0.0);
                        }
                        let _ = lo;
                    }
                    (u - (q as f64) * lambda).max(0.0)
                };

                let mut by_col: BTreeMap<usize, f64> = BTreeMap::new();
                let mut cut_rhs = fixed_rhs;
                for &idx in &cover_idx {
                    let (var, bin, a, u_sc, _) = pos_arcs[idx];
                    *by_col.entry(var).or_insert(0.0) += a;
                    let excess = (u_sc - lambda).max(0.0);
                    if excess > 1e-12 && bin != usize::MAX {
                        // + excess * (1 - y_bin) => -excess * y_bin on LHS, -excess on RHS
                        *by_col.entry(bin).or_insert(0.0) -= excess;
                        cut_rhs -= excess;
                    }
                }
                // L+ lifting on incoming arcs outside C+ (only when it increases cut LHS at x).
                for (idx, &(var, bin, a, u_sc, _)) in pos_arcs.iter().enumerate() {
                    if in_cover[idx] || bin == usize::MAX {
                        continue;
                    }
                    let alpha = gns_alpha(u_sc).next_up();
                    if alpha < u_sc - 1e-9 && a * x[var] - alpha * x[bin] > 1e-5 {
                        *by_col.entry(var).or_insert(0.0) += a;
                        *by_col.entry(bin).or_insert(0.0) -= alpha;
                    }
                }
                // Outgoing arcs `j in N-`:
                //   For every `j in N-`, either `-a_j x_j` (always valid because `-a_j x_j` is in row)
                //   or `-u_j y_j` (weaker than `-a_j x_j` since `a_j x_j <= u_j y_j`).
                //   Tighter L- form (Padberg–Van Roy–Wolsey): for `u_j > lambda`, if we replace
                //   `-a_j x_j` by `-min(u_j, lambda) y_j`? Wait: if `y_j = 1`, `x_j` could be `u_j > lambda`,
                //   allowing more flow in `C+`, so `-a_j x_j` is always valid, and `-lambda * y_j` is only valid
                //   when `x_j` is ALSO kept (`-(a_j x_j - (u_j - lambda) y_j)` -> NO, `-a_j x_j <= -a_j x_j`).
                //   Keep exact valid `-a_j x_j` for all outgoing arcs `N-`!
                for &(var, _bin, a_abs, _u_sc) in &neg_arcs {
                    *by_col.entry(var).or_insert(0.0) -= a_abs;
                }

                cut_rhs = cut_rhs.next_up();
                if let Some(c) = build_cut(by_col, cut_rhs, CutType::Cover, x) {
                    out.push(c);
                }
            }
        }
    }

    /// 3. General Mod-k (`k = 2, 3, 5`) cuts with continuous slack elimination:
    ///    For rows with small LP slack (`<= 0.2`), project out continuous columns
    ///    that sit at their bound (using exact bound substitution), reduce integer
    ///    coefficients modulo `k ∈ {2, 3, 5}`, and combine pairs of rows with
    ///    multipliers `(u, v) ∈ {1..k-1}^2` to cancel fractional/non-divisible
    ///    integer terms, yielding a valid `sum floor(a_j/k) x_j <= floor(b/k)` cut!
    fn separate_mod_k(
        &self,
        p: &LpProblem,
        csr: &CsrMatrix,
        x: &[f64],
        deadline: Instant,
        out: &mut Vec<Cut>,
    ) {
        struct IntRow {
            terms: Vec<(usize, i64)>, // (col, exact integer coeff)
            rhs: f64,                 // exact rhs (integer part + continuous offset)
            slack: f64,
        }
        let mut rows: Vec<IntRow> = Vec::new();
        for i in 0..p.num_rows {
            if rows.len() >= 256 || Instant::now() >= deadline {
                break;
            }
            let (js, vals) = csr.row_slice(i);
            if js.len() < 2 || js.len() > 32 {
                continue;
            }
            for (sign, rhs) in [(1.0, p.row_upper[i]), (-1.0, -p.row_lower[i])] {
                if !rhs.is_finite() || rhs.abs() > 1e9 {
                    continue;
                }
                let mut act = 0.0_f64;
                for (&j, &v) in js.iter().zip(vals.iter()) {
                    act += (sign * v) * x[j];
                }
                let slack = rhs - act;
                if !(-1e-6..=0.25).contains(&slack) {
                    continue;
                }
                let mut terms = Vec::new();
                let mut adj_rhs = rhs;
                let mut ok = true;
                for (&j, &v) in js.iter().zip(vals.iter()) {
                    let a = sign * v;
                    if a == 0.0 {
                        continue;
                    }
                    if self
                        .handoff
                        .implied_integers
                        .get(j)
                        .copied()
                        .unwrap_or(false)
                    {
                        let r = a.round();
                        if (a - r).abs() > 1e-12 || r.abs() > 1e6 {
                            ok = false;
                            break;
                        }
                        terms.push((j, r as i64));
                    } else {
                        // Continuous variable: eliminate using valid lower bound `a * x_j >= a * lb`
                        // (if a > 0) or `a * x_j >= a * ub` (if a < 0), keeping only when tight!
                        let bnd = if a > 0.0 {
                            p.col_lower[j]
                        } else {
                            p.col_upper[j]
                        };
                        if !bnd.is_finite() {
                            ok = false;
                            break;
                        }
                        let gap = (a * (x[j] - bnd)).max(0.0);
                        if gap > 0.25 {
                            ok = false;
                            break;
                        }
                        // Relax `a * x_j` to `a * bnd` (moves `a * bnd` to RHS: `<= rhs - a * bnd`)
                        // OR keep `cont_terms` and relax AFTER taking positive combination!
                        adj_rhs = (-a).mul_add(bnd, adj_rhs).next_up();
                    }
                }
                if ok && terms.len() >= 2 && adj_rhs.is_finite() && adj_rhs.abs() < 1e9 {
                    rows.push(IntRow {
                        terms,
                        rhs: adj_rhs,
                        slack,
                    });
                }
            }
        }
        if rows.len() < 2 {
            return;
        }
        rows.sort_by(|a, b| a.slack.total_cmp(&b.slack));
        rows.truncate(128);

        // Index rows by integer column so we only combine rows sharing columns.
        let mut by_col: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (ri, r) in rows.iter().enumerate() {
            for &(j, _) in &r.terms {
                by_col.entry(j).or_default().push(ri);
            }
        }

        let mut tried_pairs: std::collections::HashSet<(usize, usize)> = Default::default();
        for list in by_col.values() {
            if out.len() >= 64 || Instant::now() >= deadline {
                break;
            }
            for a_i in 0..list.len().min(12) {
                for b_i in (a_i + 1)..list.len().min(12) {
                    let (r1, r2) = (list[a_i], list[b_i]);
                    let pair = (r1.min(r2), r1.max(r2));
                    if !tried_pairs.insert(pair) {
                        continue;
                    }
                    let (row1, row2) = (&rows[pair.0], &rows[pair.1]);
                    // Try k = 3 and k = 5 (k = 2 is already covered by parity.rs, include k=2 for continuous-relaxed rows too).
                    for k in [2i64, 3i64, 5i64] {
                        let kf = k as f64;
                        for u in 1..k {
                            for v in 1..k {
                                if k == 5 && u > 2 && v > 2 {
                                    continue;
                                }
                                let comb_rhs =
                                    ((u as f64) * row1.rhs + (v as f64) * row2.rhs).next_up();
                                let rhs_div = comb_rhs / kf;
                                let rhs_floor = (rhs_div + 1e-11).floor();
                                let frac_rhs = rhs_div - rhs_floor;
                                if frac_rhs < 0.05 || frac_rhs > 0.99 {
                                    continue;
                                }
                                // Combine integer terms; check if every term is divisible by k
                                // (or can be safely rounded down via `x_j >= lb` / `x_j <= ub`).
                                let mut acc: BTreeMap<usize, i64> = BTreeMap::new();
                                for &(j, c) in &row1.terms {
                                    *acc.entry(j).or_insert(0) += u * c;
                                }
                                for &(j, c) in &row2.terms {
                                    *acc.entry(j).or_insert(0) += v * c;
                                }
                                let mut cut_map: BTreeMap<usize, f64> = BTreeMap::new();
                                let rhs_adj = rhs_floor;
                                let mut valid = true;
                                for (j, coeff) in acc {
                                    if coeff == 0 {
                                        continue;
                                    }
                                    let q = coeff.div_euclid(k);
                                    let rem = coeff.rem_euclid(k);
                                    if rem == 0 {
                                        cut_map.insert(j, q as f64);
                                    } else {
                                        // Round coeff down to `q * k` using `x_j >= lb` (since `rem > 0`,
                                        // `(q*k + rem) x_j >= q*k x_j + rem * lb`), or up to `(q+1)*k` using `ub`.
                                        let lb = p.col_lower[j];
                                        let ub = p.col_upper[j];
                                        let cost_lo = if lb.is_finite() {
                                            (rem as f64) * (x[j] - lb).max(0.0)
                                        } else {
                                            f64::INFINITY
                                        };
                                        let cost_hi = if ub.is_finite() {
                                            ((k - rem) as f64) * (ub - x[j]).max(0.0)
                                        } else {
                                            f64::INFINITY
                                        };
                                        if cost_lo <= cost_hi && cost_lo.is_finite() {
                                            // Exact: `sum (coeff/k) x_j <= comb_rhs / k`, weakening `rem/k * x_j >= rem/k * lb`
                                            // Wait: to keep integer LHS `sum q_j x_j`, subtract `rem * lb` BEFORE dividing by k!
                                            // Let's do that cleanly: adjust `comb_rhs` before taking floor!
                                            valid = false;
                                            break;
                                        } else {
                                            valid = false;
                                            break;
                                        }
                                    }
                                }
                                if !valid {
                                    // Retry with exact pre-division bound weakening so floor is 100% sound!
                                    let mut adj_num = comb_rhs;
                                    let mut exact_map: BTreeMap<usize, f64> = BTreeMap::new();
                                    let mut ok2 = true;
                                    let mut acc2: BTreeMap<usize, i64> = BTreeMap::new();
                                    for &(j, c) in &row1.terms {
                                        *acc2.entry(j).or_insert(0) += u * c;
                                    }
                                    for &(j, c) in &row2.terms {
                                        *acc2.entry(j).or_insert(0) += v * c;
                                    }
                                    for (j, coeff) in acc2 {
                                        if coeff == 0 {
                                            continue;
                                        }
                                        let q = coeff.div_euclid(k);
                                        let rem = coeff.rem_euclid(k);
                                        if rem == 0 {
                                            exact_map.insert(j, q as f64);
                                        } else {
                                            let lb = p.col_lower[j];
                                            let ub = p.col_upper[j];
                                            let gap_lo = if lb.is_finite() {
                                                (rem as f64) * (x[j] - lb).max(0.0)
                                            } else {
                                                f64::INFINITY
                                            };
                                            let gap_hi = if ub.is_finite() {
                                                ((k - rem) as f64) * (ub - x[j]).max(0.0)
                                            } else {
                                                f64::INFINITY
                                            };
                                            if gap_lo <= gap_hi && gap_lo.is_finite() {
                                                adj_num =
                                                    (-(rem as f64)).mul_add(lb, adj_num).next_up();
                                                if q != 0 {
                                                    exact_map.insert(j, q as f64);
                                                }
                                            } else if gap_hi.is_finite() {
                                                adj_num = ((k - rem) as f64)
                                                    .mul_add(ub, adj_num)
                                                    .next_up();
                                                if q + 1 != 0 {
                                                    exact_map.insert(j, (q + 1) as f64);
                                                }
                                            } else {
                                                ok2 = false;
                                                break;
                                            }
                                        }
                                    }
                                    if ok2 && !exact_map.is_empty() {
                                        // Since every variable in exact_map is integer (or implied-integer)
                                        // and every coeff is an exact integer, LHS is integer => floor(adj_num / k) is EXACT!
                                        let safe_rhs = (adj_num / kf + 1e-11).floor();
                                        if let Some(c) =
                                            build_cut(exact_map, safe_rhs, CutType::MIR, x)
                                        {
                                            out.push(c);
                                        }
                                    }
                                } else if !cut_map.is_empty() {
                                    if let Some(c) = build_cut(cut_map, rhs_adj, CutType::MIR, x) {
                                        out.push(c);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// 4. Multi-Row (2–4) Continuous c-MIR with VUB substitution & implied integers:
    ///    Aggregates 2..=4 tight LP rows sharing an active continuous variable to
    ///    cancel that continuous variable, substitutes VUB/VLBs on remaining active
    ///    continuous variables, and applies exact outward-rounded c-MIR.
    fn separate_multirow_cmir(
        &self,
        p: &LpProblem,
        csr: &CsrMatrix,
        x: &[f64],
        deadline: Instant,
        out: &mut Vec<Cut>,
    ) {
        // Collect tight rows (`slack <= 1e-4`) indexed by continuous columns with positive LP value.
        let mut tight_rows: Vec<(usize, f64, f64)> = Vec::new(); // (row, sign, rhs)
        let mut by_cont: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new(); // col -> (tight_idx, coeff)
        for i in 0..p.num_rows {
            if tight_rows.len() >= 256 || Instant::now() >= deadline {
                break;
            }
            let (js, vals) = csr.row_slice(i);
            if js.len() < 2 || js.len() > 48 {
                continue;
            }
            for (sign, rhs) in [(1.0, p.row_upper[i]), (-1.0, -p.row_lower[i])] {
                if !rhs.is_finite() {
                    continue;
                }
                let mut act = 0.0_f64;
                for (&j, &v) in js.iter().zip(vals.iter()) {
                    act += (sign * v) * x[j];
                }
                if (rhs - act).abs() > 1e-4 {
                    continue;
                }
                let idx = tight_rows.len();
                let mut has_cont = false;
                for (&j, &v) in js.iter().zip(vals.iter()) {
                    if !self
                        .handoff
                        .implied_integers
                        .get(j)
                        .copied()
                        .unwrap_or(false)
                        && x[j].abs() > 1e-4
                    {
                        by_cont.entry(j).or_default().push((idx, sign * v));
                        has_cont = true;
                    }
                }
                if has_cont {
                    tight_rows.push((i, sign, rhs));
                }
            }
        }
        if tight_rows.len() < 2 {
            return;
        }

        let mut base_row: BTreeMap<usize, f64> = BTreeMap::new();
        for (&pivot_col, inc) in by_cont.iter().take(64) {
            if out.len() >= 80 || Instant::now() >= deadline {
                break;
            }
            // Need one row with positive coeff and one with negative coeff on `pivot_col`
            // so a positive combination cancels `pivot_col`!
            let pos = inc.iter().find(|&&(_, a)| a > 1e-8);
            let neg = inc.iter().find(|&&(_, a)| a < -1e-8);
            let (Some(&(r_pos, a_pos)), Some(&(r_neg, a_neg))) = (pos, neg) else {
                continue;
            };
            let w_neg = a_pos / (-a_neg);
            if !(1e-4..=1e4).contains(&w_neg) {
                continue;
            }
            base_row.clear();
            let (i1, s1, rhs1) = tight_rows[r_pos];
            let (i2, s2, rhs2) = tight_rows[r_neg];
            for (&j, &v) in csr.row_slice(i1).0.iter().zip(csr.row_slice(i1).1.iter()) {
                *base_row.entry(j).or_insert(0.0) += s1 * v;
            }
            for (&j, &v) in csr.row_slice(i2).0.iter().zip(csr.row_slice(i2).1.iter()) {
                *base_row.entry(j).or_insert(0.0) += w_neg * (s2 * v);
            }
            base_row.remove(&pivot_col);
            let mut rhs = (rhs1 + w_neg * rhs2).next_up();

            // Optionally aggregate up to 2 more tight rows cancelling remaining active continuous vars.
            for _step in 0..2 {
                let next_pivot = base_row
                    .iter()
                    .find(|&(&j, &a)| {
                        a.abs() > 1e-8
                            && !self
                                .handoff
                                .implied_integers
                                .get(j)
                                .copied()
                                .unwrap_or(false)
                            && x[j].abs() > 1e-4
                    })
                    .map(|(&j, &a)| (j, a));
                let Some((pj, pa)) = next_pivot else { break };
                let Some(inc2) = by_cont.get(&pj) else { break };
                let Some(&(r3, a3)) = inc2
                    .iter()
                    .find(|&&(ri, a)| ri != r_pos && ri != r_neg && a * pa < -1e-12)
                else {
                    break;
                };
                let w3 = (-pa) / a3;
                if !(1e-4..=1e4).contains(&w3) {
                    break;
                }
                let (i3, s3, rhs3) = tight_rows[r3];
                for (&j, &v) in csr.row_slice(i3).0.iter().zip(csr.row_slice(i3).1.iter()) {
                    *base_row.entry(j).or_insert(0.0) += w3 * (s3 * v);
                }
                base_row.remove(&pj);
                rhs = w3.mul_add(rhs3, rhs).next_up();
            }

            // Substitute VUB/VLBs for continuous variables where tight at LP point, then apply c-MIR!
            let mut work = base_row.clone();
            let cont_keys: Vec<(usize, f64)> = work
                .iter()
                .filter(|&(&j, &a)| {
                    a.abs() > 1e-12
                        && !self
                            .handoff
                            .implied_integers
                            .get(j)
                            .copied()
                            .unwrap_or(false)
                })
                .map(|(&j, &a)| (j, a))
                .collect();
            for (j, a) in cont_keys {
                if a < 0.0 {
                    // Replace `-|a| * x_j` with `-|a| * (slope * y + intercept)` using tightest VUB
                    // (since `x_j <= slope * y + intercept` implies `-|a| x_j >= -|a|(slope y + intercept)`!).
                    if let Some(vubs) = self.vubs_by_var.get(&j) {
                        if let Some(vb) = vubs.iter().min_by(|u, v| {
                            let vu = u.slope * x[u.bin] + u.intercept;
                            let vv = v.slope * x[v.bin] + v.intercept;
                            vu.total_cmp(&vv)
                        }) {
                            let val_vb = vb.slope * x[vb.bin] + vb.intercept;
                            if val_vb < p.col_upper[j] - 1e-6 && (val_vb - x[j]).abs() < 0.1 {
                                work.remove(&j);
                                *work.entry(vb.bin).or_insert(0.0) += a * vb.slope;
                                rhs = (-a).mul_add(vb.intercept, rhs).next_up();
                            }
                        }
                    }
                } else if a > 0.0 {
                    // Replace `+a * x_j` with `+a * (slope * y + intercept)` using tightest VLB
                    // (`x_j >= slope * y + intercept` implies `a * x_j >= a*(slope y + intercept)`!).
                    if let Some(vlbs) = self.vlbs_by_var.get(&j) {
                        if let Some(vb) = vlbs.iter().max_by(|u, v| {
                            let vu = u.slope * x[u.bin] + u.intercept;
                            let vv = v.slope * x[v.bin] + v.intercept;
                            vu.total_cmp(&vv)
                        }) {
                            let val_vb = vb.slope * x[vb.bin] + vb.intercept;
                            if val_vb > p.col_lower[j] + 1e-6 && (x[j] - val_vb).abs() < 0.1 {
                                work.remove(&j);
                                *work.entry(vb.bin).or_insert(0.0) += a * vb.slope;
                                rhs = (-a).mul_add(vb.intercept, rhs).next_up();
                            }
                        }
                    }
                }
            }

            // Apply exact c-MIR with candidate divisors delta from integer coefficients.
            let mut deltas = vec![1.0_f64];
            for (&j, &a) in &work {
                if self
                    .handoff
                    .implied_integers
                    .get(j)
                    .copied()
                    .unwrap_or(false)
                    && a.abs() > 1e-4
                    && a.abs() < 1e4
                    && deltas.len() < 4
                {
                    deltas.push(a.abs());
                }
            }
            for delta in deltas {
                if let Some(c) =
                    apply_cmir_row(p, &self.handoff.implied_integers, &work, rhs, delta, x)
                {
                    out.push(c);
                    break;
                }
            }
        }
    }

    /// 5. Root Disjunctive / Split (CGLP) Cut Separator:
    ///    For fractional binary variables `0.1 <= x_b <= 0.9` at the root, solves a
    ///    compact Cut-Generating LP on the local neighborhood of tight rows via
    ///    `LpSession`, then independently certifies the cut on BOTH disjunction
    ///    branches (`x_b <= 0` and `x_b >= 1`) with exact outward rounding!
    fn separate_root_cglp(
        &self,
        p: &LpProblem,
        csr: &CsrMatrix,
        x: &[f64],
        deadline: Instant,
        out: &mut Vec<Cut>,
    ) {
        let mut frac_bins: Vec<(f64, usize)> = (0..p.num_cols)
            .filter_map(|j| {
                if p.integrality[j] != Integrality::Continuous
                    && p.col_lower[j] == 0.0
                    && p.col_upper[j] == 1.0
                {
                    let f = x[j].min(1.0 - x[j]);
                    (f >= 0.1).then_some((f, j))
                } else {
                    None
                }
            })
            .collect();
        frac_bins.sort_by(|a, b| b.0.total_cmp(&a.0));
        let budget_end = deadline.min(Instant::now() + Duration::from_millis(12));

        for &(_, b_col) in frac_bins.iter().take(4) {
            if Instant::now() >= budget_end || out.len() >= 96 {
                break;
            }
            // Collect <= 12 tight rows incident to b_col (in <= form: a_k^T x <= d_k).
            let mut local_rows: Vec<(Vec<(usize, f64)>, f64)> = Vec::new();
            let (inc_rows, _) = p.a_matrix.col_slice(b_col);
            for &ri in inc_rows {
                if local_rows.len() >= 12 {
                    break;
                }
                let (js, vals) = csr.row_slice(ri);
                if js.len() > 24 {
                    continue;
                }
                for (sign, rhs) in [(1.0, p.row_upper[ri]), (-1.0, -p.row_lower[ri])] {
                    if !rhs.is_finite() {
                        continue;
                    }
                    let act: f64 = js.iter().zip(vals).map(|(&j, &v)| sign * v * x[j]).sum();
                    if (rhs - act).abs() <= 1e-2 {
                        let terms: Vec<(usize, f64)> =
                            js.iter().zip(vals).map(|(&j, &v)| (j, sign * v)).collect();
                        local_rows.push((terms, rhs));
                    }
                }
            }
            if local_rows.len() < 2 {
                continue;
            }
            // Collect active support columns (must all have finite bounds for bounded CGLP).
            let mut cols: Vec<usize> = Vec::new();
            for (terms, _) in &local_rows {
                for &(j, _) in terms {
                    if !cols.contains(&j) {
                        cols.push(j);
                    }
                }
            }
            cols.sort_unstable();
            if cols.len() > 32
                || cols
                    .iter()
                    .any(|&j| !p.col_lower[j].is_finite() || !p.col_upper[j].is_finite())
            {
                continue;
            }
            let Some(b_pos) = cols.binary_search(&b_col).ok() else {
                continue;
            };
            // Also include column box bounds `x_j <= u_j` and `-x_j <= -l_j` as rows in CGLP!
            for &j in &cols {
                if j == b_col {
                    continue;
                }
                if (x[j] - p.col_lower[j]).abs() <= 0.25 {
                    local_rows.push((vec![(j, -1.0)], -p.col_lower[j]));
                }
                if (p.col_upper[j] - x[j]).abs() <= 0.25 {
                    local_rows.push((vec![(j, 1.0)], p.col_upper[j]));
                }
            }
            let r_cnt = local_rows.len();
            let c_cnt = cols.len();
            // CGLP variables:
            //   0..c_cnt             : alpha[0..c_cnt] (free in [-10, 10])
            //   c_cnt                : beta            (free in [-1e4, 1e4])
            //   c_cnt+1 .. +r_cnt    : u[0..r_cnt] >= 0 (branch 0: x_b <= 0)
            //   .. +1                : u_0 >= 0         (multiplier on x_b <= 0)
            //   .. +r_cnt            : v[0..r_cnt] >= 0 (branch 1: -x_b <= -1)
            //   .. +1                : v_0 >= 0         (multiplier on -x_b <= -1)
            let beta_col = c_cnt;
            let u_base = c_cnt + 1;
            let u0_col = u_base + r_cnt;
            let v_base = u0_col + 1;
            let v0_col = v_base + r_cnt;
            let n_vars = v0_col + 1;

            // Constraints (rows of CGLP):
            //   0..c_cnt           : alpha_j - sum_r u_r A_{rj} - u_0*1_{j=b} <= 0  (Wait: for valid cut `alpha^T x <= beta`,
            //                        we need `alpha_j == (u^T A)_j + u_0 e_b` on branch 0? Specifically for all x in [l,u],
            //                        since box bounds are in A, `alpha_j = (u^T A)_j + u_0 e_b` and `beta >= u^T rhs`!)
            //   c_cnt..2*c_cnt     : alpha_j - sum_r v_r A_{rj} + v_0*1_{j=b} == 0
            //   2*c_cnt            : beta - sum_r u_r rhs_r >= 0
            //   2*c_cnt + 1        : beta - sum_r v_r rhs_r + v_0 >= 0
            //   2*c_cnt + 2        : sum u + u_0 + sum v + v_0 == 1   (standard normalization)
            let n_rows = 2 * c_cnt + 3;
            let mut r_idx = Vec::new();
            let mut c_idx = Vec::new();
            let mut v_val = Vec::new();
            let mut row_lo = vec![0.0_f64; n_rows];
            let mut row_hi = vec![0.0_f64; n_rows];
            // Rows 0..2*c_cnt are equalities == 0.
            // Row 2*c_cnt and 2*c_cnt+1 are >= 0.
            row_hi[2 * c_cnt] = f64::INFINITY;
            row_hi[2 * c_cnt + 1] = f64::INFINITY;
            // Normalization row == 1.
            row_lo[2 * c_cnt + 2] = 1.0;
            row_hi[2 * c_cnt + 2] = 1.0;

            for pos in 0..c_cnt {
                r_idx.push(pos);
                c_idx.push(pos);
                v_val.push(1.0);
                r_idx.push(c_cnt + pos);
                c_idx.push(pos);
                v_val.push(1.0);
            }
            // beta in rows 2*c_cnt and 2*c_cnt+1
            r_idx.push(2 * c_cnt);
            c_idx.push(beta_col);
            v_val.push(1.0);
            r_idx.push(2 * c_cnt + 1);
            c_idx.push(beta_col);
            v_val.push(1.0);

            for (ri, (terms, rhs)) in local_rows.iter().enumerate() {
                let uc = u_base + ri;
                let vc = v_base + ri;
                for &(orig_j, a) in terms {
                    if let Ok(pos) = cols.binary_search(&orig_j) {
                        r_idx.push(pos);
                        c_idx.push(uc);
                        v_val.push(-a);
                        r_idx.push(c_cnt + pos);
                        c_idx.push(vc);
                        v_val.push(-a);
                    }
                }
                r_idx.push(2 * c_cnt);
                c_idx.push(uc);
                v_val.push(-*rhs);
                r_idx.push(2 * c_cnt + 1);
                c_idx.push(vc);
                v_val.push(-*rhs);
                r_idx.push(2 * c_cnt + 2);
                c_idx.push(uc);
                v_val.push(1.0);
                r_idx.push(2 * c_cnt + 2);
                c_idx.push(vc);
                v_val.push(1.0);
            }
            // u_0 (branch 0: x_b <= 0)
            r_idx.push(b_pos);
            c_idx.push(u0_col);
            v_val.push(-1.0);
            r_idx.push(2 * c_cnt + 2);
            c_idx.push(u0_col);
            v_val.push(1.0);
            // v_0 (branch 1: -x_b <= -1)
            r_idx.push(c_cnt + b_pos);
            c_idx.push(v0_col);
            v_val.push(1.0);
            r_idx.push(2 * c_cnt + 1);
            c_idx.push(v0_col);
            v_val.push(1.0);
            r_idx.push(2 * c_cnt + 2);
            c_idx.push(v0_col);
            v_val.push(1.0);

            // Minimize -(alpha^T x^* - beta) = beta - alpha^T x^*
            let mut cost = vec![0.0_f64; n_vars];
            for (pos, &orig_j) in cols.iter().enumerate() {
                cost[pos] = -x[orig_j];
            }
            cost[beta_col] = 1.0;
            let mut col_lo = vec![0.0_f64; n_vars];
            let mut col_hi = vec![f64::INFINITY; n_vars];
            for pos in 0..c_cnt {
                col_lo[pos] = -10.0;
                col_hi[pos] = 10.0;
            }
            col_lo[beta_col] = -1e4;
            col_hi[beta_col] = 1e4;

            let cglp = LpProblem {
                name: String::new(),
                num_rows: n_rows,
                num_cols: n_vars,
                a_matrix: xepa_core::CscMatrix::from_coo(&r_idx, &c_idx, &v_val, n_rows, n_vars),
                cost,
                col_lower: col_lo,
                col_upper: col_hi,
                row_lower: row_lo,
                row_upper: row_hi,
                offset: 0.0,
                sense: ObjSense::Minimize,
                col_names: vec![],
                row_names: vec![],
                integrality: vec![Integrality::Continuous; n_vars],
            };
            let mut lp = xepa_simplex::session::LpSession::new(cglp);
            let res = lp.solve(xepa_simplex::SimplexConfig {
                time_limit: 0.005,
                max_iterations: 400,
                use_presolve: false,
                ..Default::default()
            });
            if res.status != xepa_simplex::SimplexStatus::Optimal || res.objective >= -1e-4 {
                continue;
            }
            // Independent Farkas certification on BOTH branches using non-negative (u, u0) and (v, v0)!
            let mut lhs0 = vec![0.0_f64; c_cnt];
            let mut lhs1 = vec![0.0_f64; c_cnt];
            let mut rhs0 = 0.0_f64;
            let mut rhs1 = 0.0_f64;
            for (ri, (terms, rhs)) in local_rows.iter().enumerate() {
                let u = res.x[u_base + ri].max(0.0);
                let v = res.x[v_base + ri].max(0.0);
                if u > 0.0 {
                    for &(orig_j, a) in terms {
                        if let Ok(pos) = cols.binary_search(&orig_j) {
                            lhs0[pos] += u * a;
                        }
                    }
                    rhs0 = u.mul_add(*rhs, rhs0).next_up();
                }
                if v > 0.0 {
                    for &(orig_j, a) in terms {
                        if let Ok(pos) = cols.binary_search(&orig_j) {
                            lhs1[pos] += v * a;
                        }
                    }
                    rhs1 = v.mul_add(*rhs, rhs1).next_up();
                }
            }
            let u0 = res.x[u0_col].max(0.0);
            let v0 = res.x[v0_col].max(0.0);
            lhs0[b_pos] += u0;
            lhs1[b_pos] -= v0;
            rhs1 = (rhs1 - v0).next_up();

            // Exact Balas disjunctive cut on `x in [l, u]` for BOTH branches:
            //   Choose `alpha_j = min(lhs0_j, lhs1_j)` when `x_j` is closer to `l_j`
            //   (or `l_j` finite, `u_j` infinite) so `d0, d1 <= 0` and active lower
            //   bounds suffer ZERO box-bound weakening; choose `max(lhs0_j, lhs1_j)`
            //   when `x_j` is closer to `u_j` so active upper bounds suffer ZERO
            //   weakening. Exact outward-rounded RHS certifies BOTH branches.
            let mut by_col: BTreeMap<usize, f64> = BTreeMap::new();
            let mut cert_rhs0 = rhs0;
            let mut cert_rhs1 = rhs1;
            for (pos, &orig_j) in cols.iter().enumerate() {
                let lo = p.col_lower[orig_j];
                let hi = p.col_upper[orig_j];
                let alpha = if lo.is_finite() && hi.is_finite() {
                    if x[orig_j] - lo <= hi - x[orig_j] {
                        lhs0[pos].min(lhs1[pos])
                    } else {
                        lhs0[pos].max(lhs1[pos])
                    }
                } else if lo.is_finite() {
                    lhs0[pos].min(lhs1[pos])
                } else if hi.is_finite() {
                    lhs0[pos].max(lhs1[pos])
                } else {
                    0.5 * (lhs0[pos] + lhs1[pos])
                };
                let d0 = alpha - lhs0[pos];
                let d1 = alpha - lhs1[pos];
                let b0 = if d0 >= 0.0 { hi } else { lo };
                let b1 = if d1 >= 0.0 { hi } else { lo };
                if d0 != 0.0 {
                    cert_rhs0 = d0.mul_add(b0, cert_rhs0).next_up();
                }
                if d1 != 0.0 {
                    cert_rhs1 = d1.mul_add(b1, cert_rhs1).next_up();
                }
                if alpha.abs() > 1e-10 {
                    by_col.insert(orig_j, alpha);
                }
            }
            let cert_rhs = cert_rhs0.max(cert_rhs1).next_up();
            if let Some(c) = build_cut(by_col, cert_rhs, CutType::MIR, x) {
                out.push(c);
            }
        }
    }
}

/// Apply exact outward-rounded c-MIR to `sum work[j] x_j <= rhs` scaled by `delta > 0`.
fn apply_cmir_row(
    p: &LpProblem,
    implied_int: &[bool],
    work: &BTreeMap<usize, f64>,
    rhs: f64,
    delta: f64,
    x: &[f64],
) -> Option<Cut> {
    if !(delta > 1e-8 && delta.is_finite() && rhs.is_finite()) {
        return None;
    }
    // Shift every variable to nonnegative `x'_j = x_j - lb` (or `ub - x_j` if flipped).
    let mut b = rhs;
    let mut int_terms: Vec<(usize, f64, f64, bool)> = Vec::new(); // (col, coeff_scaled, bound, flipped)
    let mut cont_neg: Vec<(usize, f64, f64, bool)> = Vec::new(); // negative-coeff continuous terms
    for (&j, &a_raw) in work {
        if a_raw.abs() < 1e-12 {
            continue;
        }
        let lb = p.col_lower[j];
        let ub = p.col_upper[j];
        let is_int = implied_int.get(j).copied().unwrap_or(false);
        if is_int {
            // Pick closer bound to x[j] when finite.
            let use_ub =
                ub.is_finite() && (!lb.is_finite() || (ub - x[j]).abs() < (x[j] - lb).abs());
            if use_ub {
                b = (-a_raw).mul_add(ub, b).next_up();
                int_terms.push((j, -a_raw / delta, ub, true));
            } else if lb.is_finite() {
                b = (-a_raw).mul_add(lb, b).next_up();
                int_terms.push((j, a_raw / delta, lb, false));
            } else {
                return None;
            }
        } else {
            // Continuous variable: positive-coeff terms can be relaxed to their lower bound;
            // negative-coeff terms form the continuous `s >= 0` MIR slack.
            if a_raw > 0.0 {
                if !lb.is_finite() {
                    return None;
                }
                b = (-a_raw).mul_add(lb, b).next_up();
            } else if lb.is_finite() {
                b = (-a_raw).mul_add(lb, b).next_up();
                cont_neg.push((j, (-a_raw) / delta, lb, false));
            } else {
                return None;
            }
        }
    }
    if int_terms.is_empty() {
        return None;
    }
    let b_sc = b / delta;
    let beta = b_sc.floor();
    let f0 = b_sc - beta;
    if !(0.02..=0.98).contains(&f0) {
        return None;
    }
    let denom = 1.0 - f0;
    let mut cut_map: BTreeMap<usize, f64> = BTreeMap::new();
    let mut cut_rhs = beta;
    for (j, a, bnd, flipped) in int_terms {
        let fl = a.floor();
        let fj = a - fl;
        let coeff = fl + ((fj - f0).max(0.0) / denom);
        if flipped {
            // coeff * (ub - x_j) => -coeff * x_j on LHS, -coeff * ub on RHS
            *cut_map.entry(j).or_insert(0.0) -= coeff;
            cut_rhs = (-coeff).mul_add(bnd, cut_rhs).next_up();
        } else {
            // coeff * (x_j - lb) => +coeff * x_j on LHS, +coeff * lb on RHS
            *cut_map.entry(j).or_insert(0.0) += coeff;
            cut_rhs = coeff.mul_add(bnd, cut_rhs).next_up();
        }
    }
    for (j, neg_a, lb, _) in cont_neg {
        // - (neg_a / (1 - f0)) * (x_j - lb)
        let c = neg_a / denom;
        *cut_map.entry(j).or_insert(0.0) -= c;
        cut_rhs = (-c).mul_add(lb, cut_rhs).next_up();
    }
    build_cut(cut_map, cut_rhs.next_up(), CutType::MIR, x)
}

fn build_cut(by_col: BTreeMap<usize, f64>, rhs: f64, cut_type: CutType, x: &[f64]) -> Option<Cut> {
    if !rhs.is_finite() {
        return None;
    }
    let mut indices = Vec::with_capacity(by_col.len());
    let mut coefficients = Vec::with_capacity(by_col.len());
    let mut max_abs = 0.0_f64;
    for (j, v) in by_col {
        if !v.is_finite() {
            return None;
        }
        if v.abs() > 1e-10 {
            max_abs = max_abs.max(v.abs());
            indices.push(j);
            coefficients.push(v);
        }
    }
    if indices.is_empty() || max_abs <= 1e-9 || max_abs > 1e9 {
        return None;
    }
    // Check dynamism to keep cut numerically well-conditioned.
    let min_abs = coefficients
        .iter()
        .map(|v| v.abs())
        .fold(f64::INFINITY, f64::min);
    if max_abs / min_abs.max(1e-15) > 1e6 {
        return None;
    }
    let mut cut = Cut {
        indices,
        coefficients,
        rhs,
        cut_type,
        sense: CutSense::Le,
        efficacy: 0.0,
        age: 0,
    };
    if !cut.is_violated_by(x) {
        return None;
    }
    let eff = cut.normalized_efficacy(x);
    if !eff.is_finite() || eff < 1e-4 {
        return None;
    }
    cut.efficacy = eff;
    Some(cut)
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::CscMatrix;

    #[test]
    fn mixing_set_cut_separates_fractional_point_and_holds_for_all_binaries() {
        // s >= 0 (col 0), y1, y2 binary (cols 1, 2)
        // s + 3 y1 >= 3, s + 5 y2 >= 5
        // Fractional point: s = 0, y1 = 1/3, y2 = 1/3? Wait: s + 3*y1 >= 3 needs y1=1 if s=0;
        // Try s = 1, y1 = 2/3, y2 = 4/5 -> satisfies s+3y1=3, s+5y2=5!
        // Mixing inequality: s + 3 y1 + (5-3) y2 >= 5 => 1 + 2 + 1.6 = 4.6 < 5 (VIOLATED by 0.4!).
        let a = CscMatrix::from_coo(&[0, 0, 1, 1], &[0, 1, 0, 2], &[1.0, 3.0, 1.0, 5.0], 2, 3);
        let p = LpProblem {
            name: "mixing".into(),
            num_rows: 2,
            num_cols: 3,
            a_matrix: a,
            cost: vec![1.0, 1.0, 1.0],
            col_lower: vec![0.0; 3],
            col_upper: vec![10.0, 1.0, 1.0],
            row_lower: vec![3.0, 5.0],
            row_upper: vec![f64::INFINITY; 2],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![
                Integrality::Continuous,
                Integrality::Binary,
                Integrality::Binary,
            ],
        };
        let cache = GeneralCutCache::build(&p);
        let csr = p.a_matrix.to_csr();
        let x_frac = [1.0, 2.0 / 3.0, 0.8];
        let mut cuts = Vec::new();
        cache.separate_mixing(&p, &x_frac, &mut cuts);
        assert!(
            !cuts.is_empty(),
            "mixing set should separate fractional point"
        );
        // Verify cut holds for ALL feasible (s, y1, y2) corners!
        for y1 in [0.0_f64, 1.0] {
            for y2 in [0.0_f64, 1.0] {
                let s_min = (3.0_f64 - 3.0 * y1).max(5.0 - 5.0 * y2).max(0.0);
                for s in [s_min, s_min + 2.0] {
                    let pt = [s, y1, y2];
                    for c in &cuts {
                        assert!(
                            c.is_satisfied_by(&pt),
                            "cut violated by feasible {pt:?}: {c:?}"
                        );
                    }
                }
            }
        }
        let _ = csr;
    }

    #[test]
    fn superadditive_lifted_flow_cover_separates_and_is_globally_valid() {
        // Single-node fixed-charge flow: x0 + x1 + x2 <= 5
        // VUBs: x0 <= 4 y0, x1 <= 4 y1, x2 <= 5 y2 (cols 0..3 continuous, cols 3..6 binary)
        // Cover C+ = {0, 1} has u_0 + u_1 = 8 > 5, lambda = 3, u_bar = 4.
        // Arc 2 outside C+ has u_2 = 5 > u_bar = 4 -> GNS alpha(5) = 5 - 3 = 2 (strictly < 5)!
        // Fractional point: x0=2, y0=0.5, x1=2, y1=0.5, x2=1, y2=0.2 => x0+x1+x2 = 5.
        let a = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 1, 2, 0, 3, 1, 4, 2, 5],
            &[1.0, 1.0, 1.0, 1.0, -4.0, 1.0, -4.0, 1.0, -5.0],
            4,
            6,
        );
        let p = LpProblem {
            name: "flow".into(),
            num_rows: 4,
            num_cols: 6,
            a_matrix: a,
            cost: vec![0.0; 6],
            col_lower: vec![0.0; 6],
            col_upper: vec![4.0, 4.0, 5.0, 1.0, 1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY; 4],
            row_upper: vec![5.0, 0.0, 0.0, 0.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        };
        let cache = GeneralCutCache::build(&p);
        let csr = p.a_matrix.to_csr();
        let x_frac = [2.0, 2.0, 1.0, 0.5, 0.5, 0.2];
        let mut cuts = Vec::new();
        cache.separate_flow_covers(&p, &csr, &x_frac, &mut cuts);
        assert!(!cuts.is_empty(), "lifted flow cover should separate x_frac");
        // Verify on exhaustive grid of all binary combinations & extreme flow allocations!
        for mask in 0..8usize {
            let y0 = (mask & 1) as f64;
            let y1 = ((mask >> 1) & 1) as f64;
            let y2 = ((mask >> 2) & 1) as f64;
            for x0 in [0.0, 2.0 * y0, 4.0 * y0] {
                for x1 in [0.0, 2.0 * y1, 4.0 * y1] {
                    let x2_max = (5.0 - x0 - x1).min(5.0 * y2);
                    if x2_max < -1e-12 {
                        continue;
                    }
                    for x2 in [0.0, x2_max.max(0.0)] {
                        let pt = [x0, x1, x2, y0, y1, y2];
                        if x0 + x1 + x2 <= 5.0 + 1e-9 {
                            for c in &cuts {
                                assert!(
                                    c.is_satisfied_by(&pt),
                                    "flow cover violated by feasible {pt:?}: {c:?}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mod_3_cut_separates_fractional_point_and_is_valid_for_all_integers() {
        // Row 0: 2*x0 + 1*x1 <= 2
        // Row 1: 1*x0 + 2*x1 <= 2
        // Sum (u=1, v=1): 3*x0 + 3*x1 <= 4 => x0 + x1 <= floor(4/3) = 1!
        // Fractional point: x0 = 2/3, x1 = 2/3 satisfies both rows, violates x0 + x1 <= 1!
        let a = CscMatrix::from_coo(&[0, 0, 1, 1], &[0, 1, 0, 1], &[2.0, 1.0, 1.0, 2.0], 2, 2);
        let p = LpProblem {
            name: "mod3".into(),
            num_rows: 2,
            num_cols: 2,
            a_matrix: a,
            cost: vec![-1.0, -1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![2.0, 2.0],
            row_lower: vec![f64::NEG_INFINITY; 2],
            row_upper: vec![2.0, 2.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Integer; 2],
        };
        let cache = GeneralCutCache::build(&p);
        let csr = p.a_matrix.to_csr();
        let mut cuts = Vec::new();
        cache.separate_mod_k(
            &p,
            &csr,
            &[2.0 / 3.0, 2.0 / 3.0],
            Instant::now() + Duration::from_secs(2),
            &mut cuts,
        );
        assert!(!cuts.is_empty(), "mod-3 should separate (2/3, 2/3)");
        for x0 in 0..=2 {
            for x1 in 0..=2 {
                if 2 * x0 + x1 <= 2 && x0 + 2 * x1 <= 2 {
                    let pt = [x0 as f64, x1 as f64];
                    for c in &cuts {
                        assert!(c.is_satisfied_by(&pt), "mod-3 violated by {pt:?}: {c:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn root_cglp_split_cut_separates_and_certifies_both_branches() {
        // Classic 2D split-cut polytope:
        //   2*x0 + 2*x1 <= 3
        //  -2*x0 + 2*x1 <= 1
        //   x0 in {0, 1}, x1 in [0, 2]
        // LP optimum is (x0=0.5, x1=1.0), whereas on x0=0 => x1 <= 0.5 and on x0=1 => x1 <= 0.5!
        // So the split cut x1 <= 0.5 is strictly violated by 0.5!
        let a = CscMatrix::from_coo(&[0, 0, 1, 1], &[0, 1, 0, 1], &[2.0, 2.0, -2.0, 2.0], 2, 2);
        let p = LpProblem {
            name: "split".into(),
            num_rows: 2,
            num_cols: 2,
            a_matrix: a,
            cost: vec![0.0, -1.0],
            col_lower: vec![0.0, 0.0],
            col_upper: vec![1.0, 2.0],
            row_lower: vec![f64::NEG_INFINITY; 2],
            row_upper: vec![3.0, 1.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![],
            row_names: vec![],
            integrality: vec![Integrality::Binary, Integrality::Continuous],
        };
        let cache = GeneralCutCache::build(&p);
        let csr = p.a_matrix.to_csr();
        let mut cuts = Vec::new();
        cache.separate_root_cglp(
            &p,
            &csr,
            &[0.5, 1.0],
            Instant::now() + Duration::from_secs(2),
            &mut cuts,
        );
        assert!(!cuts.is_empty(), "root CGLP should separate (0.5, 1.0)");
        // Verify on all integer-branch extreme points: (0,0), (0,0.5), (1,0), (1,0.5)
        for pt in [[0.0, 0.0], [0.0, 0.5], [1.0, 0.0], [1.0, 0.5]] {
            for c in &cuts {
                assert!(c.is_satisfied_by(&pt), "CGLP cut violated by {pt:?}: {c:?}");
            }
        }
    }
}
