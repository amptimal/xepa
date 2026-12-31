//! Marchand-Wolsey c-MIR (Complemented Mixed-Integer Rounding) and VUB cut separator.
//!
//! Extracts variable upper bounds (`x_c <= M * y_b + d`) and applies exact
//! bound/VUB substitution + scaling + MIR rounding to original constraint rows
//! and 2-row aggregations. Every generated cut is conservatively relaxed for
//! floating-point soundness and filtered by dynamic range and efficacy.

use xepa_core::lp::{Integrality, LpProblem};
use xepa_core::sparse::CsrMatrix;

mod gmi;
#[cfg(test)]
mod validation;
mod work;
use work::{ContSub, MirWork, RowSum};

use crate::cuts::{Cut, CutSense, CutType};

const ZERO_TOL: f64 = 1e-12;
const F0_MIN: f64 = 1e-3;
const MAX_DYN_RANGE: f64 = 1e5;
const MAX_CUT_NNZ: usize = 256;

/// Variable upper bound: `x_col <= coeff * y_bin + offset` with `coeff > 0`, `y_bin` integer/binary.
#[derive(Debug, Clone, Copy)]
struct Vub {
    bin_col: usize,
    coeff: f64,
    offset: f64,
}

/// Variable lower bound: `x_col >= coeff * y_bin + offset` with `coeff > 0`, `y_bin` integer/binary.
#[derive(Debug, Clone, Copy)]
struct Vlb {
    bin_col: usize,
    coeff: f64,
    offset: f64,
}

/// Precomputed row/VUB structure for fast repeated c-MIR separation.
pub struct CmirSeparator {
    pub(super) csr: CsrMatrix,
    vubs: Vec<Option<Vub>>,
    vlbs: Vec<Option<Vlb>>,
    is_int: Vec<bool>,
    has_continuous: bool,
    has_vub: bool,
}

impl CmirSeparator {
    /// Build CSR and extract tightest VUB/VLB per variable from 2-entry constraints.
    pub fn new(problem: &LpProblem) -> Self {
        let csr = problem.a_matrix.to_csr();
        let n = problem.num_cols;
        let is_int: Vec<bool> = (0..n)
            .map(|j| problem.integrality[j] != Integrality::Continuous)
            .collect();
        let mut vubs: Vec<Option<Vub>> = vec![None; n];
        let mut vlbs: Vec<Option<Vlb>> = vec![None; n];

        for i in 0..problem.num_rows {
            let (cols, vals) = csr.row_slice(i);
            if cols.len() != 2 {
                continue;
            }
            let (c0, v0) = (cols[0], vals[0]);
            let (c1, v1) = (cols[1], vals[1]);
            if v0.abs() < ZERO_TOL || v1.abs() < ZERO_TOL {
                continue;
            }
            // Check both <= row_upper and >= row_lower
            let checks = [(problem.row_upper[i], 1.0), (problem.row_lower[i], -1.0)];
            for (bound, sign) in checks {
                if !bound.is_finite() {
                    continue;
                }
                let rhs = sign * bound;
                let a0 = sign * v0;
                let a1 = sign * v1;
                // Pattern: a_c * x_c + a_b * y_b <= rhs
                for (xc, ac, yb, ab) in [(c0, a0, c1, a1), (c1, a1, c0, a0)] {
                    if !is_int[yb] || is_int[xc] {
                        continue;
                    }
                    // x_c <= (-ab / ac) * y_b + (rhs / ac) when ac > 0, ab < 0
                    if ac > ZERO_TOL && ab < -ZERO_TOL {
                        let coeff = -ab / ac;
                        let offset = rhs / ac;
                        if coeff.is_finite() && offset.is_finite() && coeff > 1e-9 && coeff < 1e9 {
                            let better = vubs[xc].is_none_or(|old| coeff < old.coeff);
                            if better {
                                vubs[xc] = Some(Vub {
                                    bin_col: yb,
                                    coeff,
                                    offset,
                                });
                            }
                        }
                    }
                    // -x_c <= ... => x_c >= (ab / -ac) * y_b - (rhs / -ac) when ac < 0, ab > 0
                    if ac < -ZERO_TOL && ab > ZERO_TOL {
                        let coeff = ab / (-ac);
                        let offset = -rhs / (-ac);
                        if coeff.is_finite() && offset.is_finite() && coeff > 1e-9 && coeff < 1e9 {
                            let better = vlbs[xc].is_none_or(|old| coeff > old.coeff);
                            if better {
                                vlbs[xc] = Some(Vlb {
                                    bin_col: yb,
                                    coeff,
                                    offset,
                                });
                            }
                        }
                    }
                }
            }
        }

        Self {
            csr,
            has_continuous: is_int.contains(&false),
            has_vub: vubs.iter().any(Option::is_some),
            vubs,
            vlbs,
            is_int,
        }
    }

    /// Separate violated c-MIR cuts from original rows and 2-row aggregations.
    pub fn separate(&self, problem: &LpProblem, solution: &[f64], max_cuts: usize) -> Vec<Cut> {
        let mut cuts = Vec::new();
        let n = problem.num_cols;
        let m = problem.num_rows;
        if m == 0 || n == 0 || max_cuts == 0 {
            return cuts;
        }

        // Track rows with tight/near-tight activity so we focus on binding rows first
        let mut row_work = Vec::with_capacity(64);
        let mut work = MirWork::new(n);

        for i in 0..m {
            let (cols, vals) = self.csr.row_slice(i);
            if cols.is_empty() || cols.len() > MAX_CUT_NNZ {
                continue;
            }
            // Compute row activity
            let mut act = 0.0;
            let mut has_frac_int = false;
            let mut has_vub_cont = false;
            for (&j, &a) in cols.iter().zip(vals.iter()) {
                let xj = solution[j];
                act += a * xj;
                if self.is_int[j] {
                    let f = (xj - xj.round()).abs();
                    if f > 1e-5 {
                        has_frac_int = true;
                    }
                } else if self.vubs[j].is_some() || self.vlbs[j].is_some() {
                    has_vub_cont = true;
                }
            }
            if !has_frac_int && !has_vub_cont {
                continue;
            }

            // Try <= row_upper if near tight
            if problem.row_upper[i].is_finite() {
                let slack = problem.row_upper[i] - act;
                if slack <= 1e-2 * problem.row_upper[i].abs().max(1.0) {
                    row_work.clear();
                    for (&j, &a) in cols.iter().zip(vals.iter()) {
                        if a.abs() > ZERO_TOL {
                            row_work.push((j, a));
                        }
                    }
                    if let Some(cut) = self.separate_row(
                        problem,
                        solution,
                        &row_work,
                        problem.row_upper[i],
                        &mut work,
                    ) {
                        cuts.push(cut);
                    }
                }
            }

            // Try >= row_lower (negated to <= -row_lower) if near tight
            if problem.row_lower[i].is_finite() {
                let slack = act - problem.row_lower[i];
                if slack <= 1e-2 * problem.row_lower[i].abs().max(1.0) {
                    row_work.clear();
                    for (&j, &a) in cols.iter().zip(vals.iter()) {
                        if a.abs() > ZERO_TOL {
                            row_work.push((j, -a));
                        }
                    }
                    if let Some(cut) = self.separate_row(
                        problem,
                        solution,
                        &row_work,
                        -problem.row_lower[i],
                        &mut work,
                    ) {
                        cuts.push(cut);
                    }
                }
            }

            if cuts.len() >= max_cuts * 3 {
                break;
            }
        }

        // Pass 1.5: Padberg-Van Roy-Wolsey Simple Generalized Flow Cover cuts on
        // original rows and short equality-chain aggregations (lot-sizing / network design).
        self.separate_flow_covers(
            problem,
            solution,
            max_cuts * 2,
            &mut cuts,
            &mut work.coeff_buf,
            &mut work.touched,
        );

        // Pass 2: 2-row continuous-variable elimination aggregation (Marchand-Wolsey).
        // Canceling an intermediate continuous variable between two tight rows uncovers
        // multi-row MIR / flow-cover inequalities on network & lot-sizing MIPs.
        if self.has_continuous && cuts.len() < max_cuts * 2 {
            let mut tight_rows: Vec<(usize, f64, f64)> = Vec::new(); // (row, sign, rhs)
            for i in 0..m {
                let (cols, vals) = self.csr.row_slice(i);
                if cols.is_empty() || cols.len() > 64 {
                    continue;
                }
                let mut act = 0.0;
                for (&j, &a) in cols.iter().zip(vals.iter()) {
                    act += a * solution[j];
                }
                if problem.row_upper[i].is_finite() {
                    let slack = problem.row_upper[i] - act;
                    if slack <= 1e-3 * problem.row_upper[i].abs().max(1.0) {
                        tight_rows.push((i, 1.0, problem.row_upper[i]));
                    }
                }
                if problem.row_lower[i].is_finite() {
                    let slack = act - problem.row_lower[i];
                    if slack <= 1e-3 * problem.row_lower[i].abs().max(1.0) {
                        tight_rows.push((i, -1.0, -problem.row_lower[i]));
                    }
                }
                if tight_rows.len() >= 512 {
                    break;
                }
            }

            // At most 513 signed rows of width 64 participate. Group only
            // their active continuous entries, in model-column order. A
            // stable sort retains the first four neighbors of each pivot.
            let mut pivots = Vec::new();
            for (pos, &(i, _, _)) in tight_rows.iter().enumerate() {
                let (cols, vals) = self.csr.row_slice(i);
                for (&j, &v) in cols.iter().zip(vals) {
                    let lo = problem.col_lower[j];
                    if !self.is_int[j]
                        && v.abs() > ZERO_TOL
                        && !(lo.is_finite() && (solution[j] - lo).abs() < 1e-6)
                    {
                        pivots.push((j, pos, v));
                    }
                }
            }
            pivots.sort_by_key(|entry| entry.0);
            let mut agg_touched = Vec::with_capacity(128);
            let mut agg_tried = 0usize;

            'agg_outer: for group in pivots.chunk_by(|a, b| a.0 == b.0) {
                let list = &group[..group.len().min(4)];
                for (k, &(_, first, v1)) in list.iter().enumerate() {
                    let (r1, s1, rhs1) = tight_rows[first];
                    let c1 = s1 * v1;
                    for &(_, second, v2) in &list[k + 1..] {
                        let (r2, s2, rhs2) = tight_rows[second];
                        let c2 = s2 * v2;
                        if r1 == r2 {
                            continue;
                        }
                        // Need positive multiplier mult = -c1 / c2 > 0 so both <= inequalities combine validly
                        if c1 * c2 >= 0.0 {
                            continue;
                        }
                        let mult = -c1 / c2;
                        if !mult.is_finite() || mult < 1e-4 || mult > 1e4 {
                            continue;
                        }

                        // All entries are drained before MIR substitution.
                        let agg_buf = &mut work.coeff_buf;
                        agg_touched.clear();
                        let (cols1, vals1) = self.csr.row_slice(r1);
                        for (&k, &v) in cols1.iter().zip(vals1.iter()) {
                            let sv = s1 * v;
                            if sv.abs() > ZERO_TOL {
                                if agg_buf[k] == 0.0 {
                                    agg_touched.push(k);
                                }
                                agg_buf[k] += sv;
                            }
                        }
                        let (cols2, vals2) = self.csr.row_slice(r2);
                        for (&k, &v) in cols2.iter().zip(vals2.iter()) {
                            let sv = mult * s2 * v;
                            if sv.abs() > ZERO_TOL {
                                if agg_buf[k] == 0.0 {
                                    agg_touched.push(k);
                                }
                                agg_buf[k] += sv;
                            }
                        }

                        let mut agg_rhs = rhs1 + mult * rhs2;
                        row_work.clear();
                        let mut drop_ok = true;
                        for &k in &agg_touched {
                            let v = agg_buf[k];
                            agg_buf[k] = 0.0;
                            if v.abs() > ZERO_TOL {
                                row_work.push((k, v));
                            } else if v != 0.0 {
                                if v > 0.0 && problem.col_lower[k].is_finite() {
                                    agg_rhs -= v * problem.col_lower[k];
                                } else if v < 0.0 && problem.col_upper[k].is_finite() {
                                    agg_rhs -= v * problem.col_upper[k];
                                } else {
                                    drop_ok = false;
                                }
                            }
                        }

                        if drop_ok
                            && agg_rhs.is_finite()
                            && !row_work.is_empty()
                            && row_work.len() <= MAX_CUT_NNZ
                        {
                            if let Some(cut) =
                                self.separate_row(problem, solution, &row_work, agg_rhs, &mut work)
                            {
                                cuts.push(cut);
                            }
                        }

                        agg_tried += 1;
                        if agg_tried >= 128 || cuts.len() >= max_cuts * 3 {
                            break 'agg_outer;
                        }
                    }
                }
            }
        }

        cuts.sort_by(|a, b| {
            b.efficacy
                .partial_cmp(&a.efficacy)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        cuts.truncate(max_cuts);
        cuts
    }

    /// Separate Padberg-Van Roy-Wolsey Simple Generalized Flow Cover inequalities
    /// on single rows and short chained equality aggregations (e.g. lot-sizing).
    fn separate_flow_covers(
        &self,
        problem: &LpProblem,
        solution: &[f64],
        max_new: usize,
        cuts: &mut Vec<Cut>,
        coeff_buf: &mut [f64],
        touched: &mut Vec<usize>,
    ) {
        let n = problem.num_cols;
        let m = problem.num_rows;
        if !self.has_vub || max_new == 0 {
            return;
        }
        let start_len = cuts.len();
        let mut row_work: Vec<(usize, f64)> = Vec::with_capacity(64);

        // 1. Single original rows (both <= row_upper and >= row_lower)
        for i in 0..m {
            if cuts.len() - start_len >= max_new {
                break;
            }
            let (cols, vals) = self.csr.row_slice(i);
            if cols.len() < 2 || cols.len() > MAX_CUT_NNZ {
                continue;
            }
            // Quick filter: row must contain at least one continuous var with a VUB
            if !cols
                .iter()
                .any(|&j| !self.is_int[j] && self.vubs[j].is_some())
            {
                continue;
            }
            let mut act = 0.0;
            for (&j, &a) in cols.iter().zip(vals.iter()) {
                act += a * solution[j];
            }
            if problem.row_upper[i].is_finite()
                && (problem.row_upper[i] - act) <= 1e-2 * problem.row_upper[i].abs().max(1.0)
            {
                row_work.clear();
                for (&j, &a) in cols.iter().zip(vals.iter()) {
                    if a.abs() > ZERO_TOL {
                        row_work.push((j, a));
                    }
                }
                self.separate_flow_cover_row(
                    problem,
                    solution,
                    &row_work,
                    problem.row_upper[i],
                    cuts,
                    coeff_buf,
                    touched,
                );
                // Also test dicut cover for sum(-a_j x_j) >= -row_upper[i]
                for (_, a) in &mut row_work {
                    *a = -*a;
                }
                self.separate_dicut_cover_row(
                    problem,
                    solution,
                    &row_work,
                    -problem.row_upper[i],
                    cuts,
                    coeff_buf,
                    touched,
                );
            }
            if problem.row_lower[i].is_finite()
                && (act - problem.row_lower[i]) <= 1e-2 * problem.row_lower[i].abs().max(1.0)
            {
                row_work.clear();
                for (&j, &a) in cols.iter().zip(vals.iter()) {
                    if a.abs() > ZERO_TOL {
                        row_work.push((j, -a));
                    }
                }
                self.separate_flow_cover_row(
                    problem,
                    solution,
                    &row_work,
                    -problem.row_lower[i],
                    cuts,
                    coeff_buf,
                    touched,
                );
                // Also test dicut cover for sum(a_j x_j) >= row_lower[i]
                for (_, a) in &mut row_work {
                    *a = -*a;
                }
                self.separate_dicut_cover_row(
                    problem,
                    solution,
                    &row_work,
                    problem.row_lower[i],
                    cuts,
                    coeff_buf,
                    touched,
                );
            }
        }

        // 2. Equality-row chain & LP-flow-path aggregations:
        //    (a) Short inventory chains (lot-sizing: non-VUB continuous links, e.g. exp-1-500-5-5)
        //    (b) LP-flow-guided dicut paths from nonzero-RHS nodes (fixed-charge network flow, e.g. p200x1188c)
        if cuts.len() - start_len < max_new {
            let mut eq_rows: Vec<usize> = Vec::new();
            let mut nonzero_eq_rows: Vec<(usize, f64)> = Vec::new();
            for i in 0..m {
                if !self.chain_row(problem, i) {
                    continue;
                }
                let rhs = problem.row_upper[i];
                if rhs.abs() > 1e-6 {
                    nonzero_eq_rows.push((i, rhs));
                }
                let (cols, _) = self.csr.row_slice(i);
                if eq_rows.len() < 120
                    && cols.len() <= 16
                    && cols.iter().any(|&j| self.vubs[j].is_some())
                {
                    eq_rows.push(i);
                }
            }
            if eq_rows.is_empty() && nonzero_eq_rows.is_empty() {
                return;
            }
            let mut sum = RowSum::new(n);
            let mut used_rows: Vec<usize> = Vec::with_capacity(16);

            // (a) LP-flow-guided path aggregation from nonzero-RHS equality rows (network dicuts)
            nonzero_eq_rows.sort_by(|a, b| a.1.abs().total_cmp(&b.1.abs()));
            for &(start_row, raw_rhs) in nonzero_eq_rows.iter().take(64) {
                if cuts.len() - start_len >= max_new {
                    break;
                }
                let (cols0, _) = self.csr.row_slice(start_row);
                if !cols0
                    .iter()
                    .any(|&j| !self.is_int[j] && self.vubs[j].is_some())
                {
                    continue;
                }
                let init_sign = if raw_rhs > 0.0 { 1.0 } else { -1.0 };
                used_rows.clear();
                used_rows.push(start_row);
                sum.clear();
                sum.add(self.csr.row_slice(start_row), init_sign);
                let mut agg_rhs = init_sign * raw_rhs; // strictly > 0

                for _step in 0..12 {
                    // Pick the active positive-flow continuous arc in agg with largest flow
                    // whose opposite-sign neighbor equality row keeps agg_rhs > 0.
                    let mut best_next: Option<(usize, f64, f64)> = None; // (row, mult, score)
                    for (k, ck) in sum.terms() {
                        if ck <= ZERO_TOL || self.is_int[k] {
                            continue;
                        }
                        let lo_k = problem.col_lower[k];
                        let flow = if lo_k.is_finite() {
                            ck * (solution[k] - lo_k).max(0.0)
                        } else {
                            ck * solution[k].abs()
                        };
                        if flow <= 1e-6 {
                            continue;
                        }
                        for (r_nb, v_nb) in self.neighbors(problem, k) {
                            if used_rows.contains(&r_nb) {
                                continue;
                            }
                            let mult = -ck / v_nb;
                            if !mult.is_finite() || (mult.abs() - 1.0).abs() > 1e-6 {
                                continue;
                            }
                            let next_rhs = agg_rhs + mult * problem.row_upper[r_nb];
                            if next_rhs <= 1e-6 {
                                continue;
                            }
                            if best_next.is_none_or(|(_, _, s)| flow > s) {
                                best_next = Some((r_nb, mult, flow));
                            }
                        }
                    }
                    let Some((r_nb, mult, _)) = best_next else {
                        break;
                    };
                    used_rows.push(r_nb);
                    agg_rhs += mult * problem.row_upper[r_nb];
                    sum.add(self.csr.row_slice(r_nb), mult);
                    row_work.clear();
                    row_work.extend(sum.terms());
                    if row_work.len() > MAX_CUT_NNZ {
                        break;
                    }
                    if row_work.len() >= 2 {
                        self.separate_flow_cover_row(
                            problem, solution, &row_work, agg_rhs, cuts, coeff_buf, touched,
                        );
                        self.separate_dicut_cover_row(
                            problem, solution, &row_work, agg_rhs, cuts, coeff_buf, touched,
                        );
                    }
                    if cuts.len() - start_len >= max_new {
                        break;
                    }
                }
            }

            // (b) Short non-VUB inventory equality chains (lot-sizing, e.g. exp-1-500-5-5)
            for &start_row in &eq_rows {
                if cuts.len() - start_len >= max_new {
                    break;
                }
                used_rows.clear();
                used_rows.push(start_row);
                sum.clear();
                sum.add(self.csr.row_slice(start_row), 1.);
                let mut agg_rhs = problem.row_upper[start_row];

                for _step in 0..6 {
                    let mut next_add: Option<(usize, f64)> = None;
                    for (k, ck) in sum.terms() {
                        if ck.abs() <= ZERO_TOL || self.is_int[k] || self.vubs[k].is_some() {
                            continue;
                        }
                        for (r_nb, v_nb) in self.neighbors(problem, k) {
                            if used_rows.contains(&r_nb) || self.csr.row_slice(r_nb).0.len() > 16 {
                                continue;
                            }
                            let mult = -ck / v_nb;
                            if mult.is_finite() && (mult.abs() - 1.0).abs() < 1e-6 {
                                next_add = Some((r_nb, mult));
                                break;
                            }
                        }
                        if next_add.is_some() {
                            break;
                        }
                    }
                    let Some((r_nb, mult)) = next_add else {
                        break;
                    };
                    used_rows.push(r_nb);
                    agg_rhs += mult * problem.row_upper[r_nb];
                    sum.add(self.csr.row_slice(r_nb), mult);
                    row_work.clear();
                    row_work.extend(sum.terms());
                    if row_work.len() >= 2 && row_work.len() <= MAX_CUT_NNZ {
                        self.separate_flow_cover_row(
                            problem, solution, &row_work, agg_rhs, cuts, coeff_buf, touched,
                        );
                        self.separate_dicut_cover_row(
                            problem, solution, &row_work, agg_rhs, cuts, coeff_buf, touched,
                        );
                        for (_, v) in &mut row_work {
                            *v = -*v;
                        }
                        self.separate_flow_cover_row(
                            problem, solution, &row_work, -agg_rhs, cuts, coeff_buf, touched,
                        );
                        self.separate_dicut_cover_row(
                            problem, solution, &row_work, -agg_rhs, cuts, coeff_buf, touched,
                        );
                    }
                    if cuts.len() - start_len >= max_new {
                        break;
                    }
                }
            }
        }
    }

    // A path can use either sign of a multiplier. A narrow ranged row
    // still has distinct sides and cannot act as an equality.
    fn chain_row(&self, problem: &LpProblem, i: usize) -> bool {
        let lo = problem.row_lower[i];
        lo.is_finite()
            && lo == problem.row_upper[i]
            && (2..=96).contains(&self.csr.row_slice(i).0.len())
    }

    // Read only columns visited by bounded paths. The model already
    // stores the transpose of the cached row view.
    fn neighbors<'a>(
        &'a self,
        problem: &'a LpProblem,
        j: usize,
    ) -> impl Iterator<Item = (usize, f64)> + 'a {
        let (rows, values) = problem.a_matrix.col_slice(j);
        rows.iter()
            .copied()
            .zip(values.iter().copied())
            .filter(move |&(i, v)| v.abs() > ZERO_TOL && self.chain_row(problem, i))
            .take(4)
    }

    /// Separate a binary dicut / flow-demand set-cover cut from `sum a_j x_j >= rhs_in`.
    ///
    /// Upper-bounding every positive term via its binary VUB `a_j x_j <= U_j y_b + a_j offset_j`
    /// (or finite static upper bound) and every negative term via `a_j x_j <= a_j lo_j` yields
    /// `sum_{b in B} U_b y_b >= d_rem`. Dividing by `U_max = max_b U_b` and rounding up gives
    /// the valid binary cut `sum_{b in B} y_b >= ceil(d_rem / U_max)` (stored as `-sum y_b <= -k`).
    fn separate_dicut_cover_row(
        &self,
        problem: &LpProblem,
        solution: &[f64],
        row: &[(usize, f64)],
        rhs_in: f64,
        cuts: &mut Vec<Cut>,
        coeff_buf: &mut [f64],
        touched: &mut Vec<usize>,
    ) {
        if !rhs_in.is_finite() {
            return;
        }
        let mut d_rem = rhs_in;
        touched.clear();

        for &(j, a) in row {
            if a.abs() <= ZERO_TOL {
                continue;
            }
            if a > 0.0 {
                if !self.is_int[j] {
                    if let Some(vub) = self.vubs[j] {
                        let b = vub.bin_col;
                        if problem.col_lower[b].abs() <= 1e-9
                            && (problem.col_upper[b] - 1.0).abs() <= 1e-9
                            && vub.coeff > 1e-9
                            && vub.coeff.is_finite()
                            && vub.offset.is_finite()
                        {
                            d_rem -= a * vub.offset;
                            if coeff_buf[b] == 0.0 {
                                touched.push(b);
                            }
                            coeff_buf[b] += a * vub.coeff;
                            continue;
                        }
                    }
                    let hi = problem.col_upper[j];
                    if !hi.is_finite() {
                        for &b in touched.iter() {
                            coeff_buf[b] = 0.0;
                        }
                        return;
                    }
                    d_rem -= a * hi;
                } else if problem.col_lower[j].abs() <= 1e-9
                    && (problem.col_upper[j] - 1.0).abs() <= 1e-9
                {
                    if coeff_buf[j] == 0.0 {
                        touched.push(j);
                    }
                    coeff_buf[j] += a;
                } else {
                    let hi = problem.col_upper[j];
                    if !hi.is_finite() {
                        for &b in touched.iter() {
                            coeff_buf[b] = 0.0;
                        }
                        return;
                    }
                    d_rem -= a * hi;
                }
            } else {
                // a < 0: a * x_j <= a * col_lower[j]
                let lo = problem.col_lower[j];
                if !lo.is_finite() {
                    for &b in touched.iter() {
                        coeff_buf[b] = 0.0;
                    }
                    return;
                }
                d_rem -= a * lo;
            }
        }

        let mut u_max = 0.0_f64;
        let mut y_sum = 0.0_f64;
        let mut indices = Vec::with_capacity(touched.len());
        for &b in touched.iter() {
            let ub = coeff_buf[b];
            coeff_buf[b] = 0.0;
            if ub > 1e-9 && ub.is_finite() {
                u_max = u_max.max(ub);
                y_sum += solution[b].clamp(0.0, 1.0);
                indices.push(b);
            }
        }

        if d_rem <= 1e-6
            || !d_rem.is_finite()
            || u_max <= 1e-9
            || indices.is_empty()
            || indices.len() > MAX_CUT_NNZ
        {
            return;
        }
        let ratio = (d_rem - 1e-7 * d_rem.abs().max(1.0)) / u_max;
        if ratio <= 1e-6 || ratio > 1e9 {
            return;
        }
        let k = ratio.ceil();
        let viol = k - y_sum;
        if viol > 1e-3 {
            let norm = (indices.len() as f64).sqrt();
            let efficacy = viol / norm;
            if efficacy > 1e-3 {
                let n_idx = indices.len();
                cuts.push(Cut {
                    indices,
                    coefficients: vec![-1.0; n_idx],
                    rhs: -k + 1e-9 * (1.0 + k),
                    sense: CutSense::Le,
                    efficacy,
                    cut_type: CutType::Cover,
                    age: 0,
                });
            }
        }
    }

    /// Separate a single-node flow cover cut from `sum a_j x_j <= rhs_in`.
    ///
    /// For normalized `sum_{j in N+} f_j <= d + sum_{k in N-} g_k` with `0 <= f_j <= U_j y_j`
    /// (`y_j in {0, 1}`) and a minimal cover `C+` (`lambda = sum_{C+} U_j - d > 0`,
    /// `U_j > lambda` for all `j in C+`):
    ///
    /// `sum_{j in C+} f_j + sum_{j in C+} (U_j - lambda) (1 - y_j) <= d + sum_{k in L-} min(U_k, lambda) y_k + sum_{k in R-} g_k`.
    fn separate_flow_cover_row(
        &self,
        problem: &LpProblem,
        solution: &[f64],
        row: &[(usize, f64)],
        rhs_in: f64,
        cuts: &mut Vec<Cut>,
        coeff_buf: &mut [f64],
        touched: &mut Vec<usize>,
    ) {
        #[derive(Clone, Copy)]
        struct PosArc {
            col: usize,
            bin_col: usize,
            a: f64,
            lo: f64,
            u_cap: f64, // scaled capacity U_j > 0 for f_j = a * (x_j - lo) <= U_j * y_j
            f_val: f64, // current LP flow a * (x_j - lo)
            y_val: f64, // current LP binary value
        }
        #[derive(Clone, Copy)]
        struct NegArc {
            col: usize,
            a_pos: f64, // -a > 0, so g_k = a_pos * (x_k - lo) >= 0
            lo: f64,
            g_val: f64,
            vub_bin: Option<(usize, f64)>, // (bin_col, U_k) if g_k <= U_k * y_k
        }

        let mut d = rhs_in;
        let mut pos_arcs: Vec<PosArc> = Vec::new();
        let mut neg_arcs: Vec<NegArc> = Vec::new();

        for &(j, a) in row {
            if a.abs() <= ZERO_TOL {
                continue;
            }
            let lo = problem.col_lower[j];
            if !lo.is_finite() {
                // Require finite lower bound so shifted flow x' = x - lo >= 0
                return;
            }
            d -= a * lo;
            let x_shift = (solution[j] - lo).max(0.0);

            if a > 0.0 {
                if !self.is_int[j] {
                    if let Some(vub) = self.vubs[j] {
                        let b = vub.bin_col;
                        // Strict binary [0, 1] with x_j <= coeff * y_b + offset and offset <= lo
                        if problem.col_lower[b].abs() <= 1e-9
                            && (problem.col_upper[b] - 1.0).abs() <= 1e-9
                            && vub.offset <= lo + 1e-9
                        {
                            let u_cap = a * vub.coeff;
                            if u_cap > 1e-6 && u_cap.is_finite() {
                                pos_arcs.push(PosArc {
                                    col: j,
                                    bin_col: b,
                                    a,
                                    lo,
                                    u_cap,
                                    f_val: a * x_shift,
                                    y_val: solution[b].clamp(0.0, 1.0),
                                });
                            }
                        }
                    }
                    // Positive continuous terms without a VUB have a * x' >= 0,
                    // so dropping them from LHS of <= d is a valid relaxation!
                } else if problem.col_lower[j].abs() <= 1e-9
                    && (problem.col_upper[j] - 1.0).abs() <= 1e-9
                {
                    // Pure binary variable acts as its own flow with U_j = a
                    pos_arcs.push(PosArc {
                        col: j,
                        bin_col: j,
                        a,
                        lo: 0.0,
                        u_cap: a,
                        f_val: a * solution[j].clamp(0.0, 1.0),
                        y_val: solution[j].clamp(0.0, 1.0),
                    });
                }
            } else {
                // a < 0: moves to RHS as +(-a) * (x_j - lo) >= 0
                let a_pos = -a;
                let g_val = a_pos * x_shift;
                let mut vub_bin = None;
                if !self.is_int[j] {
                    if let Some(vub) = self.vubs[j] {
                        let b = vub.bin_col;
                        if problem.col_lower[b].abs() <= 1e-9
                            && (problem.col_upper[b] - 1.0).abs() <= 1e-9
                            && vub.offset <= lo + 1e-9
                        {
                            vub_bin = Some((b, a_pos * vub.coeff));
                        }
                    }
                }
                neg_arcs.push(NegArc {
                    col: j,
                    a_pos,
                    lo,
                    g_val,
                    vub_bin,
                });
            }
        }

        if d <= 1e-6 || !d.is_finite() || pos_arcs.is_empty() {
            return;
        }

        // Helper closure to build, validate, and push a flow cover cut for a minimal cover `cover`.
        let mut emit_cover = |cover: &[PosArc], lambda: f64| {
            if cover.is_empty() || lambda <= 1e-6 {
                return;
            }
            // Verify strict minimality (U_j > lambda) and distinct binary variables inside cover
            for (i, arc) in cover.iter().enumerate() {
                if arc.u_cap <= lambda + 1e-7 {
                    return;
                }
                for other in &cover[..i] {
                    if other.bin_col == arc.bin_col {
                        return;
                    }
                }
            }

            // Compute exact LP violation before constructing cut
            let mut lhs_val = 0.0;
            for arc in cover {
                lhs_val += arc.f_val + (arc.u_cap - lambda) * (1.0 - arc.y_val);
            }
            let mut rhs_val = d;
            for na in &neg_arcs {
                let use_l_minus = if let Some((b, u_k)) = na.vub_bin {
                    let in_cover = cover.iter().any(|c| c.bin_col == b);
                    !in_cover && u_k.min(lambda) * solution[b].clamp(0.0, 1.0) < na.g_val - 1e-6
                } else {
                    false
                };
                if use_l_minus {
                    let (b, u_k) = na.vub_bin.unwrap();
                    rhs_val += u_k.min(lambda) * solution[b].clamp(0.0, 1.0);
                } else {
                    rhs_val += na.g_val;
                }
            }
            if lhs_val - rhs_val <= 1e-4 {
                return;
            }

            // Assemble cut in original x coordinates:
            //   sum_{C+} a_j x_j - sum_{C+} (U_j - lambda) y_j - sum_{L-} min(U_k, lambda) y_k - sum_{R-} a_pos_k x_k
            //   <= d - sum_{C+} (U_j - lambda) + sum_{C+} a_j lo_j - sum_{R-} a_pos_k lo_k
            touched.clear();
            let mut cut_rhs = d;
            let add_coeff = |col: usize, val: f64, cb: &mut [f64], t: &mut Vec<usize>| {
                if val.abs() > ZERO_TOL {
                    if cb[col] == 0.0 {
                        t.push(col);
                    }
                    cb[col] += val;
                }
            };

            for arc in cover {
                let coeff_y = arc.u_cap - lambda;
                add_coeff(arc.col, arc.a, coeff_buf, touched);
                add_coeff(arc.bin_col, -coeff_y, coeff_buf, touched);
                cut_rhs += arc.a * arc.lo - coeff_y;
            }
            for na in &neg_arcs {
                let use_l_minus = if let Some((b, u_k)) = na.vub_bin {
                    let in_cover = cover.iter().any(|c| c.bin_col == b);
                    !in_cover && u_k.min(lambda) * solution[b].clamp(0.0, 1.0) < na.g_val - 1e-6
                } else {
                    false
                };
                if use_l_minus {
                    let (b, u_k) = na.vub_bin.unwrap();
                    add_coeff(b, -u_k.min(lambda), coeff_buf, touched);
                } else {
                    add_coeff(na.col, -na.a_pos, coeff_buf, touched);
                    cut_rhs -= na.a_pos * na.lo;
                }
            }

            let mut indices = Vec::with_capacity(touched.len());
            let mut coeffs = Vec::with_capacity(touched.len());
            let mut max_abs = 0.0_f64;
            let mut min_abs = f64::INFINITY;
            let mut ok = cut_rhs.is_finite();
            for &j in touched.iter() {
                let c = coeff_buf[j];
                coeff_buf[j] = 0.0;
                if !c.is_finite() {
                    ok = false;
                    continue;
                }
                if c.abs() > 1e-10 {
                    indices.push(j);
                    coeffs.push(c);
                    max_abs = max_abs.max(c.abs());
                    min_abs = min_abs.min(c.abs());
                } else if c != 0.0 {
                    if c > 0.0 && problem.col_lower[j].is_finite() {
                        cut_rhs -= c * problem.col_lower[j];
                    } else if c < 0.0 && problem.col_upper[j].is_finite() {
                        cut_rhs -= c * problem.col_upper[j];
                    } else {
                        ok = false;
                    }
                }
            }
            if !ok
                || indices.is_empty()
                || indices.len() > MAX_CUT_NNZ
                || max_abs < 1e-9
                || max_abs / min_abs > MAX_DYN_RANGE
            {
                return;
            }
            let inv_scale = 1.0 / max_abs;
            let mut norm_sq = 0.0;
            let mut activity = 0.0;
            for (k, c) in coeffs.iter_mut().enumerate() {
                *c *= inv_scale;
                norm_sq += *c * *c;
                activity += *c * solution[indices[k]];
            }
            cut_rhs = cut_rhs * inv_scale + 1e-9 * (1.0 + (cut_rhs * inv_scale).abs());
            let viol = activity - cut_rhs;
            let norm = norm_sq.sqrt();
            if viol > 1e-4 && norm > 1e-12 {
                let efficacy = viol / norm;
                if efficacy > 1e-3 {
                    cuts.push(Cut {
                        indices,
                        coefficients: coeffs,
                        rhs: cut_rhs,
                        sense: CutSense::Le,
                        efficacy,
                        cut_type: CutType::Cover,
                        age: 0,
                    });
                }
            }
        };

        // Strategy A: Single-arc minimal covers (U_j > d), sorted by strongest violation first:
        // Captures huge fixed-charge big-M gaps (e.g. p200x1188c, exp-1-500-5-5: x_j <= d * y_j + sum_out x_k)
        pos_arcs.sort_by(|a, b| {
            let va = a.f_val - d * a.y_val;
            let vb = b.f_val - d * b.y_val;
            vb.total_cmp(&va)
        });
        let mut single_emitted = 0usize;
        for &arc in &pos_arcs {
            if arc.u_cap > d + 1e-6 && arc.f_val > d * arc.y_val + 1e-4 {
                emit_cover(&[arc], arc.u_cap - d);
                single_emitted += 1;
                if single_emitted >= 8 {
                    break;
                }
            }
        }

        // Strategy B: Greedy multi-arc minimal cover (sorted by highest flow utilization f_j / U_j)
        pos_arcs.sort_by(|a, b| {
            let ra = a.f_val / a.u_cap.max(1e-9);
            let rb = b.f_val / b.u_cap.max(1e-9);
            rb.total_cmp(&ra)
        });
        let mut cover: Vec<PosArc> = Vec::new();
        let mut sum_u = 0.0;
        for arc in &pos_arcs {
            if arc.f_val <= 1e-7 {
                continue;
            }
            if cover.iter().any(|c| c.bin_col == arc.bin_col) {
                continue;
            }
            cover.push(*arc);
            sum_u += arc.u_cap;
            if sum_u > d + 1e-6 {
                break;
            }
        }
        if sum_u > d + 1e-6 && cover.len() >= 2 {
            // Prune redundant elements so cover is strictly minimal (every U_j > lambda)
            loop {
                let lambda = sum_u - d;
                if let Some(pos) = cover.iter().position(|c| c.u_cap <= lambda + 1e-7) {
                    sum_u -= cover[pos].u_cap;
                    cover.remove(pos);
                } else {
                    break;
                }
            }
            if sum_u > d + 1e-6 && cover.len() >= 2 {
                emit_cover(&cover, sum_u - d);
            }
        }
    }

    /// Separate a valid GMI/c-MIR cut from any row-multiplier vector `y` (e.g. simplex
    /// tableau row `y = B^{-T} e_k` on `model`, which may include previously added cuts).
    /// Tries both `+y` and `-y` directions whenever all active row bounds are finite.
    pub fn separate_from_multiplier(
        &self,
        model: &LpProblem,
        solution: &[f64],
        y: &[f64],
    ) -> Option<Cut> {
        let m = model.num_rows;
        let n = model.num_cols;
        if y.len() != m || n != self.is_int.len() {
            return None;
        }
        // A signed tableau combination can have one-sided rows in
        // opposing orientations. Keep their slack distances explicitly
        // when neither global sign gives finite aggregate bounds.
        let feasible_side = |sign: f64| {
            y.iter().enumerate().all(|(i, &price)| {
                price.abs() < 1e-12
                    || if price * sign > 0. {
                        model.row_upper[i].is_finite()
                    } else {
                        model.row_lower[i].is_finite()
                    }
            })
        };
        if !feasible_side(1.) && !feasible_side(-1.) {
            return crate::tableau::sparse(model, &self.csr, solution, y)
                .or_else(|| self.gmi_from_multiplier(model, solution, y));
        }
        let mut best: Option<Cut> = None;
        let mut work = MirWork::new(n);
        let mut agg_nz = Vec::with_capacity(128);

        for sign in [1.0_f64, -1.0_f64] {
            let mut rhs = 0.0_f64;
            let mut valid = true;
            for i in 0..m {
                let yi = sign * y[i];
                if yi.abs() < 1e-12 {
                    continue;
                }
                if yi > 0.0 {
                    let ub = model.row_upper[i];
                    if !ub.is_finite() {
                        valid = false;
                        break;
                    }
                    rhs += yi * ub;
                } else {
                    let lb = model.row_lower[i];
                    if !lb.is_finite() {
                        valid = false;
                        break;
                    }
                    rhs += yi * lb;
                }
            }
            if !valid || !rhs.is_finite() {
                continue;
            }

            // Compute agg = (sign * y)^T A using model.a_matrix (CSC)
            agg_nz.clear();
            let mut drop_ok = true;
            for j in 0..n {
                let mut sum = 0.0;
                for p in model.a_matrix.col_ptrs[j]..model.a_matrix.col_ptrs[j + 1] {
                    let i = model.a_matrix.row_indices[p];
                    let yi = sign * y[i];
                    if yi.abs() >= 1e-12 {
                        sum += yi * model.a_matrix.values[p];
                    }
                }
                if sum.abs() > ZERO_TOL {
                    if !sum.is_finite() || agg_nz.len() == MAX_CUT_NNZ * 4 {
                        // Each CSC column is final. Neither sign can fit.
                        return None;
                    }
                    agg_nz.push((j, sum));
                } else if sum != 0.0 {
                    // Conservatively relax dropped tiny residual using finite variable bound
                    if sum > 0.0 && model.col_lower[j].is_finite() {
                        rhs -= sum * model.col_lower[j];
                    } else if sum < 0.0 && model.col_upper[j].is_finite() {
                        rhs -= sum * model.col_upper[j];
                    } else {
                        drop_ok = false;
                        break;
                    }
                }
            }

            if !drop_ok || !rhs.is_finite() || agg_nz.is_empty() || agg_nz.len() > MAX_CUT_NNZ * 4 {
                continue;
            }

            if let Some(cut) = self.separate_row(model, solution, &agg_nz, rhs, &mut work) {
                if best
                    .as_ref()
                    .is_none_or(|prev| cut.efficacy > prev.efficacy)
                {
                    best = Some(cut);
                }
            }
        }

        best.or_else(|| self.gmi_from_multiplier(model, solution, y))
    }

    /// Apply bound & VUB substitution + MIR rounding to a single base inequality `sum a_j x_j <= rhs`.
    fn separate_row(
        &self,
        problem: &LpProblem,
        solution: &[f64],
        row: &[(usize, f64)],
        rhs_in: f64,
        work: &mut MirWork,
    ) -> Option<Cut> {
        // Bound substitution expresses the row in shifted integers and
        // nonnegative continuous slacks. Retain capacity across rows.
        let MirWork {
            coeff_buf,
            touched,
            cont_neg,
            int_terms,
            deltas,
        } = work;
        touched.clear();
        cont_neg.clear();
        int_terms.clear();
        deltas.clear();
        let mut rhs = rhs_in;

        for &(j, a) in row {
            if a.abs() < ZERO_TOL {
                continue;
            }
            if self.is_int[j] {
                if coeff_buf[j] == 0.0 {
                    touched.push(j);
                }
                coeff_buf[j] += a;
            } else {
                let xj = solution[j];
                let lo = problem.col_lower[j];
                let hi = problem.col_upper[j];

                if a > 0.0 {
                    // Want to minimize positive slack contribution: substitute x_j >= lower bound (or VLB)
                    let mut used_vlb = false;
                    if let Some(vlb) = self.vlbs[j] {
                        let lb_val = vlb.coeff * solution[vlb.bin_col] + vlb.offset;
                        let dist_vlb = (xj - lb_val).max(0.0);
                        let dist_lo = if lo.is_finite() {
                            (xj - lo).max(0.0)
                        } else {
                            f64::INFINITY
                        };
                        if dist_vlb < dist_lo - 1e-7 {
                            // x_j = M y + d + s, s >= 0 => a * x_j = a*M*y + a*d + a*s >= a*M*y + a*d
                            // Dropping +a*s >= 0 is a valid relaxation!
                            if coeff_buf[vlb.bin_col] == 0.0 {
                                touched.push(vlb.bin_col);
                            }
                            coeff_buf[vlb.bin_col] += a * vlb.coeff;
                            rhs -= a * vlb.offset;
                            used_vlb = true;
                        }
                    }
                    if !used_vlb {
                        if lo.is_finite() {
                            // x_j = lo + s, s >= 0 => drop +a*s >= 0
                            rhs -= a * lo;
                        } else if hi.is_finite() {
                            // x_j = hi - s, s >= 0 => a*hi - a*s <= rhs => -a*s in negative continuous part
                            rhs -= a * hi;
                            cont_neg.push(ContSub::Upper {
                                col: j,
                                hi,
                                coeff: -a,
                            });
                        } else {
                            // Free continuous variable with positive coeff -> cannot bound
                            for &k in touched.iter() {
                                coeff_buf[k] = 0.0;
                            }
                            return None;
                        }
                    }
                } else {
                    // a < 0.0: substitute x_j <= upper bound (prefer VUB when closer than simple bound!)
                    let mut chosen = 0u8; // 1=VUB, 2=hi, 3=lo
                    let mut best_slack = f64::INFINITY;

                    if let Some(vub) = self.vubs[j] {
                        let ub_val = vub.coeff * solution[vub.bin_col] + vub.offset;
                        let s = (ub_val - xj).max(0.0);
                        if s < best_slack {
                            best_slack = s;
                            chosen = 1;
                        }
                    }
                    if hi.is_finite() {
                        let s = (hi - xj).max(0.0);
                        if s < best_slack - 1e-7 {
                            best_slack = s;
                            chosen = 2;
                        }
                    }
                    if lo.is_finite() {
                        let s = (xj - lo).max(0.0);
                        if s < best_slack - 1e-7 {
                            chosen = 3;
                        }
                    }

                    match chosen {
                        1 => {
                            let vub = self.vubs[j].unwrap();
                            // x_j = M y + d - s, s >= 0 => a * x_j = a*M*y + a*d + (-a)*s
                            // Wait: a < 0 => -a > 0! Dropping (-a)*s >= 0 is a VALID RELAXATION!
                            // (Check: x_j <= M y + d and a < 0 => a*x_j >= a*(M y + d), so replacing a*x_j by a*(M y + d) relaxes LHS!)
                            if coeff_buf[vub.bin_col] == 0.0 {
                                touched.push(vub.bin_col);
                            }
                            coeff_buf[vub.bin_col] += a * vub.coeff;
                            rhs -= a * vub.offset;
                        }
                        2 => {
                            // x_j <= hi and a < 0 => a * x_j >= a * hi (relax by dropping (-a)*(hi - x_j) >= 0)
                            rhs -= a * hi;
                        }
                        3 => {
                            // x_j = lo + s, s >= 0 => a*lo + a*s (a < 0 goes into s^-)
                            rhs -= a * lo;
                            cont_neg.push(ContSub::Lower {
                                col: j,
                                lo,
                                coeff: a,
                            });
                        }
                        _ => {
                            // Try VLB if continuous var is otherwise unbounded
                            if let Some(vlb) = self.vlbs[j] {
                                if coeff_buf[vlb.bin_col] == 0.0 {
                                    touched.push(vlb.bin_col);
                                }
                                coeff_buf[vlb.bin_col] += a * vlb.coeff;
                                rhs -= a * vlb.offset;
                                cont_neg.push(ContSub::VlbSlack {
                                    col: j,
                                    vlb,
                                    coeff: a,
                                });
                            } else {
                                for &k in touched.iter() {
                                    coeff_buf[k] = 0.0;
                                }
                                return None;
                            }
                        }
                    }
                }
            }
        }

        // Collect integer terms and clean coeff_buf
        let mut all_int_bounded = true;
        for &j in touched.iter() {
            let a = coeff_buf[j];
            coeff_buf[j] = 0.0;
            if a.abs() < ZERO_TOL {
                continue;
            }
            // MIR requires a nonnegative *integer* after the shift.
            // Original LP bounds may be fractional even for integer columns.
            let lo = problem.col_lower[j].ceil();
            let hi = problem.col_upper[j].floor();
            if lo > hi {
                all_int_bounded = false;
                continue;
            }
            let xj = solution[j];
            let use_upper = hi.is_finite() && (!lo.is_finite() || (hi - xj) < (xj - lo) - 1e-9);
            if use_upper {
                // x'_j = hi - x_j >= 0 => a * x_j = a*hi - a*x'_j
                rhs -= a * hi;
                int_terms.push((j, -a, true, hi));
            } else if lo.is_finite() {
                // x'_j = x_j - lo >= 0 => a * x_j = a*lo + a*x'_j
                rhs -= a * lo;
                int_terms.push((j, a, false, lo));
            } else {
                all_int_bounded = false;
            }
        }

        if !all_int_bounded || int_terms.is_empty() || !rhs.is_finite() {
            return None;
        }

        // Value of negative continuous term s^- = sum (-coeff) * s_k >= 0 at current LP solution
        let mut s_minus_val = 0.0;
        for sub in cont_neg.iter() {
            let s_val = match *sub {
                ContSub::Lower { col, lo, .. } => (solution[col] - lo).max(0.0),
                ContSub::Upper { col, hi, .. } => (hi - solution[col]).max(0.0),
                ContSub::VlbSlack { col, vlb, .. } => {
                    (solution[col] - (vlb.coeff * solution[vlb.bin_col] + vlb.offset)).max(0.0)
                }
            };
            let neg_c = match *sub {
                ContSub::Lower { coeff, .. }
                | ContSub::Upper { coeff, .. }
                | ContSub::VlbSlack { coeff, .. } => -coeff,
            };
            s_minus_val += neg_c * s_val;
        }

        // Candidate scaling divisors delta > 0: unique |a_j| of fractional integer variables + 1.0
        deltas.push(1.0);
        for &(j, a, _, _) in int_terms.iter() {
            let f = (solution[j] - solution[j].round()).abs();
            if f > 1e-4 && a.abs() > 1e-6 && a.abs() < 1e8 {
                let d = a.abs();
                if deltas
                    .iter()
                    .all(|&prev| (prev - d).abs() > 1e-6 * d.max(1.0))
                {
                    deltas.push(d);
                    if deltas.len() >= 6 {
                        break;
                    }
                }
            }
        }

        let mut best_cut: Option<Cut> = None;

        for &delta in deltas.iter() {
            let b_scaled = rhs / delta;
            let b_floor = b_scaled.floor();
            let f0 = b_scaled - b_floor;
            if f0 < F0_MIN || f0 > 1.0 - F0_MIN {
                continue;
            }
            let one_minus_f0 = 1.0 - f0;

            // Quick violation check in shifted coordinates before un-substituting
            let mut lhs_val = 0.0;
            for &(j, a, comp, bound) in int_terms.iter() {
                let x_prime = if comp {
                    (bound - solution[j]).max(0.0)
                } else {
                    (solution[j] - bound).max(0.0)
                };
                let a_s = a / delta;
                let pi = mir_fn(a_s, f0, one_minus_f0);
                lhs_val += pi * x_prime;
            }
            let cont_mult = 1.0 / (delta * one_minus_f0);
            lhs_val -= cont_mult * s_minus_val;
            let raw_viol = lhs_val - b_floor;
            if raw_viol <= 1e-4 {
                continue;
            }

            // Un-substitute into original x coordinates using coeff_buf
            touched.clear();
            let mut cut_rhs = b_floor;

            for &(j, a, comp, bound) in int_terms.iter() {
                let pi = mir_fn(a / delta, f0, one_minus_f0);
                if pi.abs() < ZERO_TOL {
                    continue;
                }
                if comp {
                    // pi * (hi - x_j) = pi*hi - pi*x_j
                    cut_rhs -= pi * bound;
                    if coeff_buf[j] == 0.0 {
                        touched.push(j);
                    }
                    coeff_buf[j] -= pi;
                } else {
                    // pi * (x_j - lo) = pi*x_j - pi*lo
                    cut_rhs += pi * bound;
                    if coeff_buf[j] == 0.0 {
                        touched.push(j);
                    }
                    coeff_buf[j] += pi;
                }
            }

            for sub in cont_neg.iter() {
                // -cont_mult * (-coeff) * s = (cont_mult * coeff) * s  (note coeff < 0)
                match *sub {
                    ContSub::Lower { col, lo, coeff } => {
                        let c = cont_mult * coeff; // < 0, multiplies (x - lo)
                        if coeff_buf[col] == 0.0 {
                            touched.push(col);
                        }
                        coeff_buf[col] += c;
                        cut_rhs += c * lo;
                    }
                    ContSub::Upper { col, hi, coeff } => {
                        let c = cont_mult * coeff; // < 0, multiplies (hi - x) => -c * x + c * hi
                        if coeff_buf[col] == 0.0 {
                            touched.push(col);
                        }
                        coeff_buf[col] -= c;
                        cut_rhs -= c * hi;
                    }
                    ContSub::VlbSlack { col, vlb, coeff } => {
                        let c = cont_mult * coeff; // < 0, multiplies (x - M y - d)
                        if coeff_buf[col] == 0.0 {
                            touched.push(col);
                        }
                        coeff_buf[col] += c;
                        if coeff_buf[vub_col(&vlb)] == 0.0 {
                            touched.push(vub_col(&vlb));
                        }
                        coeff_buf[vub_col(&vlb)] -= c * vlb.coeff;
                        cut_rhs += c * vlb.offset;
                    }
                }
            }

            // Collect nonzeros, clean coeff_buf, check dynamic range & soundness
            let mut indices = Vec::with_capacity(touched.len());
            let mut coeffs = Vec::with_capacity(touched.len());
            let mut max_abs = 0.0_f64;
            let mut min_abs = f64::INFINITY;
            let mut finite_ok = cut_rhs.is_finite();

            for &j in touched.iter() {
                let c = coeff_buf[j];
                coeff_buf[j] = 0.0;
                if !c.is_finite() {
                    finite_ok = false;
                    continue;
                }
                if c.abs() > 1e-10 {
                    indices.push(j);
                    coeffs.push(c);
                    max_abs = max_abs.max(c.abs());
                    min_abs = min_abs.min(c.abs());
                } else if c != 0.0 {
                    // Conservatively relax tiny dropped coefficient using finite bound
                    if c > 0.0 && problem.col_lower[j].is_finite() {
                        cut_rhs -= c * problem.col_lower[j];
                    } else if c < 0.0 && problem.col_upper[j].is_finite() {
                        cut_rhs -= c * problem.col_upper[j];
                    } else {
                        finite_ok = false;
                    }
                }
            }

            if !finite_ok
                || indices.is_empty()
                || indices.len() > MAX_CUT_NNZ
                || max_abs < 1e-9
                || max_abs / min_abs > MAX_DYN_RANGE
            {
                continue;
            }

            // Normalize so max |coeff| == 1.0 and relax RHS outward by 1e-9 for safety
            let inv_scale = 1.0 / max_abs;
            let mut norm_sq = 0.0;
            let mut activity = 0.0;
            for (k, c) in coeffs.iter_mut().enumerate() {
                *c *= inv_scale;
                norm_sq += *c * *c;
                activity += *c * solution[indices[k]];
            }
            cut_rhs = cut_rhs * inv_scale + 1e-9 * (1.0 + (cut_rhs * inv_scale).abs());

            let viol = activity - cut_rhs;
            let norm = norm_sq.sqrt();
            if viol <= 1e-4 || norm < 1e-12 {
                continue;
            }
            let efficacy = viol / norm;
            if efficacy <= 1e-3 {
                continue;
            }

            if best_cut
                .as_ref()
                .is_none_or(|prev| efficacy > prev.efficacy)
            {
                best_cut = Some(Cut {
                    indices,
                    coefficients: coeffs,
                    rhs: cut_rhs,
                    sense: CutSense::Le,
                    efficacy,
                    cut_type: CutType::MIR,
                    age: 0,
                });
            }
        }

        best_cut
    }
}

#[inline]
fn vub_col(vlb: &Vlb) -> usize {
    vlb.bin_col
}

/// Exact MIR function: `floor(a) + max(0, frac(a) - f0) / (1 - f0)`.
#[inline]
fn mir_fn(a: f64, f0: f64, one_minus_f0: f64) -> f64 {
    let fl = a.floor();
    let frac = a - fl;
    if frac > f0 {
        fl + (frac - f0) / one_minus_f0
    } else {
        fl
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use xepa_core::lp::ObjSense;
    use xepa_core::sparse::CscMatrix;

    #[test]
    fn fractional_integer_bounds_do_not_shift_the_integer_lattice() {
        let mps = "NAME  intervals\nROWS\n N obj\n L cap\nCOLUMNS\n x cap 1\n y cap 1\nRHS\n rhs cap 1.25\nBOUNDS\n LO b x 0.5\n UP b x 4\nENDATA\n";
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(mps).unwrap());
        p.integrality[0] = Integrality::Integer;
        for sign in [1., -1.] {
            p.a_matrix.values[0] = sign;
            (p.col_lower[0], p.col_upper[0]) = if sign > 0. { (0.5, 4.) } else { (-4., -0.5) };
            let sep = CmirSeparator::new(&p);
            let x = [1.25 * sign, 0.];
            let cuts = sep.separate(&p, &x, 4);
            assert!(!cuts.is_empty());
            for c in cuts {
                assert!(c.evaluate(&x) > c.rhs);
                assert!(c.evaluate(&[sign, 0.]) <= c.rhs + 1e-9, "{c:?}");
            }
        }
    }

    #[test]
    fn chains_reject_narrow_ranges_and_limit_neighbors() {
        let mut p = LpProblem::from_parsed_mps(&xepa_core::mps::parse_mps_str(
            "NAME  rows\nROWS\n N obj\n E a\n E b\n E c\n E d\n E e\n E f\nCOLUMNS\n x a 1 b 1\n x c 1 d 1\n x e 1 f 1\n y a 1 b 1\n y c 1 d 1\n y e 1 f 1\nRHS\n rhs a 1\nENDATA\n",
        ).unwrap());
        p.row_lower[0] -= 5e-10;
        let sep = CmirSeparator::new(&p);
        assert!(!sep.chain_row(&p, 0));
        assert_eq!(
            sep.neighbors(&p, 0).collect::<Vec<_>>(),
            [(1, 1.), (2, 1.), (3, 1.), (4, 1.)]
        );
    }

    #[test]
    fn cmir_separates_fixed_charge_vub_and_preserves_all_integer_points() {
        // Fixed-charge model:
        //   x0 + x1 >= 3.5   (demand)
        //   x0 <= 3 * y0     (VUB)
        //   x1 <= 3 * y1     (VUB)
        //   y0, y1 in {0,1}, 0 <= x0, x1 <= 3
        // Fractional LP: y0 = 1, y1 = 1/6, x0 = 3, x1 = 0.5 => y0 + y1 = 1.167,
        // whereas every integer solution requires y0 + y1 >= 2!
        let a = CscMatrix::from_coo(
            &[0, 0, 1, 1, 2, 2],
            &[0, 1, 0, 2, 1, 3],
            &[1.0, 1.0, 1.0, -3.0, 1.0, -3.0],
            3,
            4,
        );
        let lp = LpProblem {
            name: "vub_test".into(),
            num_rows: 3,
            num_cols: 4,
            a_matrix: a,
            cost: vec![0.0, 0.0, 1.0, 1.0],
            col_lower: vec![0.0, 0.0, 0.0, 0.0],
            col_upper: vec![3.0, 3.0, 1.0, 1.0],
            row_lower: vec![3.5, f64::NEG_INFINITY, f64::NEG_INFINITY],
            row_upper: vec![f64::INFINITY, 0.0, 0.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "y0".into(), "y1".into()],
            row_names: vec!["dem".into(), "vub0".into(), "vub1".into()],
            integrality: vec![
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Binary,
                Integrality::Binary,
            ],
        };
        let sep = CmirSeparator::new(&lp);
        let lp_sol = vec![3.0, 0.5, 1.0, 0.5 / 3.0];
        let cuts = sep.separate(&lp, &lp_sol, 10);
        assert!(
            !cuts.is_empty(),
            "expected c-MIR VUB cut on fixed-charge demand"
        );
        // Every feasible integer solution (y0=1, y1=1, x0+x1>=3.5) must satisfy every cut
        for &(x0, x1, y0, y1) in &[
            (3.0, 0.5, 1.0, 1.0),
            (0.5, 3.0, 1.0, 1.0),
            (2.0, 2.0, 1.0, 1.0),
            (3.0, 3.0, 1.0, 1.0),
        ] {
            let pt = [x0, x1, y0, y1];
            for c in &cuts {
                assert!(
                    c.evaluate(&pt) <= c.rhs + 1e-7,
                    "cut violated valid integer point {pt:?}: lhs={} rhs={}",
                    c.evaluate(&pt),
                    c.rhs
                );
            }
        }
    }

    #[test]
    fn cmir_separates_general_mixed_integer_row() {
        // 2*x0 + 2*x1 + s >= 3  (x0, x1 in {0,1}, s >= 0)
        // LP: x0 = 1, x1 = 0.5, s = 0
        // MIR with delta = 2: x0 + x1 + 0.5*s >= 1.5 => x0 + x1 + s >= 2!
        let a = CscMatrix::from_coo(&[0, 0, 0], &[0, 1, 2], &[2.0, 2.0, 1.0], 1, 3);
        let lp = LpProblem {
            name: "mir_test".into(),
            num_rows: 1,
            num_cols: 3,
            a_matrix: a,
            cost: vec![1.0, 1.0, 10.0],
            col_lower: vec![0.0, 0.0, 0.0],
            col_upper: vec![1.0, 1.0, 10.0],
            row_lower: vec![3.0],
            row_upper: vec![f64::INFINITY],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec!["x0".into(), "x1".into(), "s".into()],
            row_names: vec!["r0".into()],
            integrality: vec![
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Continuous,
            ],
        };
        let sep = CmirSeparator::new(&lp);
        let cuts = sep.separate(&lp, &[1.0, 0.5, 0.0], 10);
        assert!(!cuts.is_empty(), "expected MIR cut");
        // Check all valid integer points
        for x0 in 0..=1 {
            for x1 in 0..=1 {
                let s_min = (3.0 - 2.0 * (x0 + x1) as f64).max(0.0);
                let pt = [x0 as f64, x1 as f64, s_min];
                for c in &cuts {
                    assert!(
                        c.evaluate(&pt) <= c.rhs + 1e-7,
                        "cut violated {pt:?}: lhs={} rhs={}",
                        c.evaluate(&pt),
                        c.rhs
                    );
                }
            }
        }
    }

    #[test]
    fn flow_cover_separates_big_m_network_and_preserves_all_integer_points() {
        // Single-node fixed-charge flow conservation:
        //   x0 + x1 - x2 <= 75
        //   x0 <= 500 * y0, x1 <= 60 * y1, x2 <= 500 * y2
        //   y0, y1, y2 in {0, 1}, x0, x1, x2 >= 0
        // Fractional LP point: x0 = 75, y0 = 75/500 = 0.15, x1 = 0, y1 = 0, x2 = 0, y2 = 0
        // Single-arc flow cover on x0: x0 - 75*y0 - x2 <= 0 (violated by 75 - 11.25 = 63.75!).
        let a = CscMatrix::from_coo(
            &[0, 0, 0, 1, 1, 2, 2, 3, 3],
            &[0, 1, 2, 0, 3, 1, 4, 2, 5],
            &[1.0, 1.0, -1.0, 1.0, -500.0, 1.0, -60.0, 1.0, -500.0],
            4,
            6,
        );
        let lp = LpProblem {
            name: "flow_cover_test".into(),
            num_rows: 4,
            num_cols: 6,
            a_matrix: a,
            cost: vec![0.0, 0.0, 0.0, 100.0, 50.0, 10.0],
            col_lower: vec![0.0; 6],
            col_upper: vec![500.0, 60.0, 500.0, 1.0, 1.0, 1.0],
            row_lower: vec![f64::NEG_INFINITY; 4],
            row_upper: vec![75.0, 0.0, 0.0, 0.0],
            offset: 0.0,
            sense: ObjSense::Minimize,
            col_names: vec![
                "x0".into(),
                "x1".into(),
                "x2".into(),
                "y0".into(),
                "y1".into(),
                "y2".into(),
            ],
            row_names: vec!["cap".into(), "v0".into(), "v1".into(), "v2".into()],
            integrality: vec![
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Continuous,
                Integrality::Binary,
                Integrality::Binary,
                Integrality::Binary,
            ],
        };
        let sep = CmirSeparator::new(&lp);
        let lp_sol = [75.0, 0.0, 0.0, 0.15, 0.0, 0.0];
        let cuts = sep.separate(&lp, &lp_sol, 20);
        let fc_cuts: Vec<_> = cuts
            .iter()
            .filter(|c| c.cut_type == CutType::Cover)
            .collect();
        assert!(!fc_cuts.is_empty(), "expected flow cover cut");
        // Verify every cut against all extreme feasible mixed-integer points
        for y0 in 0..=1 {
            for y1 in 0..=1 {
                for y2 in 0..=1 {
                    let u0 = 500.0 * y0 as f64;
                    let u1 = 60.0 * y1 as f64;
                    let u2 = 500.0 * y2 as f64;
                    for &x2 in &[0.0, 25.0, u2] {
                        if x2 > u2 + 1e-9 {
                            continue;
                        }
                        let cap = 75.0 + x2;
                        for &x1 in &[0.0, u1.min(cap)] {
                            for &x0 in &[0.0, u0.min((cap - x1).max(0.0))] {
                                let pt = [x0, x1, x2, y0 as f64, y1 as f64, y2 as f64];
                                for c in &cuts {
                                    assert!(
                                        c.evaluate(&pt) <= c.rhs + 1e-6,
                                        "cut violated feasible point {pt:?}: lhs={} rhs={}",
                                        c.evaluate(&pt),
                                        c.rhs
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
