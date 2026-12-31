//! Factor repeated unit-coefficient sums out of dense inequalities into auxiliary
//! equality columns to reduce barrier factorization fill.
//!
//! No coefficients are rounded and no bounds on the original variables change.
use xepa_core::{CsrMatrix, Integrality, LpProblem};

/// Detect whether the model already contains factored shared-balance columns
/// whose substitution would reintroduce substantial fill.
pub fn shared_balances(p: &LpProblem, a: &CsrMatrix) -> bool {
    let mut fill = 0usize;
    for j in 0..p.num_cols {
        let (rows, values) = p.a_matrix.col_slice(j);
        if rows.len() < 4 || p.cost[j] != 0. || p.integrality[j] != Integrality::Continuous {
            continue;
        }
        let mut definitions = rows
            .iter()
            .zip(values)
            .filter_map(|(&i, &v)| (v != 0. && p.row_lower[i] == p.row_upper[i]).then_some(i));
        let Some(i) = definitions.next() else {
            continue;
        };
        let width = a.row_slice(i).0.len();
        if width < 32 || definitions.next().is_some() {
            continue;
        }
        fill = fill.saturating_add(
            (rows.len() - 1)
                .saturating_mul(width - 2)
                .saturating_sub(width),
        );
        if fill > p.a_matrix.nnz() / 10 {
            return true;
        }
    }
    false
}

/// Return a sum-factored model when repeated unit sums can be extracted,
/// or a clone if the model already carries factored shared balances.
pub fn reserve_model(p: &LpProblem, a: &CsrMatrix) -> Option<LpProblem> {
    factor_sums(p, a).or_else(|| shared_balances(p, a).then(|| p.clone()))
}

/// Factor identical sums of unit coefficients out of large inequalities.
/// Each new continuous column equals its sum by an appended equality.
pub fn factor_sums(p: &LpProblem, a: &CsrMatrix) -> Option<LpProblem> {
    let mut groups = std::collections::HashMap::<Vec<usize>, usize>::new();
    let mut rows = vec![usize::MAX; p.num_rows];
    let mut counts = Vec::new();
    let mut key = Vec::new();
    for (i, id) in rows.iter_mut().enumerate() {
        let (js, vs) = a.row_slice(i);
        if js.len() < 32 || p.row_lower[i] == p.row_upper[i] {
            continue;
        }
        key.clear();
        key.extend(
            js.iter()
                .zip(vs)
                .filter_map(|(&j, &v)| (v == 1.).then_some(j)),
        );
        if key.len() * 5 < js.len() * 4 {
            continue;
        }
        *id = *groups.get(&key).unwrap_or(&usize::MAX);
        if *id == usize::MAX {
            *id = counts.len();
            counts.push(0);
            groups.insert(key.clone(), *id);
        }
        counts[*id] += 1;
    }
    let mut cols = vec![usize::MAX; counts.len()];
    let mut sums = Vec::new();
    let mut saved = 0;
    for (key, id) in groups {
        if counts[id] >= 3 {
            saved += counts[id] * (key.len() - 1) - key.len() - 1;
            sums.push((id, key));
        }
    }
    if saved == 0 || saved < p.a_matrix.nnz() / 10 {
        return None;
    }
    sums.sort_unstable_by_key(|(id, _)| *id);
    for (k, (id, _)) in sums.iter().enumerate() {
        cols[*id] = p.num_cols + k;
    }
    // The source CSC and its CSR view are both live. Copy metadata
    // alone while building the much smaller factored matrix.
    let mut q = LpProblem {
        name: p.name.clone(),
        num_cols: p.num_cols + sums.len(),
        num_rows: p.num_rows + sums.len(),
        a_matrix: xepa_core::CscMatrix::empty(0, 0),
        cost: p.cost.clone(),
        col_lower: p.col_lower.clone(),
        col_upper: p.col_upper.clone(),
        row_lower: p.row_lower.clone(),
        row_upper: p.row_upper.clone(),
        offset: p.offset,
        sense: p.sense,
        integrality: p.integrality.clone(),
        col_names: Vec::new(),
        row_names: Vec::new(),
    };
    let nnz = p.a_matrix.nnz() - saved;
    let mut b = CsrMatrix {
        nrows: q.num_rows,
        ncols: q.num_cols,
        row_ptrs: Vec::with_capacity(q.num_rows + 1),
        values: Vec::with_capacity(nnz),
        col_indices: Vec::with_capacity(nnz),
    };
    b.row_ptrs.push(0);
    for (i, id) in rows.into_iter().enumerate() {
        let (js, vs) = a.row_slice(i);
        if id == usize::MAX || cols[id] == usize::MAX {
            b.col_indices.extend_from_slice(js);
            b.values.extend_from_slice(vs);
        } else {
            for (&j, &v) in js.iter().zip(vs) {
                if v != 1. {
                    b.col_indices.push(j);
                    b.values.push(v);
                }
            }
            b.col_indices.push(cols[id]);
            b.values.push(1.);
        }
        b.row_ptrs.push(b.values.len());
    }
    for (id, js) in sums {
        let nonnegative = js.iter().all(|&j| p.col_lower[j] >= 0.);
        b.values.resize(b.values.len() + js.len(), 1.);
        b.col_indices.extend(js);
        b.col_indices.push(cols[id]);
        b.values.push(-1.);
        b.row_ptrs.push(b.values.len());
        q.col_lower
            .push(if nonnegative { 0. } else { f64::NEG_INFINITY });
        q.col_upper.push(f64::INFINITY);
        q.cost.push(0.);
        q.integrality.push(Integrality::Continuous);
        q.row_lower.push(0.);
        q.row_upper.push(0.);
    }
    debug_assert_eq!(b.values.len(), nnz);
    q.a_matrix = b.to_csc();
    Some(q)
}
