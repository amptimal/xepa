//! Separate unit slack columns before symbolic and numeric factorization.
//! With their rows and basis positions first, B = [I A; 0 C]. Only C
//! needs pivot search. Expand its factors back into the usual LU layout
//! so sparse solves, transpose solves and basis updates share one path.
use super::{SparseLU, markowitz};
use crate::{basis::SimplexBasis, data::SimplexData};

pub(crate) fn factor(d: &SimplexData, b: &SimplexBasis, threshold: f64) -> Option<SparseLU> {
    let (m, n) = (d.num_rows, d.num_cols);
    let mut p_row = Vec::with_capacity(m);
    let mut q_col = Vec::with_capacity(m);
    let mut cols = Vec::new();
    let mut row_map = vec![usize::MAX; m];
    for (pos, &j) in b.basic_vars.iter().enumerate() {
        if j < n {
            cols.push(pos);
        } else {
            let r = j - n;
            if r >= m || row_map[r] != usize::MAX {
                return None;
            }
            row_map[r] = p_row.len();
            p_row.push(r);
            q_col.push(pos);
        }
    }
    let s = p_row.len();
    let k = cols.len();
    if s + k != m {
        return None;
    }
    let mut rows = Vec::with_capacity(k);
    for (i, r) in row_map.iter_mut().enumerate() {
        if *r == usize::MAX {
            *r = s + rows.len();
            rows.push(i);
        }
    }
    let mut ptr = Vec::with_capacity(k + 1);
    let mut idx = Vec::new();
    let mut val = Vec::new();
    let mut u_row_ptr = vec![0; s + 1];
    ptr.push(0);
    for &pos in &cols {
        let j = b.basic_vars[pos];
        for (coordinate, coefficient) in d.column(j) {
            let i = row_map[coordinate];
            if i < s {
                u_row_ptr[i + 1] += 1;
            } else {
                idx.push(i - s);
                val.push(coefficient);
            }
        }
        ptr.push(idx.len());
    }
    let factors = markowitz::factorize(k, &ptr, &idx, &val, threshold)?;
    let mut core = std::sync::Arc::into_inner(factors.base)?;
    let mut q_col_inv = vec![0; m];
    for i in 0..k {
        let r = rows[core.p_row[i]];
        row_map[r] = s + i;
        p_row.push(r);
        q_col.push(cols[core.q_col[i]]);
    }
    for (j, &pos) in q_col.iter().enumerate() {
        q_col_inv[pos] = j;
    }
    for r in 0..s {
        u_row_ptr[r + 1] += u_row_ptr[r];
    }
    let top = u_row_ptr[s];
    let mut cursor = u_row_ptr.clone();
    let mut u_col_idx = vec![0; top];
    let mut u_values = vec![0.; top];
    let mut u_col_ptr = vec![0; s + 1];
    let mut u_row_idx = Vec::with_capacity(top + core.u_row_idx.len());
    // Scatter the upper-right block in permuted column order. Build
    // the U transpose index at the same time, including the core entries.
    for j in 0..k {
        let col = b.basic_vars[q_col[s + j]];
        for (coordinate, coefficient) in d.column(col) {
            let i = row_map[coordinate];
            if i >= s {
                continue;
            }
            let v = cursor[i];
            cursor[i] += 1;
            u_col_idx[v] = j + s;
            u_values[v] = coefficient;
            u_row_idx.push(i);
        }
        u_row_idx.extend(
            core.u_row_idx[core.u_col_ptr[j]..core.u_col_ptr[j + 1]]
                .iter()
                .map(|i| i + s),
        );
        u_col_ptr.push(u_row_idx.len());
    }
    u_row_ptr.extend(core.u_row_ptr[1..].iter().map(|i| i + top));
    u_col_idx.extend(core.u_col_idx.iter().map(|i| i + s));
    u_values.append(&mut core.u_values);
    let mut u_diag = vec![1.; s];
    u_diag.append(&mut core.u_diag);
    let mut l_col_ptr = vec![0; s];
    l_col_ptr.append(&mut core.l_col_ptr);
    let mut lt_row_ptr = vec![0; s];
    lt_row_ptr.append(&mut core.lt_row_ptr);
    for r in core.l_row_idx.iter_mut().chain(&mut core.lt_col_idx) {
        *r += s;
    }
    let pivot_history = p_row.iter().copied().zip(q_col.iter().copied()).collect();
    Some(SparseLU {
        dse: Vec::new(),
        border: None,
        base: std::sync::Arc::new(super::Triangular {
            l_col_ptr,
            l_row_idx: core.l_row_idx,
            l_values: core.l_values,
            lt_row_ptr,
            lt_col_idx: core.lt_col_idx,
            lt_values: core.lt_values,
            u_row_ptr,
            u_col_idx,
            u_values,
            u_diag,
            u_col_ptr,
            u_row_idx,
            p_row,
            q_col,
            p_row_inv: row_map,
            q_col_inv,
            dense_tail: core.dense_tail.map(|mut t| {
                t.first += s;
                t
            }),
        }),
        m,
        ft_update_count: 0,
        forrest: None,
        ft_etas: vec![],
        eta_readers: Vec::new(),
        spare_etas: Default::default(),
        initial_nnz: top + factors.initial_nnz,
        ft_fill: 0,
        pivot_history,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{basis::VarStatus, crash::slack_basis};
    #[test]
    fn slack_block_solves_nontrivial_permutations_and_updates() {
        for k in 0..=6 {
            let m = 9;
            let mut ptr = vec![0];
            let mut idx = vec![];
            let mut val = vec![];
            for j in 0..6 {
                for i in 0..m {
                    let v = if i == (4 * j + 2) % m {
                        13.
                    } else {
                        ((7 * i + 3 * j) % 5) as f64 - 2.
                    };
                    if v != 0. {
                        idx.push(i);
                        val.push(v);
                    }
                }
                ptr.push(idx.len());
            }
            let d = SimplexData::from_raw(
                m, 6, &ptr, &idx, &val, &[0.; 6], &[0.; 6], &[1.; 6], &[0.; 9], &[1.; 9],
            );
            let mut b = slack_basis(&d);
            for j in 0..k {
                b.pivot(j, (4 * j + 2) % m, VarStatus::AtLower);
            }
            b.basic_vars.rotate_left(3);
            b.rebuild_index();
            let mut split = factor(&d, &b, 0.1).unwrap();
            let mut cols = vec![vec![0.; m]; m];
            for (i, &j) in b.basic_vars.iter().enumerate() {
                if j < 6 {
                    for e in ptr[j]..ptr[j + 1] {
                        cols[i][idx[e]] = val[e];
                    }
                } else {
                    cols[i][j - 6] = 1.;
                }
            }
            let rhs: Vec<f64> = (0..m).map(|j| j as f64 - 3.).collect();
            for pass in 0..2 {
                let mut x = vec![0.; m];
                let mut y = x.clone();
                split.ftran(&rhs, &mut x);
                split.btran(&rhs, &mut y);
                for i in 0..m {
                    let v: f64 = (0..m).map(|j| cols[j][i] * x[j]).sum();
                    let w: f64 = (0..m).map(|j| cols[i][j] * y[j]).sum();
                    assert!((v - rhs[i]).abs() < 1e-9);
                    assert!((w - rhs[i]).abs() < 1e-9);
                }
                if pass == 0 {
                    let mut v = cols[1].clone();
                    for (r, z) in v.iter_mut().enumerate() {
                        *z += 0.75 * cols[2][r];
                    }
                    split.ftran(&v, &mut x);
                    assert!(split.update(&x, 1));
                    cols[1] = v;
                }
            }
        }
    }
    #[test]
    fn singular_structural_block_fails() {
        let d = SimplexData::from_raw(
            2,
            1,
            &[0, 1],
            &[1],
            &[2.],
            &[0.],
            &[0.],
            &[1.],
            &[0.; 2],
            &[1.; 2],
        );
        let mut b = slack_basis(&d);
        b.pivot(0, 0, VarStatus::AtLower);
        assert!(factor(&d, &b, 0.1).is_none());
    }
}
