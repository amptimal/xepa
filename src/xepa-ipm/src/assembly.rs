//! Independent column scatters for fixed-pattern symmetric products.
//! A column always sums in input order, regardless of the worker count.
#[derive(Default)]
pub(crate) struct Scatter {
    buffers: Vec<Vec<f64>>,
}
impl Scatter {
    pub(crate) fn fill(
        &mut self,
        starts: &[usize],
        values: &mut [f64],
        column: impl Fn(usize, &mut [f64], &mut [f64]) + Sync,
    ) {
        let n = starts.len() - 1;
        if n == 0 {
            return;
        }
        // Limit extra dense scratch to 64 MiB. Avoid spawning tiny scatters.
        let threads = if starts[n] < 65_536 {
            1
        } else {
            rayon::current_num_threads()
                .min(starts[n] / 32768)
                .min(1 + (8 << 20) / n)
                .min(n)
        };
        while self.buffers.len() < threads {
            self.buffers.push(vec![0.; n]);
        }
        fn visit(
            lo: usize,
            hi: usize,
            ptr: &[usize],
            out: &mut [f64],
            work: &mut [Vec<f64>],
            f: &(impl Fn(usize, &mut [f64], &mut [f64]) + Sync),
        ) {
            if work.len() == 1 {
                for j in lo..hi {
                    f(
                        j,
                        &mut work[0],
                        &mut out[ptr[j] - ptr[lo]..ptr[j + 1] - ptr[lo]],
                    );
                }
                return;
            }
            let mid = work.len() / 2;
            let split = lo + (hi - lo) * mid / work.len();
            let (a, b) = out.split_at_mut(ptr[split] - ptr[lo]);
            let (l, r) = work.split_at_mut(mid);
            rayon::join(
                || visit(lo, split, ptr, a, l, f),
                || visit(split, hi, ptr, b, r, f),
            );
        }
        visit(
            0,
            n,
            starts,
            &mut values[..starts[n]],
            &mut self.buffers[..threads],
            &column,
        )
    }
}

#[cfg(test)]
mod tests {
    use crate::{barrier::CscMatrix, cholesky::NormalEquationsBuilder};
    #[test]
    fn repeated_parallel_scatters_and_transpose_agree_bit_for_bit() {
        let n = 2400;
        let k = 80;
        let a = CscMatrix {
            num_rows: n,
            num_cols: n,
            col_ptrs: (0..=n).map(|i| i * k).collect(),
            row_indices: (0..n).flat_map(|i| i / k * k..i / k * k + k).collect(),
            values: (0..n * k).map(|i| (i % 29) as f64 / 13. - 1.).collect(),
        };
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let mut builder = NormalEquationsBuilder::new(&a);
                    let mut out = vec![0.; n];
                    a.mul_transpose_vec(&vec![0.3; n], &mut out);
                    for v in [1., 0., 0.02] {
                        out.extend_from_slice(&builder.fill(&a, &vec![v; n], 0.5).values);
                    }
                    out
                })
        };
        assert_eq!(run(1), run(4));
    }
}
