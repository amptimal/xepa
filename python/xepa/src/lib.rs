//! Python API for sparse models in original coordinates.
mod callback;
use pyo3::{exceptions::PyValueError, prelude::*};
use xepa_bindings::{
    CscMatrix, Integrality, ObjSense, XepaLpSession, XepaModel, XepaOptions, XepaSolution,
};

#[pyclass(frozen, get_all)]
struct Solution {
    status: String,
    x: Vec<f64>,
    row_dual: Vec<f64>,
    col_dual: Vec<f64>,
    objective: f64,
    bound: f64,
    iterations: usize,
    nodes: usize,
}

impl From<XepaSolution> for Solution {
    fn from(r: XepaSolution) -> Self {
        Self {
            status: format!("{:?}", r.status),
            x: r.x,
            row_dual: r.row_dual,
            col_dual: r.col_dual,
            objective: r.objective,
            bound: r.bound,
            iterations: r.iterations,
            nodes: r.nodes,
        }
    }
}

fn matrix(
    n: usize,
    m: usize,
    ptr: Vec<usize>,
    index: Vec<usize>,
    value: Vec<f64>,
) -> PyResult<CscMatrix> {
    if ptr.len() != n + 1
        || ptr.first() != Some(&0)
        || ptr.last() != Some(&value.len())
        || !ptr.is_sorted()
        || index.len() != value.len()
        || index.iter().any(|&i| i >= m)
        || value.iter().any(|v| !v.is_finite())
    {
        return Err(PyValueError::new_err("invalid CSC matrix"));
    }
    Ok(CscMatrix::from_raw(ptr, index, value, m, n))
}

/// A zero-based CSC model. Domains are continuous (0), integer (1), binary (2).
#[pyclass]
struct Model {
    model: XepaModel,
}

#[pymethods]
impl Model {
    #[new]
    #[pyo3(signature=(ptr,index,value,cost,lower,upper,row_lower,row_upper,*,domain=None,maximize=false,offset=0.0))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        ptr: Vec<usize>,
        index: Vec<usize>,
        value: Vec<f64>,
        cost: Vec<f64>,
        lower: Vec<f64>,
        upper: Vec<f64>,
        row_lower: Vec<f64>,
        row_upper: Vec<f64>,
        domain: Option<Vec<u8>>,
        maximize: bool,
        offset: f64,
    ) -> PyResult<Self> {
        let n = cost.len();
        let m = row_lower.len();
        let mut model = XepaModel {
            name: String::new(),
            num_cols: n,
            num_rows: m,
            a_matrix: matrix(n, m, ptr, index, value)?,
            cost,
            col_lower: lower,
            col_upper: upper,
            row_lower,
            row_upper,
            offset,
            sense: if maximize {
                ObjSense::Maximize
            } else {
                ObjSense::Minimize
            },
            integrality: vec![Integrality::Continuous; n],
            col_names: vec![],
            row_names: vec![],
        };
        if let Some(types) = domain {
            if types.len() != n {
                return Err(PyValueError::new_err("domain length mismatch"));
            }
            for (j, t) in types.into_iter().enumerate() {
                model.integrality[j] = match t {
                    0 => Integrality::Continuous,
                    1 => Integrality::Integer,
                    2 => Integrality::Binary,
                    _ => return Err(PyValueError::new_err("invalid domain")),
                };
            }
        }
        model.intersect_binary_bounds();
        model.validate().map_err(PyValueError::new_err)?;
        Ok(Self { model })
    }

    /// Open an independent LP basis session over this continuous model.
    fn session(&self) -> PyResult<Session> {
        Ok(Session {
            inner: XepaLpSession::new(self.model.clone()).map_err(PyValueError::new_err)?,
        })
    }

    /// Open a private editable mixed-integer model.
    fn mip_session(&self) -> PyResult<MipSession> {
        let inner = xepa_bindings::XepaMipSession::new(self.model.clone())
            .map_err(PyValueError::new_err)?;
        Ok(MipSession { inner })
    }

    /// Synchronous MILP callbacks. progress(seconds, nodes, incumbent, bound)
    /// returns a feasible point, True to stop or None to continue. incumbent(x, z)
    /// and node_lp(x) return None or rows of ([(column, value)], lower, upper).
    #[pyo3(signature=(*,progress=None,incumbent=None,node_lp=None,seconds=3600.,gap=1e-4,threads=1,start=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve_with_callback(
        &self,
        py: Python<'_>,
        progress: Option<Py<PyAny>>,
        incumbent: Option<Py<PyAny>>,
        node_lp: Option<Py<PyAny>>,
        seconds: f64,
        gap: f64,
        threads: usize,
        start: Option<Vec<f64>>,
    ) -> PyResult<Solution> {
        let model = self.model.clone();
        let options = XepaOptions {
            seconds,
            gap,
            threads,
            ..Default::default()
        };
        let mut cb = callback::Callbacks {
            progress,
            incumbent,
            node_lp,
            error: None,
        };
        let result = py.detach(|| {
            let mut session = xepa_bindings::XepaMipSession::new(model)?;
            if let Some(x) = start {
                session.set_start(x)?;
            }
            session.solve_with_callback(options, &mut cb)
        });
        if let Some(error) = cb.error {
            return Err(error);
        }
        result.map(Into::into).map_err(PyValueError::new_err)
    }

    /// Minimize with x[block[0]] >= norm(x[block[1:]]) for each block.
    #[pyo3(signature=(blocks,*,seconds=3600.))]
    fn solve_socp(
        &self,
        py: Python<'_>,
        blocks: Vec<Vec<usize>>,
        seconds: f64,
    ) -> PyResult<Solution> {
        let model = self.model.clone();
        py.detach(move || {
            xepa_bindings::solve_conic(
                model,
                &blocks,
                XepaOptions {
                    seconds,
                    ..Default::default()
                },
            )
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }

    /// Continuous minimization with Q supplied as upper triangular CSC.
    /// The quadratic term is x'Qx/2. Requires a Q certified positive semidefinite by Xepa.
    #[pyo3(signature=(ptr,index,value,*,seconds=3600.))]
    fn solve_sparse_qp(
        &self,
        py: Python<'_>,
        ptr: Vec<usize>,
        index: Vec<usize>,
        value: Vec<f64>,
        seconds: f64,
    ) -> PyResult<Solution> {
        let n = self.model.num_cols;
        let upper = matrix(n, n, ptr, index, value)?;
        let model = self.model.clone();
        py.detach(move || {
            let q = xepa_bindings::SparseHessian::from_upper(&upper)?;
            xepa_bindings::quadratic::solve_sparse(
                model,
                &q,
                XepaOptions {
                    seconds,
                    ..Default::default()
                },
            )
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }

    /// Bounded mixed-integer minimization with the upper triangle of a certified PSD Hessian.
    #[pyo3(signature=(ptr,index,value,*,seconds=3600.,gap=1e-4,threads=1))]
    #[allow(clippy::too_many_arguments)]
    fn solve_sparse_miqp(
        &self,
        py: Python<'_>,
        ptr: Vec<usize>,
        index: Vec<usize>,
        value: Vec<f64>,
        seconds: f64,
        gap: f64,
        threads: usize,
    ) -> PyResult<Solution> {
        let n = self.model.num_cols;
        let upper = matrix(n, n, ptr, index, value)?;
        let model = self.model.clone();
        py.detach(move || {
            let q = xepa_bindings::SparseHessian::from_upper(&upper)?;
            xepa_bindings::quadratic::solve_mixed_sparse(
                model,
                &q,
                XepaOptions {
                    seconds,
                    gap,
                    threads,
                    ..Default::default()
                },
            )
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }

    #[pyo3(signature=(*,seconds=3600.,gap=1e-4,threads=1,barrier=false,start=None,diagonal=None))]
    #[allow(clippy::too_many_arguments)]
    fn solve(
        &self,
        py: Python<'_>,
        seconds: f64,
        gap: f64,
        threads: usize,
        barrier: bool,
        start: Option<Vec<f64>>,
        diagonal: Option<Vec<f64>>,
    ) -> PyResult<Solution> {
        let options = XepaOptions {
            seconds,
            gap,
            threads,
            barrier,
            ..Default::default()
        };
        let model = self.model.clone();
        py.detach(move || match diagonal {
            Some(_) if start.is_some() => Err("QP starts are unsupported".into()),
            Some(q) => xepa_bindings::quadratic::solve_mixed_diagonal(model, &q, options),
            None => xepa_bindings::solve(model, options, start.as_deref(), None),
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }
}

#[pyclass]
struct Session {
    inner: XepaLpSession,
}

#[pymethods]
impl Session {
    /// Return (column, row) status bytes or None before a basis is available.
    /// Codes are basic 0, lower 1, upper 2, fixed 3 and free 4. Rows refer to Ax.
    fn get_basis(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        self.inner.basis_codes()
    }

    /// Install a warm start. Invalid and singular bases raise ValueError
    /// without changing the current session.
    fn set_basis(&mut self, py: Python<'_>, cols: Vec<u8>, rows: Vec<u8>) -> PyResult<()> {
        py.detach(|| self.inner.set_basis_codes(&cols, &rows))
            .map_err(PyValueError::new_err)
    }

    fn change_bounds(&mut self, j: usize, lo: f64, hi: f64) -> PyResult<()> {
        self.inner
            .change_bounds(j, lo, hi)
            .map_err(PyValueError::new_err)
    }

    fn change_row_bounds(&mut self, i: usize, lo: f64, hi: f64) -> PyResult<()> {
        self.inner
            .change_row_bounds(i, lo, hi)
            .map_err(PyValueError::new_err)
    }

    /// Remove strictly increasing current row IDs. Remaining rows keep their order.
    fn remove_rows(&mut self, rows: Vec<usize>) -> PyResult<()> {
        self.inner.remove_rows(&rows).map_err(PyValueError::new_err)
    }

    fn change_cost(&mut self, j: usize, cost: f64) -> PyResult<()> {
        self.inner
            .change_cost(j, cost)
            .map_err(PyValueError::new_err)
    }

    fn add_rows(
        &mut self,
        ptr: Vec<usize>,
        index: Vec<usize>,
        value: Vec<f64>,
        lo: Vec<f64>,
        hi: Vec<f64>,
    ) -> PyResult<()> {
        let a = matrix(self.inner.shape().1, lo.len(), ptr, index, value)?;
        self.inner
            .add_rows(&a, &lo, &hi)
            .map_err(PyValueError::new_err)
    }

    #[pyo3(signature=(*,seconds=3600.))]
    fn solve(&mut self, py: Python<'_>, seconds: f64) -> PyResult<Solution> {
        py.detach(|| {
            self.inner.solve(XepaOptions {
                seconds,
                ..Default::default()
            })
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }
}

#[pyclass]
struct MipSession {
    inner: xepa_bindings::XepaMipSession,
}

#[pymethods]
impl MipSession {
    fn change_bounds(&mut self, j: usize, lo: f64, hi: f64) -> PyResult<()> {
        self.inner
            .change_bounds(j, lo, hi)
            .map_err(PyValueError::new_err)
    }

    fn change_row_bounds(&mut self, i: usize, lo: f64, hi: f64) -> PyResult<()> {
        self.inner
            .change_row_bounds(i, lo, hi)
            .map_err(PyValueError::new_err)
    }

    /// Remove strictly increasing current row IDs. Remaining rows keep their order.
    fn remove_rows(&mut self, rows: Vec<usize>) -> PyResult<()> {
        self.inner.remove_rows(&rows).map_err(PyValueError::new_err)
    }

    fn change_cost(&mut self, j: usize, cost: f64) -> PyResult<()> {
        self.inner
            .change_cost(j, cost)
            .map_err(PyValueError::new_err)
    }

    fn change_coeff(&mut self, i: usize, j: usize, value: f64) -> PyResult<()> {
        self.inner
            .change_coeff(i, j, value)
            .map_err(PyValueError::new_err)
    }

    fn set_start(&mut self, x: Vec<f64>) -> PyResult<()> {
        self.inner.set_start(x).map_err(PyValueError::new_err)
    }

    fn add_rows(
        &mut self,
        ptr: Vec<usize>,
        index: Vec<usize>,
        value: Vec<f64>,
        lo: Vec<f64>,
        hi: Vec<f64>,
    ) -> PyResult<()> {
        let a = matrix(self.inner.shape().1, lo.len(), ptr, index, value)?;
        self.inner
            .add_csc_rows(&a, &lo, &hi)
            .map_err(PyValueError::new_err)
    }

    /// Solve commitment and retain the schedule and root for future calls.
    #[pyo3(signature=(*,seconds=3600.,gap=1e-4,threads=1))]
    fn solve_commitment(
        &mut self,
        py: Python<'_>,
        seconds: f64,
        gap: f64,
        threads: usize,
    ) -> PyResult<Solution> {
        py.detach(|| {
            self.inner.solve_commitment(
                XepaOptions {
                    seconds,
                    gap,
                    threads,
                    ..Default::default()
                },
                None,
                None,
            )
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }

    /// Prices for the dispatch LP with all integer decisions fixed.
    #[pyo3(signature=(*,seconds=3600.,threads=1,barrier=false))]
    fn price_commitment(
        &mut self,
        py: Python<'_>,
        seconds: f64,
        threads: usize,
        barrier: bool,
    ) -> PyResult<Solution> {
        py.detach(|| {
            self.inner.price_commitment(XepaOptions {
                seconds,
                threads,
                barrier,
                ..Default::default()
            })
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }

    #[getter]
    fn root_reuses(&self) -> usize {
        self.inner.root_reuses()
    }

    #[getter]
    fn pricing_reuses(&self) -> usize {
        self.inner.pricing_reuses()
    }

    #[pyo3(signature=(*,seconds=3600.,gap=1e-4,threads=1))]
    fn solve(
        &mut self,
        py: Python<'_>,
        seconds: f64,
        gap: f64,
        threads: usize,
    ) -> PyResult<Solution> {
        py.detach(|| {
            self.inner.solve(XepaOptions {
                seconds,
                gap,
                threads,
                ..Default::default()
            })
        })
        .map(Into::into)
        .map_err(PyValueError::new_err)
    }
}

#[pymodule]
fn xepa(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("build_revision", option_env!("XEPA_RELEASE_REVISION"))?;
    m.add_class::<Solution>()?;
    m.add_class::<Model>()?;
    m.add_class::<MipSession>()?;
    m.add_class::<Session>()
}
