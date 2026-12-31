//! Advisory Metal engines. All decisions about feasibility or pruning
//! belong to the caller, using the unmodified double precision model.
use std::time::Instant;
#[cfg(target_os = "macos")]
use xepa_core::Integrality;
use xepa_core::LpProblem;

#[cfg(target_os = "macos")]
mod device;
#[cfg(target_os = "macos")]
mod jump;
pub use crate::reflected::Point;
#[cfg(target_os = "macos")]
use crate::reflected::valid;

pub fn available() -> bool {
    #[cfg(target_os = "macos")]
    {
        device::Session::new().is_some()
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

/// Each trajectory has private activity and tabu arrays. A callback
/// receives an immutable snapshot after its command buffer completes.
pub fn candidates(
    p: &LpProblem,
    seed: &[f64],
    end: Instant,
    stop: impl Fn() -> bool,
    emit: impl FnMut(Vec<f64>),
) -> Option<usize> {
    #[cfg(target_os = "macos")]
    {
        valid(p).then_some(())?;
        jump::run(p, seed, end, stop, emit)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (p, seed, end, stop, emit);
        None
    }
}
#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    #[test]
    fn metal_moves_repair_and_stop() {
        if !available() {
            assert!(std::env::var_os("XEPA_TEST_METAL").is_none());
            return;
        }
        let p=LpProblem::from_owned_mps(xepa_core::mps::parse_mps_str("NAME m\nROWS\n N obj\n G c\nCOLUMNS\n x c 1\nRHS\n r c 1\nBOUNDS\n BV b x\nENDATA\n").unwrap());
        let end = Instant::now() + std::time::Duration::from_secs(3);
        let found = std::cell::Cell::new(false);
        candidates(&p, &[0.], end, || found.get(), |v| found.set(v == [1.])).unwrap();
        assert!(found.get());
        assert_eq!(candidates(&p, &[0.], end, || true, |_| panic!()), None);
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Task {
    Original,
    /// Minimize sign * x[col], without a cutoff or local assumptions.
    Extreme {
        col: usize,
        sign: i8,
    },
    /// Advisory local branch in an otherwise common domain.
    Branch {
        col: usize,
        lower: f64,
        upper: f64,
    },
}
#[cfg(target_os = "macos")]
mod pdhg;
#[cfg(target_os = "macos")]
mod sifting;
#[cfg(target_os = "macos")]
pub use sifting::MetalColumnPricer;

#[cfg(not(target_os = "macos"))]
pub struct MetalColumnPricer;

#[cfg(not(target_os = "macos"))]
impl MetalColumnPricer {
    pub fn new(_p: &LpProblem) -> Option<Self> {
        None
    }
    pub fn price_inactive(
        &mut self,
        _p: &LpProblem,
        _y: &[f64],
        _active: &[bool],
        _dual_tol: f64,
        _entering: &mut Vec<(f64, usize)>,
    ) -> Option<()> {
        None
    }
}
/// Returns proposals only. Even a small residual requires independent
/// verification before accepting a solution, bound or status.
pub fn batch(
    p: &LpProblem,
    tasks: &[Task],
    seed: Option<&[f64]>,
    limit: usize,
    end: Instant,
    tol: f64,
) -> Option<Vec<Point>> {
    batch_with_precision(p, tasks, seed, limit, end, tol, Precision::Adaptive)
}

/// Only single original-objective solves with a target below 1e-5 are
/// eligible for promotion. Batched branching and OBBT remain FP32.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Single,
    Adaptive,
}

/// Select arithmetic independently of the residual target for comparisons.
/// The two policies use the same scaling and original-space checks.
pub fn batch_with_precision(
    p: &LpProblem,
    tasks: &[Task],
    seed: Option<&[f64]>,
    limit: usize,
    end: Instant,
    tol: f64,
    precision: Precision,
) -> Option<Vec<Point>> {
    #[cfg(target_os = "macos")]
    {
        valid(p).then_some(())?;
        pdhg::run(p, tasks, seed, limit, end, tol, precision)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (p, tasks, seed, limit, end, tol, precision);
        None
    }
}
