# Native Xepa sessions

Build with `cargo build --release -p xepa-bindings`. The crate exports a Rust
library and a shared library alongside the CLI. The ABI in `include/xepa_c.h`
uses zero-based compressed sparse columns and caller-owned result arrays.
Use finite coefficients, unique entries and IEEE infinities for missing bounds.
Keep callbacks synchronous with no exceptions crossing the C boundary.
A nonzero tick requests termination at a coordinator checkpoint.

* `solve` accepts a continuous or integer model and an optional primal hint.
  The monitored integer path uses the native search tree. No LP duals are
  attributed to integer solutions. A status of optimal is relative to the
  configured tolerances.
* `XepaLpSession` supports repeated bound, objective and row edits, basis
  import, and barrier crossover. The session retains its basis when possible.
  The C handle copies the input on creation. Allocate a larger price buffer
  after adding rows. Destroy each handle once.
* `XepaMipSession` edits both sparse matrix views, validates retained
  incumbents, and supports globally valid constraint generation between
  solves under a shared time budget. Use `xepa_mip_create_v1` in C or
  `model.mip_session()` in Python. Added rows and tighter boxes preserve
  an optimal solution and bound only when the incumbent still satisfies
  each edit and the bound meets the requested gap. In this case a solve
  can return with zero nodes. Relaxed boxes, changed costs, coefficient
  edits and replacement starts invalidate the certificate. A fresh search
  checks any retained start against the edited model before use. No tree
  is retained. The separator is responsible for correctness and completeness.
* `quadratic::solve_diagonal` minimizes a continuous convex objective
  `offset + c'x + x'diag(q)x/2`. It verifies the supporting LP in original
  units. `solve_mixed_diagonal` adds an experimental outer approximation
  for bounded quadratic columns in MILPs. It returns feasible when available
  precision cannot close the requested gap. Use `xepa_solve_diagonal_v1` for continuous models
  and `xepa_solve_mixed_diagonal_v1` for mixed-integer models in C.

Test the C session on macOS from the repository root.

```sh
clang -std=c11 -Wall -Wextra -Werror -Isrc/xepa-bindings/include \
  src/xepa-bindings/tests/native.c -Ltarget/release -lxepa_bindings \
  -Wl,-rpath,"$PWD/target/release" -o target/native-c-test
target/native-c-test
```

Python is a separate PyO3 package. Install with `python -m pip install ./python/xepa`.
The solve methods release the GIL. See `python/xepa/test_xepa.py` for LP
session edits, mixed integer starts and quadratic cost examples.

### Moving a basis between LP sessions

Use `xepa_lp_get_basis_v1` and `xepa_lp_set_basis_v1` in C or
`session.get_basis()` and `session.set_basis(columns, rows)` in Python.
The arrays have one byte per original column and row. Codes 0 through 4
mean basic, lower, upper, fixed and free. Row statuses describe the
activity Ax. For example, an active capacity limit is upper.

Transfer a basis only when the row and column identities are known.
Reorder both arrays when the model order changes. A matching shape
alone does not establish correspondence. Rejected imports preserve the
old basis. A successful import establishes rank and bound compatibility.
Solve again to check feasibility, prices and optimality after edits.

```python
first = model.session()
first.solve()
basis = first.get_basis()
second = model.session()
if basis is not None:
    second.set_basis(*basis)
second.change_cost(0, 2.5)
solution = second.solve()
```

## MILP callbacks

Use `XepaMipSession::solve_with_callback` in Rust, `xepa_solve_callback_v1`
in C or `Model.solve_with_callback` in Python. The original C tick API
continues to support progress-only clients. The richer API emits events
synchronously from the coordinator and keeps node relaxations in original
variable order. Worker LPs may be prefetched. Autonomous subtrees are
disabled for this interface.

* Progress receives elapsed seconds, explored nodes, incumbent objective
  and bound in caller units. It may stop or propose a feasible incumbent.
  The solver checks the point and computes its objective.
* The incumbent handler checks each best point at synchronization and
  the final point before release. Return missing constraints here.
* The node handler can separate globally valid cuts on the initial optimal
  LP relaxation at a node. Local bounds cannot justify a global cut.

Batches require sorted unique column indices, finite coefficients and at
least one violation above 1e-6. The application must establish validity and
complete separation. Each accepted batch starts a new tree and discards
the old cutoff and bound. The time budget includes earlier trees and
callback time. On a Rust session these rows persist. C and Python calls
use a private session. A callback error aborts the solve.

In Python, return `None` to continue, `True` to interrupt progress or a
sequence to propose an incumbent. The two separators return a list of
`(entries, lower, upper)` tuples or `None`. For example, given an integer
model where the first column must never exceed one, the following lazy
constraint enforces that rule.

```python
def check_limit(x, objective):
    if x[0] > 1 + 1e-6:
        return [([(0, 1.0)], -float("inf"), 1.0)]

result = model.solve_with_callback(incumbent=check_limit, seconds=60)
```

With the extension on PYTHONPATH, run
`python tests/callback_differential.py --count 10000` from the checkout
to check randomized delayed constraints against enumeration.

### Changing or removing constraints

Both session types support `change_row_bounds(i, lo, hi)` and
`remove_rows(rows)` in Rust and Python. The corresponding C functions are
`xepa_lp_change_row_bounds_v1`, `xepa_mip_change_row_bounds_v1`,
`xepa_lp_remove_rows_v1` and `xepa_mip_remove_rows_v1`. Row IDs are
zero-based in the current model. Pass a strictly increasing list for
deletion. Invalid batches leave the session intact. The surviving rows
remain in order and acquire consecutive IDs. Size price arrays for the
new row count. An LP session tries to pivot out deleted constraints and
can discard an unstable basis. A MILP session discards the previous bound
on a row relaxation or deletion and rechecks any candidate start.

### Sparse quadratic costs

Use `SparseHessian::from_upper` and `quadratic::solve_sparse` in Rust,
`xepa_solve_sparse_qp_v1` in C, or `model.solve_sparse_qp(ptr, index, value)`
in Python. Supply the upper triangle of Q once in zero-based CSC order.
The objective is `offset + c'x + x'Qx/2`. A cross term of `-x[0] * x[1]`
therefore uses an entry of `-1` at row 0 of column 1.

This interface supports continuous minimization. The constructor checks
diagonal dominance with upward rounding of the row sums, then tries
sparse interval elimination for the remaining connected components.
Ambiguous pivots in components of at most 96 variables can be resolved by
fraction-free integer arithmetic on the exact binary inputs. Fill and work
are bounded, so a rejected matrix may still be convex. Duplicate coordinates, nonfinite entries and lower-triangle
data are invalid. Sparse quadratic calls do not accept starts or callbacks.

For integer variables, use Rust `quadratic::solve_mixed_sparse`, C
`xepa_solve_sparse_miqp_v1` or Python `model.solve_sparse_miqp(ptr, index,
value, seconds=3600., gap=1e-4, threads=1)`. Columns with nonzero curvature
need finite bounds. The solver can check a bounded number of assignments
directly when fixing integers leaves independent continuous intervals.
A short branch-and-bound search on small models uses barrier relaxations,
outward-rounded tangent bounds and verified row contradictions. In the
general fallback, dominant Hessians use signed pair squares. Other certified
Hessians use a single epigraph for the full quadratic form. Each tangent
accounts for gradient rounding over the full column box.
The reported incumbent cost uses the original Q. A feasible status alone
does not establish the requested gap. No MIP prices or basis are returned.

The augmented barrier retains each coupling during symbolic analysis,
numeric updates and refinement. A stalled small solve can retry with a
fixed proximal system under the original deadline. Returned points must
pass checks on the original supporting LP. Run the planted tests from
the repository root with the Python extension installed.

```sh
python tests/sparse_qp_differential.py --count 100000
python tests/sparse_qp_differential.py --count 1000 --width 64
python tests/sparse_miqp_differential.py --count 30000
python tests/sparse_miqp_differential.py --polygon --count 30000
```

### Complete LP snapshots

Use `XepaLpSession::reload` or `xepa_lp_reload_v1` to supply a full
replacement LP when a caller cannot provide an edit list. Matching
coefficients on the shared rows allow bound and objective updates,
appended rows and trailing row deletion. A changed coefficient or
incompatible dimensions cause a cold rebuild. The Rust method returns
`true` for an incremental edit. The C function returns 0 for an edit, 1
for a rebuild and a negative value on error. A C reload also replaces
the options and requires a null start and callback. A compatible edit
can still require refactorization. Snapshot comparison costs at least
one matrix scan. Prefer explicit edits when they are available.

### Lorentz cones

Rust `solve_conic(model, &blocks, options)` and Python
`model.solve_socp(blocks, seconds=3600.)` minimize continuous linear
objectives with additional second-order cone constraints. Each block is
a sequence of zero-based column indices. For example, `[[0, 1, 2], [0, 3]]`
imposes both `x[0] >= hypot(x[1], x[2])` and `x[0] >= abs(x[3])`.
A negative cone coordinate still needs an appropriate column lower bound.

The solver uses homogeneous primal-dual directions, Nesterov–Todd scaling
and a sparse augmented system. It stores a dense triangular scaling block
per cone, so many small cones cost less memory than one large cone.
Prices use the original linear rows. Returned column prices are
`c - A' y`, including all cone and bound contributions. The API returns
no simplex basis. It checks the original constraints and a supporting LP
before reporting optimality. A failure to certify a translated problem
returns `Unresolved`. The low-level standard form API can also return an
outward-checked infeasibility certificate.

### Reusing commitment sessions across rounds

Each call to `xepa_mip_commitment_v1` charges model loading, session updates,
start validation and search against the request's time limit. The limit is
cooperative. An ongoing factorization or required result verification can
finish after expiry. A previously found point must pass current constraints
to survive a timeout. A feasible status alone does not certify the target gap.
Use `XEPA_UC_TIMING=1` to trace the stages on stderr.

Pass the same handle slot to `xepa_mip_commitment_v1` across rounds (or hold a
Rust `XepaMipSession` directly and apply incremental edits with `add_rows`,
`change_bounds`, `change_row_bounds`, and `set_hints`). Compatible row-suffix
updates are applied incrementally; layout changes rebuild the matrix while
preserving root relaxation memory and optional `xepa-uc` plugin memory.

If the caller supplies a checked feasible `start`, the session can evaluate
transferred root or guide dual prices on the full current model and finish
immediately when the freshly certified lower bound already closes the requested
gap. Application-specific incumbent repair across shifted column layouts
belongs in the caller rather than inside Xepa's general C ABI.

The stateless `xepa_solve_commitment_v1` entry point has no prior session
state. For a new independent study, destroy the handle and pass a fresh
null slot.
