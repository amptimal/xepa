# Xepa alpha guide

The Rust crates, CLI and Python package all use version `0.1.0`. See the [quick start](../README.md) for interface scope and runnable examples. The [binding guide](../src/xepa-bindings/README.md) covers sessions, callbacks and model conventions.

## Read the result before using the point

| Binding status | What to do |
|---|---|
| `Optimal` | The solver reports the requested criterion met within numerical tolerances. Recompute the objective and check the original constraints before relying on it. |
| `Feasible` | A candidate is available. The requested optimality gap may still be open. |
| `Limit` | A resource or cancellation limit stopped the solve. Do not assume a usable point. |
| `Unresolved` | The solver could not establish a conclusion. Check model scaling and try an independent solve. |
| `Infeasible` or `Unbounded` | The solver reports no feasible point or no finite optimum, respectively. Check the model, objective sense and bounds. |

Check for errors first, including the C return code. Inspect the status even after a successful CLI exit. The CLI can report a search limit such as `TimeLimit` while retaining an incumbent. Check that a solution exists, has the current column count and contains finite values. Recheck integrality and feasibility against **all** edits. For a MIP, a finite best bound applies to that model and objective. It is a lower bound for minimization and an upper bound for maximization. A missing, infinite or NaN bound cannot establish a finite gap. Use duals only when supplied for a solved continuous problem. Fixed-schedule prices are conditional on that schedule.

Time limits use seconds. The default relative MIP gap is `1e-4` (0.01%). The native MIP search also has an absolute gap tolerance of `1e-8` in objective units. The Rust LP option `tolerance` defaults to `1e-8`. Algorithms use their own scaling and feasibility tests. A gap is separate from a row residual. Set `XEPA_MIP_PROGRESS=1` for tree progress on stderr.

## File input and integer models

Use linear MPS in fixed or free format, optionally compressed as `.mps.gz`. Use a single RHS, range and bounds set. The reader uses the first set of each kind. The first free row is the default objective. Put `OBJNAME` before `ROWS` to select another free row. An equality row with RHS b and range r spans the two endpoints b and b + r. Supply finite numbers and terminate the file with `ENDATA`. Unsupported sections such as `QMATRIX` are rejected. Use the binding APIs for quadratic and conic models.

For mixed-integer instances use `--algorithm mip` or `auto`. Explicit simplex, IPM and PDLP runs relax integrality by default. Their `--integer-handling lock` option fixes each integer variable to the smallest allowed integer when bounded below, otherwise the largest when bounded above, otherwise zero. An empty integer interval is infeasible. An optimum after locking applies only to those fixed choices. Binary domains are intersected with [0, 1] even when the supplied box is wider.

## Reproduce the checks

From a clean Git checkout, use the [build prerequisites](../README.md) and CPython 3.12. The release checks use Python 3.11+ standard library modules.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install 'maturin>=1.12,<2' numpy scipy highspy
cargo fmt --all -- --check
cargo fmt --manifest-path python/xepa/Cargo.toml -- --check
cargo clippy --locked --workspace --all-targets
cargo check --locked -p xepa-bindings --no-default-features --all-targets
cargo test --locked --workspace --no-fail-fast
python3 scripts/check_docs.py
sh scripts/test_release.sh
```

Run the last command in a disposable environment. It builds the committed revision in isolation, verifies all eight crates, builds a wheel from the source distribution and installs it for the binding and differential tests. To retain the verified files, pass an unused directory as the only argument, for example `sh scripts/test_release.sh dist/candidate`. Verify the bundle again with `python3 scripts/check_release.py dist/candidate` from the same clean revision.

## CLI output files

Use a distinct unused path for each output. Existing files are never overwritten. After a successful process exit, parse the single `Final:` line. Only read a requested file if its `point_file` or `basis_file` flag is true. A basis requires a successful simplex finish. A timeout can leave no usable point. Discard outputs on a process error, including any partial files from an I/O failure. Convert encoded EMPS files to standard MPS before solving.

## Report a wrong answer

Open an issue in the repository using the [wrong-answer template](../.github/ISSUE_TEMPLATE/wrong-answer.md). Include a small nonconfidential model, exact edits and an independently checked expected answer. Remove private data and credentials.
