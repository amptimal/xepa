# Xepa

[![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm%20NC%201.0.0-blue)](LICENSE)

**Xepa 0.1.0** is a source-available mathematical optimization solver written in Rust. Start with continuous linear programs, basis reuse and repeated solves. The APIs and file reader can change during the alpha.

## Alpha scope

| Capability | CLI | Rust | Python | C |
|---|---|---|---|---|
| Continuous LP | MPS, gzip | Yes | Yes | Yes |
| Persistent LP and MIP sessions | No | Yes | Yes | Yes |
| Experimental MILP and unit commitment | MILP | Yes | Yes | Yes |
| Experimental convex QP and MIQP | No | Yes | Yes | Yes |
| Experimental second-order cones | No | Yes | Yes | No |

General MILP search can stall on difficult instances. Commitment pricing evaluates a fixed schedule. Reoptimize to reconsider the schedule. Apple Metal acceleration is experimental. Check results independently before relying on them, particularly for integer models and poorly scaled inputs. See the [alpha guide](docs/release.md) for statuses, tolerances, reproducible checks and how to report a wrong answer.

Commercial use requires a separate license from Amptimal LLC. See [LICENSE](LICENSE), [commercial terms](COMMERCIAL-LICENSE.md) and [third-party materials](THIRD_PARTY.md).

## Workspace Layout

| Crate / Package | Role |
|---|---|
| `src/xepa-core` | Problem representation, CSC/CSR sparse matrices, MPS parser, equilibration, interval certificates, concurrent orchestrator |
| `src/xepa-presolve` | Bound tightening, probing, clique/implication graphs, dominance, aggregation, exact reductions, and postsolve recovery |
| `src/xepa-simplex` | Sparse dual/primal simplex, Markowitz/Forrest-Tomlin/hypersparse LU, Devex & steepest-edge pricing, quotient folding & lifting, crossover, warm-start `LpSession` |
| `src/xepa-ipm` | Boxed, homogeneous self-dual, and augmented interior-point methods, supernodal Cholesky, multilevel ordering, FGMRES/PCG refinement, sparse QP, and SOCP (Lorentz cones) |
| `src/xepa-mip` | Parallel branch-and-cut MILP solver (GMI, cMIR, cover, clique, capacity, row MIR, and transition cuts; conflict learning; symmetry/orbitopes; diving/RINS/polish heuristics; Benders & lazy callbacks; subtree stealing; `DomainPlugin` interface) |
| `src/xepa-uc` | Optional temporal unit-commitment domain plugin (primal guides, Lagrangian path pricing, and schedule memory; enabled via `uc` feature) |
| `src/xepa-gpu` | First-order PDLP/PDHG solver on CPU and Apple Metal GPU shaders |
| `src/xepa-bindings` | `xepa-solve` CLI, high-level Rust API, and C ABI (`include/xepa_c.h`) |
| `python/xepa` | PyO3/maturin Python package (`import xepa`) |

## Quick Start

### Build & CLI (`xepa-solve`)

Use Rust **1.88 or newer** with Cargo (edition 2024), a C compiler and a linker. On macOS install Xcode Command Line Tools with `xcode-select --install`. On Ubuntu install `build-essential`. Run these commands from the source root.

```bash
cargo build --locked --release -p xepa-bindings --lib --bin xepa-solve
./target/release/xepa-solve --help
```

Both examples ship in the source archive. Supply standard MPS or gzipped MPS. Convert encoded EMPS files before loading them.

For automation, read the single `Final:` record after a successful exit. Use fresh, distinct paths for `--solution-file` and `--basis-file`. The fields `point_file=true` and `basis_file=true` identify files written by this run. A zero exit code can also indicate infeasibility or a time limit.

```bash
# Minimize -x with 5 <= x <= 8. Expect Optimal with objective -8.
./target/release/xepa-solve src/xepa-bindings/tests/mps/range-pos.mps --algorithm auto --threads 2 --crossover

# Four-variable MILP. Expect Optimal with objective -3.75.
./target/release/xepa-solve src/xepa-bindings/tests/mps/gmi-cancellation.mps --algorithm mip --threads 1 --mip-rel-gap 1e-4
```

### Rust

For an application beside a checkout named `xepa`, add this line to the application's `[dependencies]` in `Cargo.toml`. Adjust the path to your source directory.

```toml
xepa-bindings = { path = "../xepa/src/xepa-bindings" }
```

Save this as `src/main.rs` in the application and run `cargo run --release`. The expected objective is 5.

```rust
use xepa_bindings::{CscMatrix, Integrality, ObjSense, XepaModel, XepaOptions, solve};

fn main() -> Result<(), String> {
    let model = XepaModel {
        name: "example".into(),
        num_cols: 2,
        num_rows: 1,
        a_matrix: CscMatrix::from_raw(vec![0, 1, 2], vec![0, 0], vec![1.0, 1.0], 1, 2),
        cost: vec![1.0, 2.0],
        col_lower: vec![0.0, 0.0],
        col_upper: vec![3.0, 4.0],
        row_lower: vec![4.0],
        row_upper: vec![4.0],
        offset: 0.0,
        sense: ObjSense::Minimize,
        integrality: vec![Integrality::Continuous; 2],
        col_names: vec![],
        row_names: vec![],
    };

    let sol = solve(model, XepaOptions::default(), None, None)?;
    println!("status={:?} objective={}", sol.status, sol.objective);
    Ok(())
}
```

### Python

Use CPython 3.10 or newer with pip and the native build tools above. The build installs maturin automatically. The example prints objective 5, then 8 after the cost edit.

```bash
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install ./python/xepa
```

```python
from xepa import Model

# Minimize x0 + 2*x1 subject to x0 + x1 == 4, 0 <= x0 <= 3, 0 <= x1 <= 4
model = Model(
    ptr=[0, 1, 2],
    index=[0, 0],
    value=[1.0, 1.0],
    cost=[1.0, 2.0],
    lower=[0.0, 0.0],
    upper=[3.0, 4.0],
    row_lower=[4.0],
    row_upper=[4.0],
)
sol = model.solve()
print(sol.status, sol.objective, sol.x, sol.row_dual)

# Persistent warm-start LP session
session = model.session()
session.solve()
session.change_cost(0, 3.0)
revised = session.solve()
print(revised.objective)
```

### C ABI

The C header is at [`src/xepa-bindings/include/xepa_c.h`](src/xepa-bindings/include/xepa_c.h). Build `libxepa_bindings` and compile the C test suite:

```bash
cargo build --locked --release -p xepa-bindings --lib
clang -std=c11 -Wall -Wextra -Werror \
  -Isrc/xepa-bindings/include src/xepa-bindings/tests/native.c \
  -Ltarget/release -lxepa_bindings -Wl,-rpath,"$PWD/target/release" \
  -o target/native-c-test
./target/native-c-test
```

See [`src/xepa-bindings/README.md`](src/xepa-bindings/README.md) for the full C, Rust, and Python session, callback, QP/MIQP, and SOCP APIs.

## Testing

```bash
# Full Rust workspace tests
cargo test --locked --workspace

# Format & lint
cargo fmt --all -- --check
cargo fmt --manifest-path python/xepa/Cargo.toml -- --check
cargo clippy --locked --workspace --all-targets

# Python bindings tests (with xepa installed)
python3 -m unittest discover -s python/xepa
```

See the [release checks](docs/release.md) for the package tests.

## License

Xepa is source-available under the [PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use requires a separate license from Amptimal LLC — see [COMMERCIAL-LICENSE.md](COMMERCIAL-LICENSE.md).
