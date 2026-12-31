# Xepa for Python

Xepa is a source-available Rust optimization solver with Python bindings for linear programs and warm-start sessions. Mixed-integer, quadratic and second-order cone solving are experimental. Check the returned status and verify feasibility before using a solution.

Install with `python -m pip install xepa`. Source builds require Rust 1.88 or newer, Cargo and a C compiler.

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

See the [binding guide](https://github.com/amptimal/xepa/blob/v0.1.0/src/xepa-bindings/README.md) for supported operations and limitations.

Xepa is licensed under PolyForm Noncommercial 1.0.0. Contact licensing@amptimal.com for a commercial license. The distribution includes LICENSE, NOTICE and COMMERCIAL-LICENSE.md.
