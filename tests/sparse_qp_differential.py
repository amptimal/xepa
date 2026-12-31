"""Planted strictly convex QPs with known primal and dual certificates."""

import argparse
import math
import sys
from collections import Counter

import numpy as np
from xepa import Model
from lp_session_differential import sparse


def check(seed, width, gram=False):
    rng = np.random.default_rng(seed)
    n = width or int(rng.integers(2, 14))
    m = int(rng.integers(0, n + 1))
    edges = np.triu(rng.integers(-3, 4, (n, n)), 1)
    edges[rng.random(edges.shape) > min(3 / n, .6)] = 0
    edges[0, 1] = 1 if seed % 2 else -1
    q = (edges + edges.T).astype(float)
    # Independent curvature of at least one in every direction makes
    # the planted minimizer unique, even with dependent active constraints.
    q[np.diag_indices(n)] = np.abs(q).sum(axis=0) + rng.integers(1, 5, n)
    if gram:
        # The first column of R has norm 1. Coupling it to a larger
        # column violates diagonal dominance even after adding I.
        edges[0, 1] *= 4
        factor = np.eye(n) + edges
        q = factor.T @ factor + np.eye(n)
        assert np.abs(q[0, 1:]).sum() > q[0, 0]
    a = rng.integers(-4, 5, (m, n)).astype(float)
    a[rng.random(a.shape) > min(6 / n, .75)] = 0
    x = rng.integers(-7, 8, n).astype(float)

    def bounds(v):
        price = rng.integers(-3, 4, len(v)).astype(float)
        lo = np.where(price > 0, v, v - rng.integers(1, 8, len(v)))
        hi = np.where(price < 0, v, v + rng.integers(1, 8, len(v)))
        lo[(price <= 0) & (rng.random(len(v)) < .4)] = -math.inf
        hi[(price >= 0) & (rng.random(len(v)) < .4)] = math.inf
        fixed = rng.random(len(v)) < .12
        lo[fixed], hi[fixed] = v[fixed], v[fixed]
        return lo, hi, price

    l, u, reduced = bounds(x)
    lhs, rhs, y = bounds(a @ x)
    c = a.T @ y + reduced - q @ x
    offset = float(rng.integers(-20, 21))
    expected = offset + c @ x + .5 * x @ q @ x
    model = Model(*sparse(a), c, l, u, lhs, rhs, offset=offset)
    r = model.solve_sparse_qp(*sparse(np.triu(q)))
    v, price, z = map(np.asarray, (r.x, r.row_dual, r.col_dual))
    if r.status != "Optimal":
        raise ValueError(f"status {r.status}")
    if not (np.allclose(v, x, atol=1e-6, rtol=0.)
            and np.allclose(q @ v + c, a.T @ price + z, atol=1e-6, rtol=0.)
            and math.isclose(expected, r.objective, abs_tol=1e-6, rel_tol=1e-8)
            and math.isclose(expected, r.bound, abs_tol=1e-6, rel_tol=1e-8)):
        raise AssertionError(f"Incorrect result on {seed}, expected {expected}, got {r.objective}, {v}, {x}")
    for t, d, low, high in ((v, z, l, u), (a @ v, price, lhs, rhs)):
        if not (np.all(low <= t + 1e-6) and np.all(t <= high + 1e-6)
                and np.all((d <= 1e-6) | (t <= low + 1e-6))
                and np.all((d >= -1e-6) | (t >= high - 1e-6))):
            raise AssertionError(f"Price or primal at seed {seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--width", type=int)
    parser.add_argument("--gram", action="store_true", help="plant a non-dominant Gram Hessian")
    args = parser.parse_args()
    if args.count < 1 or args.start < 0 or (args.width is not None and args.width < 2):
        parser.error("use a nonnegative seed, positive count and width of at least two")
    failures = Counter()
    for seed in range(args.start, args.start + args.count):
        try:
            check(seed, args.width, args.gram)
        except (ValueError, AssertionError) as error:
            failures[type(error).__name__] += 1
            if sum(failures.values()) <= 20:
                print(seed, error, file=sys.stderr)
    print(f"From {args.start}, {args.count} sparse quadratic trials, failures {dict(failures)}")
    sys.exit(int(bool(failures)))
