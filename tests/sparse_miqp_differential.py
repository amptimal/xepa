"""Check bounded signed sparse MIQPs by enumeration and face minimization."""

import argparse
import itertools
import math
from collections import Counter

import numpy as np
from xepa import Model
from lp_session_differential import sparse


def polygon_minimum(h, c, a, lhs, rhs):
    """Minimize over a bounded polygon, including segments and singletons."""
    # Include the box itself in the halfspaces to bound each edge.
    rows = np.vstack((a, -a, np.eye(2), -np.eye(2)))
    bounds = np.r_[rhs, -lhs, np.full(4, 2.)]
    best = math.inf

    def consider(z):
        nonlocal best
        if np.all(rows @ z <= bounds + 1e-10):
            best = min(best, c @ z + .5 * z @ h @ z)

    # A singular Hessian has a boundary minimizer even if an interior
    # optimum exists. The generated coefficients are small integers.
    if np.linalg.det(h) > 1e-9:
        consider(np.linalg.solve(h, -c))
    for row, bound in zip(rows, bounds):
        if not np.any(row):
            continue
        anchor = row * (bound / (row @ row))
        step = np.array([-row[1], row[0]])
        rate = rows @ step
        slack = bounds - rows @ anchor
        if np.any((rate == 0) & (slack < -1e-10)):
            continue
        lo = np.max(slack[rate < 0] / rate[rate < 0])
        hi = np.min(slack[rate > 0] / rate[rate > 0])
        if lo > hi + 1e-10:
            continue
        d = step @ h @ step
        slope = step @ (c + h @ anchor)
        t = -slope / d if d else (hi if slope < 0 else lo)
        consider(anchor + min(hi, max(lo, t)) * step)
    return best


def optimum(q, c, offset, a, lhs, rhs, integers):
    best = math.inf
    for z in itertools.product(range(-1, 3), repeat=integers):
        x = np.array(z, dtype=float)
        if len(c) - integers == 2:
            r = a[:, :-2] @ x
            v = polygon_minimum(q[-2:, -2:], c[-2:] + q[-2:, :-2] @ x,
                                a[:, -2:], lhs - r, rhs - r)
            best = min(best, offset + c[:-2] @ x + .5 * x @ q[:-2, :-2] @ x + v)
            continue
        if integers < len(c):
            v = a[:, -1]
            r = a[:, :-1] @ x
            lo, hi = -2., 2.
            for w, l, u in zip(v, lhs - r, rhs - r):
                if w > 0:
                    lo, hi = max(lo, l / w), min(hi, u / w)
                elif w < 0:
                    lo, hi = max(lo, u / w), min(hi, l / w)
                elif l > 0 or u < 0:
                    lo, hi = 1., 0.
                    break
            if lo > hi:
                continue
            slope = c[-1] + q[-1, :-1] @ x
            d = q[-1, -1]
            y = -slope / d if d else (hi if slope < 0 else lo)
            x = np.append(x, min(hi, max(lo, y)))
        elif np.any(a @ x < lhs) or np.any(a @ x > rhs):
            continue
        best = min(best, offset + c @ x + .5 * x @ q @ x)
    return best


def check(seed, polygon):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    if polygon:
        n = max(3, n)
    k = n - (2 if polygon else seed % 2)
    m = int(rng.integers(0, n + 2))
    edges = np.triu(rng.integers(-2, 3, (n, n)), 1)
    edges[0, 1] = -1 if seed % 4 < 2 else 1
    if polygon:
        edges[-2, -1] = -1 if seed % 2 else 1
    q = (edges + edges.T).astype(float)
    q[np.diag_indices(n)] = np.abs(q).sum(axis=0) + rng.integers(0, 3, n)
    a = rng.integers(-3, 4, (m, n)).astype(float)
    center = a @ rng.integers(-1, 3, n)
    lhs = center - rng.integers(0, 5, m)
    rhs = center + rng.integers(0, 5, m)
    c = rng.integers(-6, 7, n).astype(float)
    offset = float(rng.integers(-10, 11))
    lo = np.full(n, -1.)
    lo[k:] = -2.
    hi = np.full(n, 2.)
    expected = optimum(q, c, offset, a, lhs, rhs, k)
    model = Model(*sparse(a), c, lo, hi, lhs, rhs, offset=offset,
                  domain=[1] * k + [0] * (n - k))
    r = model.solve_sparse_miqp(*sparse(np.triu(q)), seconds=2., gap=0.)
    x = np.asarray(r.x)
    tol = 1.e-6
    if not (r.status == "Optimal" and len(x) == n
            and np.all(np.abs(x[:k] - np.rint(x[:k])) <= tol)
            and np.all(lo - tol <= x) and np.all(x <= hi + tol)
            and np.all(lhs - tol <= a @ x) and np.all(a @ x <= rhs + tol)
            and abs(r.objective - expected) <= tol
            and abs(r.bound - expected) <= tol
            and abs(r.objective - (offset + c @ x + .5 * x @ q @ x)) <= tol
            and not r.row_dual and not r.col_dual):
        raise AssertionError(f"{r.status} expected={expected} got={r.objective} "
                             f"bound={r.bound} x={x}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--polygon", action="store_true",
                        help="Use two coupled continuous columns and an independent edge oracle.")
    args = parser.parse_args()
    failures = Counter()
    for seed in range(args.start, args.start + args.count):
        try:
            check(seed, args.polygon)
        except (ValueError, RuntimeError, AssertionError) as exc:
            failures[type(exc).__name__] += 1
            print(seed, exc, flush=True)
    print(f"{args.count} sparse MIQPs, failures={dict(failures)}")
    raise SystemExit(bool(failures))
