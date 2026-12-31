"""Compare live row edits with independent cold HiGHS solves in model order."""

import argparse
import math

import highspy
import numpy as np
from xepa import Model


def sparse(a):
    j, i = np.nonzero(a.T)
    ptr = np.r_[0, np.bincount(j, minlength=a.shape[1]).cumsum()]
    return ptr.astype(np.int32), i.astype(np.int32), a[i, j]


def trial(h, seed):
    rng = np.random.default_rng(seed)
    m, n = map(int, rng.integers(4, 16, 2))
    maximize = bool(seed % 2)
    offset = float(rng.integers(-20, 20))
    cost = rng.integers(-5, 6, n).astype(float)
    x0 = rng.integers(-4, 5, n).astype(float)
    lower = x0 - rng.integers(0, 6, n)
    upper = x0 + rng.integers(0, 6, n)
    a = rng.integers(-6, 7, (m, n)).astype(float)
    a[rng.random(a.shape) < 0.6] = 0.
    lo = a @ x0 - rng.integers(0, 6, m)
    hi = a @ x0 + rng.integers(0, 6, m)
    lo[::3] = -np.inf
    hi[1::3] = np.inf
    s = Model(*sparse(a), cost, lower, upper, lo, hi, maximize=maximize, offset=offset).session()

    def check(stage):
        ptr, index, data = sparse(a)
        h.clearModel()
        ok = highspy.HighsStatus.kOk
        if (h.passModel(n, len(a), len(data), 1, -1 if maximize else 1, offset,
                        cost, lower, upper, lo, hi, ptr, index, data, np.zeros(n, np.int32)) != ok
                or h.run() != ok or h.getModelStatus() != highspy.HighsModelStatus.kOptimal):
            raise RuntimeError(f"Reference failed on seed {seed} during {stage}")
        r = s.solve()
        ref = h.getObjectiveValue()
        if r.status != "Optimal" or not math.isclose(r.objective, ref, abs_tol=1e-6, rel_tol=1e-8):
            raise ValueError(f"Seed {seed} during {stage} expected {ref}, got {r.status}, {r.objective}")
        x, y, z = map(np.asarray, (r.x, r.row_dual, r.col_dual))
        ax = a @ x
        sign = -1. if maximize else 1.
        if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(z).all()
                and np.allclose(cost, a.T @ y + z, atol=1e-6, rtol=1e-8)
                and abs(offset + cost @ x - ref) <= 1e-6):
            raise ValueError(f"Invalid primal or dual on seed {seed} during {stage}")
        for value, price, l, u in ((x, sign * z, lower, upper), (ax, sign * y, lo, hi)):
            if not (np.all(l <= value + 1e-6) and np.all(value <= u + 1e-6)
                    and np.all((price <= 1e-6) | (value <= l + 1e-6))
                    and np.all((price >= -1e-6) | (value >= u - 1e-6))):
                raise ValueError(f"Invalid bound or price on seed {seed} during {stage}")

    check("initial")
    i = rng.integers(m)
    lo[i] = hi[i] = a[i] @ x0
    s.change_row_bounds(i, lo[i], hi[i])
    check("equality")
    lo[i], hi[i] = -math.inf, math.inf
    s.change_row_bounds(i, lo[i], hi[i])
    check("free row")
    dropped = np.sort(rng.choice(m, size=m // 2, replace=False))
    extra, lhs, rhs = a[dropped], lo[dropped], hi[dropped]
    s.remove_rows(dropped)
    a, lo, hi = (np.delete(v, dropped, axis=0) for v in (a, lo, hi))
    check("remove")
    s.add_rows(*sparse(extra), lhs, rhs)
    a, lo, hi = (np.concatenate(pair) for pair in ((a, extra), (lo, lhs), (hi, rhs)))
    check("append")
    s.remove_rows(list(range(m)))
    s.add_rows(*sparse(a), lo, hi)
    check("replace")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1000)
    args = parser.parse_args()
    if args.count < 1 or args.start < 0:
        parser.error("use a nonnegative start and positive count")
    oracle = highspy.Highs()
    oracle.setOptionValue("output_flag", False)
    oracle.setOptionValue("threads", 1)
    for seed in range(args.start, args.start + args.count):
        trial(oracle, seed)
    print(f"Checked {args.count * 6} live LP solves from seed {args.start}")
