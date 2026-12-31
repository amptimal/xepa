"""Validate persistent MIP edits and cached optima against exhaustive enumeration."""

import argparse
import itertools
import math
import random
from collections import Counter

from xepa import Model


def dot(row, x):
    return sum(a * b for a, b in zip(row, x, strict=True))


def check_model(rng, trial, counts):
    size = rng.randint(3, 8)
    maximize = bool(trial % 2)
    offset = rng.randint(-12, 12)
    costs = [rng.randint(-9, 9) for _ in range(size)]
    rows = [[rng.randint(1, 5) for _ in range(size)]]
    upper = [1] * size
    rhs = [rng.randint(1, sum(rows[0]))]
    model = Model(
        list(range(size + 1)), [0] * size, rows[0], costs, [0] * size,
        upper, [-math.inf], rhs, domain=[2] * size, offset=offset, maximize=maximize,
    )
    session = model.mip_session()
    session.set_start([0.0] * size)
    points = list(itertools.product((0, 1), repeat=size))

    def feasible(x):
        return (
            len(x) == size and all(v in (0, 1) and v <= u for v, u in zip(x, upper, strict=True))
            and all(dot(row, x) <= b for row, b in zip(rows, rhs, strict=True))
        )

    def verify(operation):
        best = (max if maximize else min)(dot(costs, x) for x in points if feasible(x)) + offset
        result = session.solve(gap=0)
        if not (
            result.status == "Optimal"
            and feasible(result.x)
            and dot(costs, result.x) + offset == best
            and result.objective == best
            and abs(result.bound - best) <= 1e-6
        ):
            raise ValueError(f"Trial {trial} after {operation} expected {best}, got "
                             f"{result.status}, {result.objective}, {result.bound}, {result.x}")
        counts["checked"] += 1
        counts["zero_nodes"] += result.nodes == 0
        return result.x

    def add(row, b):
        rows.append(row)
        rhs.append(b)
        session.add_rows(list(range(size + 1)), [0] * size, row, [-math.inf], [b])

    point = verify("initial")
    row = [rng.randint(-3, 4) for _ in range(size)]
    add(row, max(0, dot(row, point)))
    verify("nonbinding restriction")
    j = rng.randrange(size)
    upper[j] = 0
    session.change_bounds(j, 0, 0)
    verify("fixing")
    upper[j] = 1
    session.change_bounds(j, 0, 1)
    verify("expansion")
    costs[j] = rng.randint(-12, 12)
    session.change_cost(j, costs[j])
    verify("objective")
    rows[0][j] = 0
    session.change_coeff(0, j, 0)
    verify("deletion")
    rows[0][j] = rng.randint(-6, 6)
    session.change_coeff(0, j, rows[0][j])
    verify("replacement")
    add([1] * size, rng.randint(0, size))
    verify("cardinality restriction")
    for b in (0, size):
        rhs[-1] = b
        session.change_row_bounds(2, -math.inf, b)
        verify("row bound")
    session.remove_rows([0, 2])
    rows[:] = rows[1:2]
    rhs[:] = rhs[1:2]
    verify("remove nonconsecutive constraints")
    session.remove_rows([0])
    rows.clear()
    rhs.clear()
    verify("empty matrix")
    add([1] * size, size // 2)
    verify("repopulate")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=149)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    rng = random.Random(args.seed)
    counts = Counter()
    for trial in range(args.count):
        check_model(rng, trial, counts)
    print(f"Seed {args.seed}, {args.count} editable models, {dict(counts)}")


if __name__ == "__main__":
    main()
