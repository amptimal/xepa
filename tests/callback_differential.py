"""Compare callback separation, restarts and cutoffs with exhaustive enumeration.

Run with the compiled xepa extension on PYTHONPATH. The target is a binary
knapsack with two delayed cardinality constraints. Every feasible point of
the target obeys both rows, including when submitted as cuts at a node.
"""

import argparse
import itertools
import math
import random
from collections import Counter

from xepa import Model


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def check_case(rng, trial, events):
    size = rng.randrange(3, 10)
    costs = [rng.randint(-13, 13) for _ in range(size)]
    maximize = trial % 2 == 1
    offset = rng.randint(-10, 10)
    weights = [rng.randint(1, 9) for _ in range(size)]
    capacity = rng.randrange(1, sum(weights))
    limits = [(size, rng.randint(1, size - 1)), (size - 1, rng.randint(1, size - 1))]
    model = Model(
        list(range(size + 1)), [0] * size, weights, costs, [0] * size, [1] * size,
        [-math.inf], [capacity], domain=[2] * size, offset=offset, maximize=maximize,
    )

    def separate(x):
        for length, limit in limits:
            if sum(x[:length]) > limit + 1e-6:
                events["rows"] += 1
                return [([(j, 1.0) for j in range(length)], -math.inf, limit)]
        return []

    def node(x):
        events["node"] += 1
        return separate(x) if trial % 3 == 0 else []

    def incumbent(x, objective):
        events["incumbent"] += 1
        if abs(objective - dot(costs, x) - offset) > 1e-7:
            raise ValueError(f"Trial {trial} reported an incorrect incumbent cost")
        return separate(x)

    def progress(_seconds, count, _objective, _bound):
        events["progress"] += 1
        return [0.0] * size if count == 0 else None

    def feasible(x):
        return (
            len(x) == size
            and all(v in (0, 1) for v in x)
            and dot(weights, x) <= capacity
            and all(sum(x[:length]) <= limit for length, limit in limits)
        )

    result = model.solve_with_callback(
        incumbent=incumbent, node_lp=node, progress=progress, threads=trial % 2 + 1, gap=0,
    )
    optimum = (max if maximize else min)(
        offset + dot(costs, x) for x in itertools.product((0, 1), repeat=size) if feasible(x)
    )
    if not (
        result.status == "Optimal"
        and feasible(result.x)
        and abs(result.objective - optimum) <= 1e-6
        and abs(offset + dot(costs, result.x) - optimum) <= 1e-6
        and abs(result.bound - optimum) <= 1e-6
    ):
        raise ValueError(f"Trial {trial} expected {optimum}, got {result.status} "
                         f"with objective {result.objective} and bound {result.bound}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=727)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    rng = random.Random(args.seed)
    events = Counter()
    for trial in range(args.count):
        check_case(rng, trial, events)
    print(f"Checked {args.count} MILPs with seed {args.seed} and events {dict(events)}")


if __name__ == "__main__":
    main()
