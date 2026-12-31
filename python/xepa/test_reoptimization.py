"""Exhaustively check edited six-switch dispatch models in both senses."""
from itertools import product
from random import Random
import unittest

from xepa import Model


class ReoptimizationTests(unittest.TestCase):
    def test_edits_match_enumeration(self):
        for seed in range(12):
            with self.subTest(seed=seed):
                self.check_sequence(seed, maximize=bool(seed % 2))

    def check_sequence(self, seed, maximize):
        rng = Random(seed)
        n, demand, offset = 6, 17, -7
        sign = -1 if maximize else 1
        capacity = [rng.randint(2, 10) for _ in range(n)]
        cost = [rng.randint(-3, 12) for _ in range(n)] + [5]
        inf = float("inf")
        session = Model(
            list(range(n + 2)), [0] * (n + 1), capacity + [1],
            [sign * c for c in cost], [0] * (n + 1), [1] * n + [60],
            [demand], [inf], domain=[2] * n + [0], maximize=maximize,
            offset=offset,
        ).mip_session()
        restricted = False
        for step in range(48):
            j = rng.randrange(n)
            if step % 6 == 0:
                demand = rng.randint(7, 28)
                session.change_row_bounds(0, demand, inf)
            elif step % 6 == 2:
                if restricted:
                    session.remove_rows([1])
                else:
                    session.add_rows(list(range(n + 1)) + [n], [0] * n,
                                     [1.] * n, [0.], [3.])
                restricted = not restricted
            elif step % 6 == 4:
                capacity[j] = rng.randint(2, 10)
                session.change_coeff(0, j, capacity[j])
            else:
                cost[j] = rng.randint(-3, 12)
                session.change_cost(j, sign * cost[j])

            # The last column can cover all unmet demand at a positive
            # marginal cost. Its optimal value follows from the switches.
            def dispatch(x):
                shortfall = demand - sum(a * b for a, b in zip(capacity, x))
                return (sum(c * b for c, b in zip(cost, x))
                        + cost[n] * max(0, shortfall))

            best = min(dispatch(x) for x in product((0, 1), repeat=n)
                       if not restricted or sum(x) <= 3)
            answer = session.solve(gap=0)
            self.assertEqual(answer.status, "Optimal", step)
            self.assertAlmostEqual(answer.objective, offset + sign * best, msg=step)
            self.assertAlmostEqual(answer.bound, answer.objective, msg=step)
            pricing = session.price_commitment()
            self.assertEqual(pricing.status, "Optimal", step)
            self.assertAlmostEqual(pricing.objective, answer.objective, msg=step)
            self.assertEqual(pricing.x[:n], answer.x[:n], step)

    def test_commitment_expiry_after_sparse_edit(self):
        # A tiny positive limit exercises the initial expiry branch. A point
        # may survive expiry only if it satisfies the edited model.
        for edit, optimum in (("coefficient", 2), ("add", 7), ("delete", 0)):
            with self.subTest(edit=edit):
                s = Model([0, 1, 2], [0, 0], [1, 1], [1, 2], [0, 0], [3, 4],
                          [4], [4], domain=[1, 1]).mip_session()
                self.assertEqual(s.solve().x, [3, 1])
                if edit == "coefficient":
                    s.change_coeff(0, 0, 2)
                elif edit == "add":
                    s.add_rows([0, 1, 1], [0], [1], [0], [1])
                else:
                    s.remove_rows([0])
                answer = s.solve_commitment(seconds=1e-9)
                if answer.x:
                    x, y = answer.x
                    if edit == "coefficient":
                        self.assertEqual(2 * x + y, 4)
                    elif edit == "add":
                        self.assertEqual(x + y, 4)
                        self.assertLessEqual(x, 1)
                else:
                    self.assertEqual(answer.status, "Limit")
                self.assertEqual(s.solve_commitment().objective, optimum)

    def test_binary_domain_with_loose_bounds(self):
        p = Model([0, 1], [0], [1], [1], [0], [10], [0], [5], domain=[2], maximize=True)
        self.assertEqual(p.solve().x, [1])
        with self.assertRaises(ValueError):
            p.mip_session().set_start([5])
