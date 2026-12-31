"""Public API regressions from the alpha review."""
import math
import unittest

from xepa import Model


class ReleaseRegressions(unittest.TestCase):
    def test_small_on_off_cost(self):
        for scale in (1., 100.):
            for fixed in (.00126, .00124):
                for options in ({}, {"gap": 0.}, {"threads": 4}):
                    model = Model([0, 1, 2], [0, 0], [1., -1.], [-.05 * scale, fixed * scale],
                                  [0., 0.], [1., 1.], [-1.], [0.], domain=[0, 2])
                    for result in (model.solve(diagonal=[scale, 0.], **options),
                                   model.solve_sparse_miqp([0, 1, 1], [0], [scale], **options)):
                        with self.subTest(scale=scale, fixed=fixed, options=options):
                            self.assertIn(result.status, ("Optimal", "Feasible"))
                            if fixed > .00125:
                                self.assertEqual(result.status, "Optimal")
                                self.assertEqual(result.x, [0., 0.])
                                self.assertEqual(result.objective, 0.)
                            else:
                                self.assertEqual(result.x[1], 1.)
                                self.assertLess(result.objective, 0.)
                            if result.status == "Optimal":
                                gap = options.get("gap", 1e-4)
                                self.assertLessEqual(result.bound, result.objective)
                                self.assertLessEqual(result.objective - result.bound,
                                                     max(1e-8, gap * abs(result.objective)))

    def test_separable_gap(self):
        n = 1000
        model = Model([0] * (n + 1), [], [], [-1000.] * n, [0.] * n, [1.] * n,
                      [], [], domain=[2] * n)
        result = model.solve(diagonal=[1000.] * n, gap=0.)
        self.assertIn(result.status, ("Optimal", "Feasible"))
        self.assertEqual(result.objective, -500000.)
        if result.status == "Optimal":
            self.assertLessEqual(abs(result.objective - result.bound), 1e-8)

    def test_fixed_activity_and_cached_points(self):
        small = [.125 + 2**-27] * 512
        for a in ([2**26] + small + [-2**26], [2**26, -2**26] + small):
            n = len(a)
            ptr, rows = list(range(n + 1)), [0] * n
            total = math.fsum(a)
            self.assertEqual(total, 64 + 2**-18)
            for domain in (0, 2):
                for sign in (1, -1):
                    lower, upper = (-math.inf, 64.) if sign == 1 else (-64., math.inf)
                    model = Model(ptr, rows, [sign * v for v in a], [0.] * n, [1.] * n,
                                  [1.] * n, [lower], [upper], domain=[domain] * n)
                    result = model.solve()
                    self.assertEqual(result.status, "Infeasible")
                    self.assertFalse(result.x)
                    if domain:
                        callback = model.solve_with_callback(progress=lambda *_: False)
                        self.assertEqual(callback.status, "Infeasible")
                        self.assertFalse(callback.x)
            for method in ("solve", "solve_commitment"):
                for edit in ("add", "tighten"):
                    session = Model([0] * (n + 1), [], [], [0.] * n, [1.] * n, [1.] * n,
                                    [], [], domain=[2] * n).mip_session()
                    if edit == "tighten":
                        session.add_rows(ptr, rows, a, [-math.inf], [total])
                    self.assertEqual(session.solve().status, "Optimal")
                    if edit == "tighten":
                        session.change_row_bounds(0, -math.inf, 64.)
                    else:
                        session.add_rows(ptr, rows, a, [-math.inf], [64.])
                    for _ in range(2):
                        result = getattr(session, method)()
                        self.assertEqual(result.status, "Infeasible")
                        self.assertFalse(result.x)
                    session.change_row_bounds(0, -math.inf, total)
                    self.assertEqual(session.solve().status, "Optimal")

    def test_fixed_objective(self):
        model = Model([0] * 4, [], [], [1e16, 1., -1e16], [1.] * 3, [1.] * 3, [], [])
        result = model.solve()
        self.assertEqual(result.status, "Optimal")
        self.assertEqual(result.objective, 1.)

    def test_one_ulp_inversion(self):
        above = math.nextafter(1., math.inf)
        with self.assertRaises(ValueError):
            Model([0, 0], [], [], [1.], [above], [1.], [], [])
        with self.assertRaises(ValueError):
            Model([0, 1], [0], [1.], [1.], [0.], [2.], [above], [1.])
        fixed = Model([0, 0], [], [], [1.], [1.], [1.], [], [])
        self.assertEqual(fixed.solve(diagonal=[1.]).x, [1.])
