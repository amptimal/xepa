import unittest

from xepa import Model


def allocation(cost=(1., 2.), **kwargs):
    return Model([0, 1, 2], [0, 0], [1., 1.], cost, [0., 0.], [3., 4.],
                 [4.], [4.], **kwargs)


class NativeTests(unittest.TestCase):
    def test_socp_shared_and_repeated_coordinates(self):
        inf = float("inf")
        p = Model([0, 0, 1, 2], [0, 1], [1., 1.], [1., 0., 0.],
                  [0., -inf, -inf], [inf] * 3, [3., -4.], [3., -4.])
        for blocks, value in (([[0, 1], [0, 2]], 4.),
                              ([[0, 1, 2], [0, 1, 2]], 5.),
                              ([[0, 1, 1, 2]], 34. ** .5)):
            result = p.solve_socp(blocks)
            self.assertEqual(result.status, "Optimal")
            self.assertAlmostEqual(result.objective, value, places=6)
            self.assertAlmostEqual(result.bound, value, places=6)

    def test_socp_original_units(self):
        inf = float("inf")
        p = Model([0, 0, 1, 2], [0, 1], [1., 1.], [1., 0., 0.],
                  [-1., -inf, -inf], [inf, inf, inf], [3., -4.], [3., -4.], offset=7.)
        result = p.solve_socp([[0, 1, 2]])
        self.assertEqual(result.status, "Optimal")
        self.assertAlmostEqual(result.objective, 12., places=6)
        self.assertAlmostEqual(result.bound, 12., places=6)
        self.assertAlmostEqual(result.row_dual[0], .6, places=4)
        self.assertAlmostEqual(result.row_dual[1], -.8, places=4)
        self.assertEqual(p.solve_socp([[0, 1]], seconds=0.).status, "Limit")
        with self.assertRaises(ValueError):
            p.solve_socp([[0, 3]])

    def test_mip_callbacks_and_rejected_points(self):
        events = []
        model = allocation(domain=[1, 0])

        def lazy(x, objective):
            self.assertAlmostEqual(x[0] + 2 * x[1], objective)
            events.append(objective)
            if x[0] > 1:
                return [([(0, 1.)], -float("inf"), 1.)]

        points = []
        result = model.solve_with_callback(incumbent=lazy, node_lp=points.append,
                                           start=[3., 1.], threads=2)
        self.assertTrue(points)
        self.assertEqual((events[0], events[-1]), (5., 7.))
        self.assertEqual(result.status, "Optimal")
        self.assertAlmostEqual(result.objective, 7.)
        self.assertAlmostEqual(model.solve().objective, 5.)

    def test_mip_progress_and_errors(self):
        model = allocation(domain=[1, 1])
        result = model.solve_with_callback(progress=lambda *_: [3., 1.])
        self.assertAlmostEqual(result.objective, 5.)
        stop = model.solve_with_callback(progress=lambda *_: True, start=[3., 1.])
        self.assertEqual(stop.status, "Feasible")
        for event in ("progress", "incumbent", "node_lp"):
            with self.subTest(event=event), self.assertRaises(ZeroDivisionError):
                model.solve_with_callback(**{event: lambda *_: 1 / 0})
        with self.assertRaises(ValueError):
            model.solve_with_callback(progress=lambda *_: [float("nan"), 1.])

    def test_commitment_pricing(self):
        s = allocation(domain=[1, 0]).mip_session()
        with self.assertRaises(ValueError):
            s.price_commitment()
        mip = s.solve_commitment()
        self.assertEqual(mip.objective, 5.)
        price = s.price_commitment()
        self.assertEqual(price.row_dual, [2.])
        s.change_row_bounds(0, 4.25, 4.25)
        changed = s.price_commitment()
        self.assertAlmostEqual(changed.objective, 5.5)
        self.assertEqual(changed.iterations, 0)
        self.assertEqual(s.pricing_reuses, 1)
        self.assertAlmostEqual(s.solve().objective, 5.5)

    def test_persistent_mip(self):
        model = allocation(domain=[1, 1])
        s = model.mip_session()
        s.set_start([3., 1.])
        self.assertEqual(s.solve().objective, 5.)
        s.change_bounds(1, 1., 4.)
        self.assertEqual(s.solve().nodes, 0)
        s.add_rows([0, 1, 1], [0], [1.], [0.], [1.])
        self.assertEqual(s.solve().objective, 7.)
        s.change_coeff(1, 0, 0.5)
        self.assertEqual(s.solve().objective, 6.)
        s.change_cost(0, 3.)
        self.assertEqual(s.solve().objective, 8.)
        with self.assertRaises(ValueError):
            s.add_rows([0, 2, 2], [0, 0], [1., 2.], [0.], [1.])
        self.assertEqual(model.solve().objective, 5.)

    def test_sparse_miqp_empty_child_row(self):
        # The continuous relaxation has x > 1. Branching up fixes x=2
        # and leaves a violated constant row. The other branch is feasible.
        p = Model([0, 3, 5, 7], [0, 1, 2, 1, 2, 1, 2], [-2., 3., -2., 1., -2., 2., 3.],
                  [-3., -3., 1.], [-1., -2., -2.], [2.] * 3, [-3., 0., -3.],
                  [2., 8., 1.], domain=[1, 0, 0], offset=-10.)
        r = p.solve_sparse_miqp([0, 1, 3, 6], [0, 0, 1, 0, 1, 2],
                                [5., -1., 4., -2., -1., 3.], gap=0.)
        self.assertEqual(r.status, "Optimal")
        self.assertAlmostEqual(r.x[0], 1.)
        self.assertAlmostEqual(r.objective, -291. / 22.)
        self.assertAlmostEqual(r.bound, r.objective)

    def test_sparse_miqp(self):
        p = allocation(cost=(0., 0.), domain=[1, 0])
        q = ([0, 1, 3], [0, 0, 1], [2., -1., 2.])
        r = p.solve_sparse_miqp(*q, gap=0.)
        self.assertEqual(r.status, "Optimal")
        self.assertAlmostEqual(r.objective, 4.)
        self.assertAlmostEqual(r.bound, 4.)
        self.assertAlmostEqual(r.x[0], 2.)
        self.assertEqual(p.solve_sparse_miqp(*q, seconds=0.).status, "Limit")
        with self.assertRaises(ValueError):
            p.solve_sparse_miqp(q[0], q[1], [1., 2., 1.])

    def test_sparse_qp(self):
        args = ([0, 1, 3], [0, 0, 1], [2., -1., 2.])
        p = allocation(cost=(0., 0.))
        r = p.solve_sparse_qp(*args)
        self.assertEqual(r.status, "Optimal")
        self.assertAlmostEqual(r.objective, 4.)
        self.assertAlmostEqual(r.row_dual[0], 2.)
        self.assertEqual(p.solve_sparse_qp(*args, seconds=0.).status, "Limit")
        with self.assertRaises(ValueError):
            allocation(domain=[1, 1]).solve_sparse_qp(*args)
        with self.assertRaises(ValueError):
            p.solve_sparse_qp(args[0], args[1], [2., 3., 2.])

    def test_row_edits(self):
        for s in (allocation().session(), allocation(domain=[1, 0]).mip_session()):
            s.add_rows([0, 1, 1], [0], [1.], [0.], [1.])
            self.assertAlmostEqual(s.solve().objective, 7.)
            with self.assertRaises(ValueError):
                s.change_row_bounds(1, 2., 1.)
            for invalid in ([0, 0], [1, 0], [0, 2]):
                with self.assertRaises(ValueError):
                    s.remove_rows(invalid)
            s.remove_rows([])
            s.change_row_bounds(1, 0., 2.)
            self.assertAlmostEqual(s.solve().objective, 6.)
            s.remove_rows([1])
            self.assertAlmostEqual(s.solve().objective, 5.)
            s.remove_rows([0])
            self.assertAlmostEqual(s.solve().objective, 0.)

    def test_reoptimize(self):
        model = allocation()
        lp = model.session()
        first = lp.solve()
        self.assertEqual(first.status, "Optimal")
        self.assertEqual(first.row_dual, [2.])
        lp.change_bounds(0, 0., 2.)
        self.assertAlmostEqual(lp.solve().objective, 6.)
        lp.add_rows([0, 1, 1], [0], [1.], [0.], [1.])
        self.assertAlmostEqual(lp.solve().objective, 7.)
        self.assertAlmostEqual(model.solve().objective, 5.)

    def test_basis_interchange(self):
        lp = allocation().session()
        self.assertIsNone(lp.get_basis())
        lp.solve()
        c, r = lp.get_basis()
        self.assertEqual((list(c), list(r)), ([2, 0], [3]))
        other = allocation().session()
        other.set_basis(c, r)
        for bad in ([2], [2, 99], [0, 0], [4, 0]):
            with self.assertRaises(ValueError):
                other.set_basis(bad, r)
            self.assertEqual(other.get_basis(), (c, r))
        self.assertEqual(other.solve().iterations, 0)
        other.add_rows([0, 1, 1], [0], [1.], [0.], [1.])
        with self.assertRaises(ValueError):
            other.set_basis(c, r)
        self.assertAlmostEqual(other.solve().objective, 7.)
        self.assertEqual(other.get_basis()[1][1], 2)

    def test_integer_domain(self):
        model = allocation(domain=[1, 1], maximize=True, offset=-2.)
        self.assertEqual(model.solve(start=[3., 1.]).objective, 6.)
        with self.assertRaises(ValueError):
            model.session()

    def test_diagonal(self):
        model = allocation([0., 0.])
        result = model.solve(diagonal=[1., 3.])
        self.assertAlmostEqual(result.objective, 6.)
        with self.assertRaises(ValueError):
            model.solve(diagonal=[1., -1.])

    def test_mixed_quadratic(self):
        model = allocation([0., 0.], domain=[1, 0])
        result = model.solve(diagonal=[1., 3.])
        self.assertEqual(result.status, "Optimal")
        self.assertAlmostEqual(result.objective, 6.)
        self.assertEqual(result.row_dual, [])

    def test_bad_dimensions(self):
        with self.assertRaises(ValueError):
            allocation(domain=[1])
        with self.assertRaises(ValueError):
            allocation().session().add_rows([0], [], [], [0.], [0.])
