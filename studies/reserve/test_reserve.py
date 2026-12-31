"""Receiver-independent price, schedule, calibration and audit tests."""
import unittest
from itertools import product

import numpy as np
from studies.online_budget import review
from . import run
from .fit import member, predict, scale, static_cut
from .price import prices, requests, STATES, LIMIT


class ReserveTests(unittest.TestCase):
    def test_opportunity_cost(self):
        # With two slots there is only one affordable repair. Reserving it is
        # worth the next failure probability times its mean recovery chance.
        grid = prices([.2, .8], slots=2)
        self.assertAlmostEqual(grid[0,0], (6/25)*.5, places=6)
        np.testing.assert_array_equal(grid[1:], 0.)
        self.assertEqual(prices([1.], slots=1)[0,0], 0.)
        for data in ([], [np.nan], [-.01], [1.01], [[.2]]):
            with self.assertRaises(ValueError):
                prices(data)

    def test_dense_and_reset(self):
        fail = np.ones(648, bool)
        take = np.zeros_like(fail)
        take[:12] = True
        curve = np.full((STATES,LIMIT), .5)
        q = np.full(len(fail), .5)
        decision = requests(fail, take, q, curve)
        self.assertTrue(decision[:12].all() and not decision[12:324].any() and decision[324:].all())
        flip = fail.copy()
        flip[200:] = False
        np.testing.assert_array_equal(requests(flip, take, q, curve)[:200], decision[:200])
        take[12] = True
        with self.assertRaises(ValueError):
            requests(fail, take, q, curve)

    def test_features_and_weights(self):
        x = np.zeros((4,26))
        x[:,0] = [-1,0,1,6]
        a = np.zeros((3,961), dtype="<f4")
        a[:,[0,648,948]] = 1
        np.testing.assert_array_equal(member(x,a[0]), [0,0,1,6])
        w = np.zeros(1024, dtype="<f4")
        w[0], w[28:54], w[-2] = 6, 1, 1
        np.testing.assert_allclose(predict(x,w,a), [0.5,0.5,1/(1+np.exp(-1)),1/(1+np.exp(-5))])
        with self.assertRaises(ValueError):
            scale(np.array([1,2]), np.array([0,0]))

    def test_calibration(self):
        values = np.array([.1,.3,.2])
        case = (None, np.array([0,1,1]), np.array([0,67,320]), np.ones(3), np.ones(3))
        _, info = static_cut(values, values, case)
        self.assertEqual(info, dict(hits=3,tries=3))
        with self.assertRaises(ValueError):
            static_cut(values, values, (*case[:2],np.zeros(3,int),*case[3:]))

    def test_balanced_schedule(self):
        run.plan()
        fixed, host = run.order("fixed"), run.order("host")
        self.assertEqual((len(fixed),len(host)),(108,216))
        self.assertEqual([j[:-1] for j in fixed],[j[:-1] for j in reversed(host[108:])])
        for i in range(0,len(host),6):
            block = host[i:i+6]
            self.assertEqual(len({x[:3] for x in block}),1)
            self.assertEqual({x[3:5] for x in block},set(product(run.P["policies"],run.P["arms"])))
        with self.assertRaises(ValueError):
            run.order("clock")

    def test_extra_gate(self):
        keys = ["all","normal","blocked","round1","round2",*map(str,run.P["seeds"])]
        rows = {k:dict(total=4,lo=.01,hi=2.) for k in keys}
        self.assertTrue(review.gate(rows,run.P))
        rows[keys[-1]]["total"] = 0
        self.assertFalse(review.gate(rows,run.P))
        z = np.zeros((1,1,36,1), bool)
        arms = {p+"_"+a:dict(on=z,fail=z,take=z) for p,a in product(run.P["policies"],run.P["arms"])}
        arms["reserve_Net"]["on"] = ~z
        data = list(review.interaction("fixed",arms,np.ones((1,36)),run.P["policies"]))
        self.assertEqual([r["total"] for r in data], [36,0,0])
