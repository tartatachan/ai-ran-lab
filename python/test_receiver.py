"""Hardware-free contracts for the native receiver, training and MAC replay."""
from dataclasses import replace
import unittest

import numpy as np
import torch

import cross_layer as mac
import experiment as exp
import fit
import heads
import models
from native import BUDGET, CNN, PROBE, TRANSFORMER, estimate, replay, verified
from waveform import COUNT, grant, noise, simulate


class Receiver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.g = grant()
        cls.iq, cls.truth = simulate(cls.g, exp.TEST)
        cls.first = replay(cls.g, cls.iq)
        cls.probe = replay(cls.g, cls.iq, PROBE)
        cls.scorers = exp.train_admission(cls.g)

    def test_reference_and_truth_isolation(self):
        iq, truth = simulate(self.g, exp.CLEAN, clean=True)
        r = replay(self.g, iq)
        self.assertEqual(int(verified(r, truth).sum()), COUNT)
        truth[9, 0] ^= 1
        self.assertEqual(int(verified(r, truth).sum()), COUNT-1)
        self.assertEqual(int(r['crc'].sum()), COUNT)

    def test_reject_malformed_then_recover(self):
        bad = replace(self.g, mapping=np.zeros_like(self.g.mapping))
        with self.assertRaises(ValueError):
            replay(bad, self.iq)
        with self.assertRaises(ValueError):
            replay(self.g, self.iq[:-1])
        with self.assertRaises(ValueError):
            replay(self.g, self.iq, PROBE, blocked=True)
        with self.assertRaises(ValueError):
            replay(self.g, self.iq, BUDGET, np.full(1024, np.nan, '<f4'))
        corrupt = self.iq.copy()
        corrupt[100] = np.nan
        with self.assertRaises(ValueError):
            replay(self.g, corrupt)
        np.testing.assert_array_equal(replay(self.g, self.iq), self.first)

    def test_probe_is_offline_only(self):
        r = self.probe
        mask = exp.failed(r)
        np.testing.assert_array_equal(self.first['primary'], r['primary'])
        np.testing.assert_array_equal(mask, r['retry'] != 0)
        self.assertGreater(mask.sum(), 12)
        self.assertTrue(np.all(np.isfinite(r['features'][mask])))
        self.assertTrue(np.all(r['features'][mask, 16:20].sum(1) == 1))
        self.assertTrue(np.any(mask & verified(r, self.truth)))
        self.assertTrue(np.any(mask & ~verified(r, self.truth)))

    def test_budget_ledger_and_real_retries(self):
        traces = exp.evaluate(self.g, self.iq, self.scorers, {})
        for name, w in self.scorers.items():
            with self.subTest(scorer=name):
                r = traces[name]
                retry = r['retry'] != 0
                failures = exp.failed(r)
                self.assertGreater(int(retry.sum()), 0)
                self.assertTrue(np.all(r['score'][retry] >= w[1]))
                self.assertFalse(np.any(retry & ~failures))
                spend = (2*failures + 110*retry).cumsum()
                self.assertTrue(np.all((spend+155)[retry] <= (354+4*np.arange(COUNT))[retry]))
                # The outcome must match running that very correction in isolation.
                np.testing.assert_array_equal(r['payload'][retry], self.probe['payload'][retry])
                np.testing.assert_array_equal(r['crc'][~retry], self.first['crc'][~retry])
                self.assertTrue(np.any(retry & verified(r, self.truth)))

    def test_blocked_deadline(self):
        w = self.scorers['mlp'].copy()
        w[1] = -1.e5
        r = replay(self.g, self.iq, BUDGET, w, blocked=True)
        self.assertFalse(np.any(r['retry'][67::81]))
        np.testing.assert_array_equal(r['primary'], self.first['primary'])

    def test_group_separation(self):
        groups = [set(exp.TRAIN), {exp.TEST}, {exp.CLEAN}, {exp.CALIBRATION},
                  set(mac.FIT_SEEDS), {mac.TEST_SEED}]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        f = self.probe['features'][exp.failed(self.probe)]
        with self.assertRaises(ValueError):
            fit.fit_scorers(f, np.zeros(len(f)), np.ones(len(f)), f)

    def test_neural_export_and_decode(self):
        for name, family in (('cnn', CNN), ('transformer', TRANSFORMER)):
            with self.subTest(net=name):
                net = models.train(name)
                w = models.export(net, family-1)
                z = noise(np.random.default_rng(819), (72,))
                for pilots in (z, z*0):
                    np.testing.assert_allclose(estimate(family, w, pilots), models.predict(net, pilots),
                                               atol=2.e-5, rtol=2.e-5)
                with self.assertRaises(ValueError):
                    estimate(family, w[:-1], z)
                with self.assertRaises(ValueError):
                    replay(self.g, self.iq, BUDGET, family=family, weights=w)
                r = replay(self.g, self.iq, family=family, weights=w)
                self.assertTrue(np.any(verified(r, self.truth)))
                self.assertFalse(r['retry'].any())
                self.assertTrue(np.any(r['primary'] != self.first['primary']))

    def test_chase_and_soft_buffer(self):
        iq, truth = simulate(self.g, 525, clean=True)
        llr = np.zeros(COUNT*864, '<f4')
        with self.assertRaises(ValueError):
            replay(self.g, iq, BUDGET, soft=llr)
        replay(self.g, iq, PROBE, soft=llr)
        merged = mac.combine(self.g, llr, llr)
        self.assertTrue(merged[:, 0].all())
        np.testing.assert_array_equal(merged[:, 1:], truth)
        llr[0] = np.inf
        with self.assertRaises(ValueError):
            mac.combine(self.g, llr, llr)


class Scheduling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Deliberate fixture for scheduling invariants, with equal information for both heads.
        cls.offers = np.zeros(COUNT*2, mac.OFFER)
        cls.offers['valid'] = 1
        cls.offers['primary'] = 1
        cls.offers['primary'][::3] = 0
        cls.offers['chase'] = 1
        cls.offers['x'][:, 1] = 110
        cls.offers['x'][:, 2] = .25
        cls.w = np.zeros((3, mac.HEAD), '<f4')
        cls.w[:, :20] = np.asarray([.01, .9, .15])[:, None]
        cls.w[:, -1] = [-3., 3., -1.]

    def test_scheduler_head_parity_and_feedback(self):
        for table in (True, False):
            r = mac.schedule(self.offers, self.w.ravel(), False, table)
            self.assertTrue(np.any(r['repeat']))
            self.assertEqual(r['arrival'].sum(), 292)
            self.assertLessEqual(r['local'].sum(), 12)
            idx = np.flatnonzero(r['action'])
            pos = r['birth'][idx] + COUNT*r['delayed'][idx]
            x = self.offers['x'][pos].copy()
            x[:, 15] = r['link'][idx]
            reference = np.column_stack([heads.predict(x, w, table) for w in self.w])
            np.testing.assert_allclose(r['predictions'][idx], reference, atol=1.e-5)
            for t in np.flatnonzero(r['repeat']):
                old = r[:t][r['birth'][:t] == r['birth'][t]]
                self.assertEqual(len(old), 1)
                self.assertEqual((old['request'][0], old['ack'][0]), (1, 0))

    def test_future_and_unselected_outcomes_do_not_drive_action(self):
        run = lambda a: mac.schedule(a, self.w.ravel(), True, True)
        original = run(self.offers)
        changed = self.offers.copy().reshape(2, COUNT)
        changed['primary'][:, 161:] = 0
        changed['x'][:, 161:, :] = .2
        changed['local'][:, :161] = 1  # table never chooses local compute here
        self.assertEqual(original['local'].sum(), 0)
        np.testing.assert_array_equal(run(changed.ravel())[:161], original[:161])
        invalid = self.offers.copy()
        invalid['x'][1, 2] = -1
        with self.assertRaises(ValueError):
            run(invalid)


if __name__ == '__main__':
    unittest.main()
