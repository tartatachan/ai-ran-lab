"""Portable acceptance checks, without models or RF software."""
import unittest
from .check import P,gate,scopes
from .order import schedule


class Criterion(unittest.TestCase):
    def decision(self):
        return {g:{'lo':'0.1','hi':'3.0','total':'1'} for g in scopes('host')}

    def test_every_stratum(self):
        rows=self.decision()
        self.assertTrue(gate(rows))
        for k in ['normal','blocked','round1','round2',*map(str,P['seeds'])]:
            for val in ('0','-1'):
                changed={**rows,k:dict(rows[k],total=val)}
                self.assertFalse(gate(changed))
            self.assertFalse(gate({k2:r for k2,r in rows.items() if k2!=k}))

    def test_interval_boundaries(self):
        for x in ('0','-1','nan','inf','4'):
            rows=self.decision()
            rows['all']['lo']=x
            self.assertFalse(gate(rows))
        rows=self.decision()
        rows['all']['hi']='inf'
        self.assertFalse(gate(rows))

    def test_order(self):
        first=schedule('host')
        self.assertEqual(len(first),len(set(first)))
        self.assertEqual(len(first),108)
        self.assertEqual([item[:-1] for item in first[:54]],
                         [item[:-1] for item in reversed(first[54:])])
        for i in range(0,54,9):
            for k in range(3):
                self.assertEqual(set(job[3] for job in first[i+k:i+9:3]),set(P['arms']))
        with self.assertRaises(ValueError):
            schedule('rf')

    def test_complete_coverage(self):
        self.assertEqual(len(scopes('host')),102)
        self.assertEqual(len(scopes('fixed')),100)
        self.assertEqual(sum(k.count('-')==3 for k in scopes('host')),72)


class ReplayContract(unittest.TestCase):
    def test_aggregation_pairs_repeated_payloads_across_snr(self):
        from .report import cohort_order
        self.assertEqual(cohort_order(9), [(671001, 5)])
        keys = cohort_order(36)
        self.assertEqual(len(keys), 9)
        for i, seed in enumerate(P["seeds"]):
            self.assertEqual(keys[3*i:3*i+3], [(seed, 3), (seed, 5), (seed, 7)])

    def test_disjoint_trajectories(self):
        from . import bank, campaign
        roles = (bank.PROPOSAL, bank.TRAIN, bank.CALIBRATE, bank.TEST)
        self.assertEqual([len(r) for r in roles], [3, 19, 6, 9])
        ids = [{seed+j for seed, _ in keys for j in range(36)} for keys in roles]
        self.assertEqual(sum(map(len, ids)), len(set.union(*ids)))
        self.assertEqual(len(ids[-1])*324, 34992)
        self.assertEqual(len(bank.ALL), len(set(bank.ALL)))
        self.assertEqual(len(campaign.jobs("host", 9)), 6)
        self.assertEqual(len(campaign.jobs("fixed", 9)), 6)
        with self.assertRaises(ValueError):
            campaign.jobs("host", 35)

    def test_frontier_and_dense_probe(self):
        import numpy as np
        from . import audit, replay
        cfg = dict(count=648, shard=324)
        r = replay.reads(2, True)
        end, due, calls = audit.reference_times(cfg, r, True)
        self.assertEqual(len(r), 21*648)
        np.testing.assert_array_equal(end, np.arange(648)*7680+2324)
        np.testing.assert_array_equal(due, np.arange(648)*1000000+307500)
        self.assertEqual(calls[324]-calls[323], 22)
        self.assertEqual(int(replay.reads(1, False)[:, 3].sum()), 3240000)
        with self.assertRaisesRegex(ValueError, "truncated"):
            replay.run(np.empty(3240095, "<c8"), None, None)

    def test_pattern_and_carry(self):
        import numpy as np
        from .audit import accumulate, fixed_clock
        failed = np.zeros(648, bool)
        failed[0] = True
        elapsed = fixed_clock(failed, failed, True)
        self.assertEqual(elapsed[[0, 8, 40, 67, 68, 69, 324]].tolist(),
                         [597000, 590000, 740000, 1740000, 792000, 390000, 390000])
        self.assertEqual(accumulate(failed)[324], 0)

    @staticmethod
    def inputs():
        import numpy as np
        from . import replay
        r = np.zeros(324, replay.ROW)
        e = np.zeros(324, replay.EVENT)
        r["index"] = np.arange(324)
        r["crc"] = 1
        r["crc"][1] = 0
        e["primary"][2:] = 1
        e["feature"][:2, 0] = 1
        e["chosen"][:2] = 1
        e["action"][0] = 1
        e["retry_ns"][0] = 100
        e["need"][:2] = 160000
        e["slack"][:2] = 513000
        e["rejected"][1] = 1
        h, u = r.copy(), e.copy()
        h["crc"][:] = 1
        u["action"][1] = 1
        return r, e, (h, u), r["payload"].copy(), np.zeros(1024, "<f4")

    def test_reserve_and_counterfactual(self):
        from .audit import inspect
        args = self.inputs()
        y = inspect(*args, False, False)
        self.assertEqual(y["take"].sum(), 1)
        self.assertEqual(y["possible"].sum(), 2)
        self.assertEqual(y["on"].sum(), 323)
        args[1]["rejected"][1] = 0
        with self.assertRaisesRegex(ValueError, "admission"):
            inspect(*args, False, False)

    def test_exact_deadline_and_wrong_payload(self):
        from .audit import inspect
        args = self.inputs()
        r = args[0]
        r["target"] = r["index"]*1000000
        r["ready"] = r["target"]+550000
        r["ready"][2] = r["target"][2]+1000000
        args[3][3, 0] = 1
        y = inspect(*args, False, True)
        self.assertFalse(y["on"][2])
        self.assertTrue(y["good"][2])
        self.assertFalse(y["good"][3])
        self.assertTrue(y["passed"][3])

    def test_different_features_or_tampered_llr(self):
        from .audit import inspect
        for field, index in [("feature", 1), ("llr", 0)]:
            args = self.inputs()
            args[index][field][0, 0] += 1
            with self.assertRaisesRegex(ValueError, "different information"):
                inspect(*args, False, False)

    def test_only_completed_records(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from . import bank, report
        with TemporaryDirectory() as t:
            root = Path(t)
            (root/"host").mkdir()
            bank.save(root/"freeze.json", {"profile": "full"})
            m = {"host": ["first", "second"], "end": "1"}
            trace = dict(freeze=bank.digest(root/"freeze.json"), start="2", end="3",
                         clock="host", status="complete", records=dict(first=1, second=2))
            for changes in ({"status":"failed"}, {"records":{"first":1}},
                            {"records":{"second":2,"first":1}}, {"freeze":"tampered"}):
                bank.save(root/"host/manifest.json", {**trace, **changes})
                with self.assertRaises(ValueError):
                    report.sealed(root, "host", m)

    def test_zero_and_negative_margins_stay_visible(self):
        from .stats import sensitivity
        s = sensitivity([1, -2, 2, -1])
        self.assertEqual((s["positive"], s["negative"], s["tie"]), (1, 1, 2))

    def test_existing_directory_is_preserved(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .__main__ import run
        with TemporaryDirectory() as t:
            root = Path(t)
            (root/"marker").write_text("prior run")
            with self.assertRaises(FileExistsError):
                run(root, 1, False, False)
            self.assertEqual((root/"marker").read_text(), "prior run")
