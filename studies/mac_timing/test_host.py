"""Protocol regressions without IQ, weights, a network connection or an RF device."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from replication.bank import save
from .runtime import PLAN as P
from .trial import PROFILES, ARM, NEW, order, selection
from .review import backlog, delta, gate, rank, verified


class Host(unittest.TestCase):
    def test_crossover(self):
        for stage,n in (("aa",72),("host",72),("fixed",36)):
            j=order(stage,"worker")
            self.assertEqual(len(j),n)
            self.assertEqual(len(set(j)),n)
            if stage!="fixed":
                self.assertEqual([x[:-1] for x in j[:n//2]],
                                 [x[:-1] for x in reversed(j[n//2:])])
        first=order("aa")[:36]
        for arm in ARM:
            offsets=Counter((j[4],i%3) for i,j in enumerate(first) if j[3]==arm)
            self.assertEqual(len(offsets),9)
            self.assertEqual(set(offsets.values()),{2})
        self.assertEqual(len(set(NEW)),9)
        self.assertFalse(set(NEW)&{tuple(k[:2]) for k in P["old"]})
        for j in order("fixed","adaptive"):
            self.assertEqual(j[-1],0)

    def test_long_run_and_end(self):
        self.assertEqual(backlog(np.zeros(5,bool)),(0,0,0))
        self.assertEqual(backlog(np.array([1,1,1,0,1,0,1,1],bool)),(2,3,3))
        self.assertEqual(backlog(np.array([1],bool)),(0,1,0))

    def test_unforced_and_pairing(self):
        def create(d):
            elapsed=np.array(d)
            return dict(elapsed=elapsed,timedout=elapsed>=1000000,first=np.ones(4,bool),
                        on=elapsed<1000000,forced=np.array([0,0,1,0],bool))
        a=create([999999,1000000,1500000,400000])
        b=create([1000000,999999,1500000,400000])
        z=delta(a,b)
        self.assertEqual(z["first_disagreements"],2)
        self.assertEqual(z["abs_count"],0)
        self.assertEqual(z["abs_p99_us"],0)
        b["first"][1]=False
        with self.assertRaises(ValueError):
            delta(a,b)

    def test_profile_neutral_selection(self):
        x=dict(unforced_first_late=10,first_disagreements=1,unforced_timeouts=20,
               avg_abs_p99_us=7,process_cpu_us=840)
        self.assertEqual(rank(x),rank(dict(x,on=20,net_gain=100)))
        self.assertLess(rank(x),rank(dict(x,first_disagreements=2,process_cpu_us=1)))

    def test_stability_boundaries(self):
        z={"all":dict(total=1,lo=.1,hi=2)}
        for k in [*map(str,P["seeds"]),"normal","blocked","round1","round2"]:
            z[k]=dict(total=1)
        self.assertTrue(gate(z))
        for k in z:
            self.assertFalse(gate({**z,k:dict(z[k],total=0)}))
            self.assertFalse(gate({j:r for j,r in z.items() if j!=k}))
        for lower in (0,-.01,float("nan")):
            self.assertFalse(gate({**z,"all":dict(z["all"],lo=lower)}))

    def test_incomplete_or_corrupt(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            (path/"aa").mkdir()
            save(path/"aa/manifest.json",dict(status="failed"))
            save(path/"aa/freeze.json",dict(status="running",records={}))
            with self.assertRaises(ValueError):
                verified(path,"aa")
            save(path/"choice.json",dict(profile="invalid"))
            with self.assertRaises(ValueError):
                selection(path/"choice.json")


if __name__=="__main__":
    unittest.main()
