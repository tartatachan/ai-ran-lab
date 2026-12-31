"""Synthetic edge checks for the offline diagnostic, independent of any measurement."""
import unittest
import numpy as np

from .analyze import columns,describe,equal_counts,exclusive,peak,diagnose_prefix
from .runtime import SLOT
from replication.replay import ROW,EVENT


def fixture():
    r=np.zeros(5,ROW)
    e=np.zeros(5,EVENT)
    r["index"]=np.arange(5)
    r["target"]=r["index"]*1000000
    r["ready"]=r["target"]+350000
    r["start"]=r["target"]+300000
    r["last"]=r["start"]-1
    r["crc"]=1
    e["primary"]=1
    e["primary"][1]=0
    e["action"][1]=1
    return r,e


class Diagnostics(unittest.TestCase):
    def test_peak_uses_matched_time(self):
        r,e=fixture()
        r["due"]=r["target"]+100000
        r["returned"]=r["due"]+20000
        r["returned"][3]+=10000
        r["ready"][0]+=1000000
        d=columns(r,e,np.empty(0,SLOT),"normal","base")
        z=peak(d)
        self.assertEqual((z["peak_index"],z["peak_lag_us"],z["previous_debt_us"]),(0,20,""))
        d["assemble"][0]+=1
        with self.assertRaises(ValueError):
            peak(d)
    def test_waking(self):
        r,e=fixture()
        t=np.zeros(5,SLOT)
        t["slack"]=650000
        t["guard"]=480000
        t["slept"]=[651000,630000,0,0,655000]
        t["overshoot"]=[541000,520000,0,0,545000]
        y=columns(r,e,t,"normal","bounded")
        self.assertEqual(list(y["past"]),[False,True,False,False,False])
        self.assertEqual(list(y["slept"]),[False,True,True,False,False])
        t["recovering"][0]=1
        with self.assertRaises(ValueError):
            columns(r,e,t,"normal","bounded")
        t["recovering"][0]=0
        t["overshoot"][0]-=1
        with self.assertRaises(ValueError):
            columns(r,e,t,"normal","bounded")

    def test_no_cross_job_wrap(self):
        r,e=fixture()
        def sample():
            return columns(r,e,np.empty(0,SLOT),"normal","base")
        r["ready"][-1]+=650000
        x=sample()
        r["ready"][0]+=650000
        y=sample()
        data={(0,1):x,(0,2):y}
        v=describe(data,[(0,)])
        self.assertEqual(v["repeat_abs_p99_us"],650)
        self.assertEqual(v["repeat_first_flips"],1)
        self.assertEqual(v["chain_extra"],0)
        self.assertEqual(v["timeouts"],3)

    def test_per_trajectory_count(self):
        a,b=np.zeros((2,648),bool)
        a[[2,3,4]]=True
        b[[5,360]]=True
        u,v=equal_counts({"take":a},{"take":b})
        self.assertEqual(list(np.flatnonzero(u)),[2])
        self.assertEqual(list(np.flatnonzero(v)),[5])

    def test_paired_prefix(self):
        plan={"rng":100,"bootstrap":100}
        d=np.ones((3,12,36),int)
        rows=[dict(matched_mlp_on=36,matched_quad_on=0,matched_retries=36) for _ in range(36)]
        x=diagnose_prefix(d,rows,plan)
        self.assertEqual((x["lower"],x["upper"]),(36,36))
        self.assertEqual(x["by_round"],[648,648])
        d[2,0,0]=0
        with self.assertRaises(ValueError):
            diagnose_prefix(d,rows,plan)

    def test_first_pass_stage(self):
        r,e=fixture()
        def sample():
            return columns(r,e,np.empty(0,SLOT),"normal","base")
        ok=sample()
        r["ready"]+=1000000
        r["returned"][:2]=r["target"][:2]+1000000
        r["start"][:3]+=800000
        late=sample()
        self.assertEqual(exclusive(late,ok,"x"),dict(x_late_read=1,x_late_wait=1,x_late_rx=2))
        late["read_late"][-1]=True
        with self.assertRaises(ValueError):
            exclusive(late,ok,"x")


if __name__=="__main__":
    unittest.main()
