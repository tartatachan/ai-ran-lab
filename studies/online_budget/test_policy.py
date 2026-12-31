"""Device-free checks for the independent Python accounting and campaign design."""
from collections import Counter
import unittest

import numpy as np

from .audit_policy import admission,wishes
from .run import order
from .setup import history,quantiles,P


class BudgetTests(unittest.TestCase):
    def test_schedule(self):
        host,fixed=order("host"),order("fixed")
        self.assertEqual((len(host),len(fixed)),(144,72))
        first=host[:72]
        self.assertEqual([j[:-1] for j in first],[j[:-1] for j in fixed])
        self.assertEqual([j[:-1] for j in first],[j[:-1] for j in host[::-1][:72]])
        for i in range(0,144,4):
            q=host[i:i+4]
            self.assertEqual(len({j[:3] for j in q}),1)
            self.assertEqual(len({j[3:5] for j in q}),4)
            self.assertEqual(q[0][3],q[1][3])
            self.assertEqual(q[2][3],q[3][3])
        self.assertEqual(set(Counter((j[3],j[4],i%2) for i,j in enumerate(host)).values()),{18})
        with self.assertRaises(ValueError):
            order("unpaced")

    def test_score_scale(self):
        b=np.repeat(np.arange(3),5)
        a=np.tile(np.arange(5),3)
        h=quantiles(a,b)
        self.assertEqual(h.shape,(3,513))
        self.assertTrue(np.all(np.diff(h)<=0))
        np.testing.assert_array_equal(h[:,256],2)
        with self.assertRaises(ValueError):
            quantiles(a.astype(float)*np.nan,b)
        with self.assertRaises(ValueError):
            quantiles(a[:6],b[:6])

    def test_history(self):
        slots=np.array([0,1,320,321,0])
        i=np.array([1,1,1,1,2])
        d=np.array([5]*5)
        np.testing.assert_array_equal(history(slots,i,d),[1,2,0,0,1])
        with self.assertRaises(ValueError):
            history(slots[::-1],i,d)
        with self.assertRaises(ValueError):
            history(slots,np.array([1,1,2,2,1]),d)

    def test_future_invariance(self):
        f=np.ones(324,bool)
        took=np.zeros_like(f)
        score=np.linspace(-1,1,324)
        bands=[np.linspace(-1,1,42)]*3
        a=wishes(f,took,score,bands)
        f[133:]=False
        score[133:]=999
        took[132:]=True
        b=wishes(f,took,score,bands)
        np.testing.assert_array_equal(a[:133],b[:133])
        self.assertFalse(b[133:].any())

    def test_terminal_and_reset(self):
        f=np.zeros(648,bool)
        f[323:325]=True
        b=wishes(f,np.zeros_like(f),np.full(648,-1.),[np.arange(100)]*3)
        self.assertTrue(b[323])
        self.assertFalse(b[324])

    def test_slack_and_debit(self):
        fail=np.zeros(648,bool)
        fail[[0,1,2,324]]=True
        take=fail.copy()
        take[[0,2]]=False
        slack=np.full(648,160000)
        slack[0]-=1
        veto=np.zeros_like(fail)
        veto[0]=True
        no=np.zeros_like(fail)
        no[2]=True
        def check():
            return admission(fail,take,fail*160000,slack,no,veto,fail)
        charge,left=check()
        self.assertEqual(list(charge[:3]),[2000,112000,2000])
        self.assertEqual(left[324],242000)
        self.assertGreaterEqual(left.min(),155000)
        take[2]=True
        with self.assertRaises(ValueError):
            check()
        take[2]=False
        slack[0]+=1
        with self.assertRaises(ValueError):
            check()


if __name__=="__main__":
    unittest.main()
