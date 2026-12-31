"""Tests for the paired endpoint and the audit boundary, without an IQ bank."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from replication.bank import save
from .review import gate,overlap,interaction,CONTRASTS,sealed,check_mask
from .setup import P
from .decisions import classify


class PairedEndpoint(unittest.TestCase):
    def test_rejection_attribution(self):
        failed=np.zeros(324,bool)
        failed[:3]=True
        taken=np.zeros_like(failed)
        taken[0]=True
        codes,prior=classify(failed,taken,np.zeros_like(taken))
        self.assertEqual(codes[1],"credit")
        self.assertEqual(prior[1],1)
        taken[1]=True
        with self.assertRaises(ValueError):
            classify(failed,taken,np.zeros_like(taken))

    def test_counts_per_run_and_trajectory(self):
        m=np.ones((3,2,36,324),bool)
        check_mask(m,(3,2,11664))
        m[...,27:]=False
        check_mask(m,(3,2,972))
        m[0,0,0,26]=False
        m[0,0,1,27]=True
        with self.assertRaises(ValueError):
            check_mask(m,(3,2,972))

    def test_strict_gate(self):
        terms=["all","round1","round2","normal","blocked",*map(str,P["seeds"])]
        good={k:dict(total=1,lo=.1,hi=.2) for k in terms}
        self.assertTrue(gate(good))
        for key in terms:
            self.assertFalse(gate({k:v for k,v in good.items() if k!=key}))
            self.assertFalse(gate({**good,key:dict(good[key],total=0)}))
        for lower in (-1.,0.,np.nan):
            self.assertFalse(gate({**good,"all":dict(good["all"],lo=lower)}))

    def test_prefix_keeps_earliest_actions_in_each_trace(self):
        x=np.zeros((1,1,2,324),bool)
        y=x.copy()
        x[0,0,0,[0,180]]=True
        y[0,0,0,10]=True
        y[0,0,1,11]=True
        u=x.copy()
        u[0,0,0,0]=False
        a=dict(take=x,on=u)
        b=dict(take=y,on=y)
        row=overlap("host","online",a,b,np.ones((100,2)))
        self.assertEqual((row["prefix_tries"],row["prefix_gain"]),(1,-1))
        self.assertEqual((row["extra_attempts"],row["equal_count_traces"]),(0,0))

    def test_shared_gain_not_credited_to_mlp(self):
        yes=np.ones((1,1,2,324),bool)
        no=~yes
        values={}
        for policy in ("online","legacy"):
            for model in ("Net","Quad"):
                y=yes if policy=="online" else no
                values[policy+"_"+model]=dict(fail=yes,on=y,take=y)
        results=list(interaction("host",values,np.ones((100,2))))
        self.assertTrue(all(r["total"]==r["lo"]==r["hi"]==0 for r in results))
        self.assertEqual(CONTRASTS["online"],("online_Net","online_Quad"))

    def test_failed_run_never_scored(self):
        with TemporaryDirectory() as run:
            root=Path(run)
            save(root/"freeze.json",{})
            save(root/"progress.json",dict(status="failed"))
            with self.assertRaises(ValueError):
                sealed(root)


if __name__=="__main__":
    unittest.main()
