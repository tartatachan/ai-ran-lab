"""Generate the calibration lookup and an isolated build from the frozen receiver."""
import os
from pathlib import Path
from shutil import copyfile

import numpy as np
from replication import bank,campaign
from replication.bank import read,require,save,digest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PKG=campaign.ROOT
BANK=Path(os.environ.get("BUDGET_BANK", ROOT/"build/reproduction")).resolve()
BUILD=ROOT/"build/online_budget"
P=read(HERE/"plan.json")
STEPS=P["steps"]
WALLETS=read(PKG/"python/replication/budget.json")
KINDS={"Net":4,"Quad":3}


def reference():
    """The arithmetic of online.hpp is fixed to this version of the ledger."""
    require(WALLETS==dict(shard=324,deadline_ns=1000000,policy_ns=2000,retry_ns=110000,
            initial_ns=350000,credit_ns=4000,reserve_ns=155000,min_slack_ns=160000,
            limit=12,busy=[False,True],train_seed=625001),"ledger drift")
    require(STEPS==512 and P["prior"]==[5,24] and P["rate_divisors"]==[8,4] and
            P["shard"]==324 and P["traces"]==36 and P["policies"]==["online","legacy"]
            and P["arms"]==["Net","Quad"],"controller plan")
    for k in ("snr","cpu","rounds","radio","jam","bootstrap","rng","deadline_ns"):
        require(P[k]==bank.PLAN[k],"evaluation protocol drift")
    frozen=read(BANK/"freeze.json")
    require(frozen["profile"]=="full" and frozen["models"]==campaign.model_hashes(BANK)
            and frozen["source"]==campaign.sources(),"invalid model bank")
    return frozen


def history(slot,stream,db):
    # Use stream boundaries only. A score never receives an SNR label.
    seq=np.column_stack((stream,db))
    first=np.r_[True,(seq[:-1]!=seq[1:]).any(axis=1)]
    require(first.sum()==len(np.unique(seq,axis=0)) and np.all((slot>=0)&(slot<324))
            and np.all(first[1:]|(np.diff(slot)>0)),"noncausal calibration order")
    idx=np.arange(len(slot))
    f=idx-np.maximum.accumulate(np.where(first,idx,0))+1
    return np.searchsorted([.125,.25],(f+5)/(slot+25),side="right")


def quantiles(s,bands):
    require(len(s)==len(bands) and np.isfinite(s).all(),"nonfinite calibration")
    cuts=np.empty((3,STEPS+1),dtype="<f4")
    for k in range(3):
        values=np.sort(s[bands==k])
        require(len(values)>0,"empty calibration band")
        # Top ceil(n * q / 512) entries. Endpoints are handled explicitly.
        cuts[k]=values[np.minimum(len(values)-1,len(values)*np.arange(STEPS,-1,-1)//STEPS)]
    return cuts


def tables():
    from fit import scores
    calib=BANK/"models/calibration.npz"
    with np.load(calib,allow_pickle=False) as z:
        x=z["x"]
        band=history(z["slot"],z["stream"],z["snr"])
        require(x.shape==(len(band),26) and np.isfinite(x).all() and
                set(z["stream"].tolist())=={s+i for s,_ in bank.CALIBRATE for i in range(36)},
                "calibration split")
    params=campaign.arrays(BANK)
    data={}
    for model,kind in KINDS.items():
        w=params[model]
        require(w.shape==(1024,) and w[0]==kind,"unexpected model variant")
        data[model]=quantiles(scores(x,w).astype("<f4"),band)
    return data,dict(source=digest(calib),rows=len(x),bands=np.bincount(band).tolist())


def emit(data):
    lines=['#pragma once','#include "online.hpp"','namespace online {']
    for name,values in data.items():
        lines.append('inline constexpr Scale '+name+' = {')
        for v in values:
            lines.append('{'+','.join(float(t).hex()+'f' for t in v)+'},')
        lines.append('};')
    lines.extend(['inline const Scale& scale(float kind) {',
                  '    if (kind == 3) return Quad;','    if (kind == 4) return Net;',
                  '    throw -93;','}','}'])
    return '\n'.join(lines)+'\n'


def build():
    frozen=reference()
    BUILD.mkdir(parents=True,exist_ok=True)
    src=PKG/"src/runtime"
    for f,expected in (("receiver.cpp","acb8821f0c3df1e7ed6d2955d02d9aa231db5834e371816d9db46913b09c0c0d"),
                       ("replicate.cpp","ce0fd63d0d2efa910ee0f748cb7f536c73e316b70c9d3b1297b9efdf58e4ffd5")):
        require(digest(src/f)==expected,"reference implementation drift")
    text=(src/"receiver.cpp").read_text()
    for old,new in (("admit::Budget alloc;","online::Controller alloc;"),
                    ("alloc.offer(pos,event.probability,ctrl.model[1])",
                     "alloc.offer(pos,event.probability,online::scale(ctrl.model[0]))")):
        require(text.count(old)==1,"unrecognized admission site")
        text=text.replace(old,new)
    (BUILD/"receiver.cpp").write_text('#include "calibration.hpp"\n'+text)
    copyfile(src/"replicate.cpp",BUILD/"replicate.cpp")
    matrices,metadata=tables()
    (BUILD/"calibration.hpp").write_text(emit(matrices))
    metadata.update(models=frozen["models"],table=digest(BUILD/"calibration.hpp"),
                    plan=digest(HERE/"plan.json"),freeze=digest(BANK/"freeze.json"))
    save(BUILD/"lookup.json",metadata)
    print("Calibration rows",metadata["rows"],"by band",metadata["bands"])


if __name__=="__main__":
    build()
