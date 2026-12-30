"""Fit and calibrate the three historical selectors from regenerated failures."""
from pathlib import Path
import numpy as np
from fit import weights, tabulate, glm, neural, scores, transform
from . import bank, replay
from .bank import read, require, save

PLAN = read(Path(__file__).with_name("budget.json"))
S = PLAN["shard"]
RATES = np.r_[.01,.02,np.arange(.03,.41,.01),.45,.50,.60,.75,1.0]


def sweep(valid,w,cuts):
    """Each stream gets its own causal budget. Only past decisions count."""
    x,y,t,g,db=valid
    groups,idx=np.unique(np.c_[g,db],axis=0,return_inverse=True)
    idx=idx.ravel()
    n=len(groups)
    size=(S,n)
    value=np.full(size,-np.inf,np.float32)
    label=np.zeros(size,int)
    value[t,idx]=scores(x,w).astype('<f4')
    label[t,idx]=y
    require(np.isfinite(value).sum()==len(y),'duplicate failures')
    p=PLAN
    cap=np.minimum(p['limit'],(p['initial_ns']+p['credit_ns']*np.arange(1,S+1)[:,None]
        -p['reserve_ns']-p['policy_ns']*np.cumsum(np.isfinite(value),axis=0))//p['retry_ns'])
    results=[]
    for busy in p['busy']:
        taken=np.zeros((n,len(cuts)),int)
        hits=np.zeros_like(taken)
        for j in range(S):
            if busy and j%81 in (67,68):continue
            take=(taken<cap[j,:,None])&(value[j,:,None]>=cuts)
            taken+=take
            hits+=take*label[j,:,None]
        results.append(np.stack([hits.sum(0),taken.sum(0)]))
    return sum(results)


def matrix(events):
    return np.column_stack((events["x"],events["feature"]))


def labels(root, g, gate, proposal, keys, traces):
    rows=[]
    for key in keys:
        iq=replay.samples(root,key,traces)
        r,e,_=replay.run(iq,g,gate,proposal)
        del iq
        valid=(r["status"]==0)&(e["primary"]==0)
        require(np.array_equal(valid,e["action"]>0) and np.array_equal(e["action"],e["chosen"])
                and (e["retry_ns"][valid]>0).all(), "missing intervention")
        ids=np.flatnonzero(valid)
        with np.load(bank.folder(root,key)/"truth.npz",allow_pickle=False) as f:
            y=(r["crc"][ids]==1)&(r["payload"][ids]==f["tb"][ids]).all(1)
        seed,db=key
        rows.append((matrix(e[ids]), y, ids%S, seed+ids//S, np.full(len(ids),db)))
        print("Admission labels",key,len(y),int(y.sum()),flush=True)
    return tuple(np.concatenate(x) for x in zip(*rows))


def candidates(train):
    x,y,_,group,_=train
    w=weights(x)
    for conditional in (False,True):
        yield "Table","per-action" if conditional else "common",tabulate(x,y,group,w,conditional)
    z=transform(x,w)
    for ridge in (20,80,250):
        yield "Quad",f"ridge-{ridge}",glm(z,y,w,True,ridge)
    for heads in (1,4):
        for key,v in neural(z,x,y,w,heads,seed=PLAN["train_seed"]):
            yield "Net",key,v


def fit(train, valid, out):
    require(not set(train[3]) & set(valid[3]), "overlap in calibration")
    report={}
    for name,data in (("train",train),("calibration",valid)):
        require(np.isfinite(data[0]).all() and 0 < data[1].sum() < len(data[1]), "bad labels")
        report[name]=dict(failures=len(data[1]),rescues=int(data[1].sum()),traces=len(set(data[3])))
    best={}
    trials=[]
    for arm,recipe,w in candidates(train):
        require(np.isfinite(w).all(),"invalid parameters")
        cuts=np.unique(np.quantile(scores(train[0],w).astype("<f4"),1-RATES).astype("<f4"))
        hits,tries=sweep(valid,w,cuts)
        i=max(range(len(cuts)),key=lambda j:(hits[j],-tries[j],cuts[j]))
        w[1]=cuts[i]
        rank=int(hits[i]),-int(tries[i])
        trial=dict(arm=arm,recipe=recipe,cut=float(cuts[i]),rescued=rank[0],retries=-rank[1])
        trials.append(trial)
        if arm not in best or rank>best[arm][0]:
            best[arm]=(rank,trial,w)
    report.update(trials=trials,selected={k:item for k,(_,item,_) in best.items()})
    save(out/"calibration.json",report)
    print("Frozen selectors",report["selected"],flush=True)
    return {k:w for k,(_,_,w) in best.items()}


def calibrate(root,g,gate,proposal,traces):
    out=root/"models"
    splits=[]
    for keys,part in ((bank.TRAIN,"train"),(bank.CALIBRATE,"calibration")):
        data=labels(root,g,gate,proposal,keys,traces)
        np.savez(out/f"{part}.npz",x=data[0],y=data[1],slot=data[2],stream=data[3],snr=data[4])
        splits.append(data)
    return fit(*splits,out)
