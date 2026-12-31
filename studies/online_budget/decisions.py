"""Count added and displaced retries on the same packets. Never called by the receiver."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def cumulative(mask):
    return np.cumsum(mask.reshape(-1,324),axis=1).ravel()


def classify(fail,take,veto):
    t=np.tile(np.arange(1,325),len(take)//324)
    count=cumulative(fail)
    prior=cumulative(take)-take
    free=350+4*t-2*count-110*prior
    future=np.floor((324-t)*(count+5)/(t+24)+.5+1e-10).astype(int)
    cap=(350+4*324-155-2*(count+future))//110
    # The priority is explicit. Several independent checks can fail together.
    codes=np.select([prior>=12,free<265,prior>=cap,veto],
                    ["limit","credit","forecast","time"],default="score")
    require(not np.any(take & ((prior>=12)|(free<265)|(prior>=cap)|veto)),"unfunded retry")
    return codes,prior


def inspect(root,out):
    report=json.loads((root/"manifest.json").read_text())
    require(report["status"]=="complete" and
            digest(root/"host_jobs.csv")==report["tables"]["host_jobs.csv"],"unverified host jobs")
    with (root/"host_jobs.csv").open() as f:
        jobs=list(csv.DictReader(f))
    stage=root.parent/"host"
    require(digest(stage/"manifest.json")==report["runs"]["host/manifest.json"],"changed jobs")
    records=json.loads((stage/"manifest.json").read_text())["records"]
    freeze=root.parent/"freeze.json"
    require(digest(freeze)==report["runs"]["freeze.json"],"changed input manifest")
    inputs=json.loads(freeze.read_text())["inputs"]
    values={}
    for j in jobs:
        key=tuple(j[k] for k in ("seed","snr","load","arm","rep"))
        name="-".join(j[k] for k in ("seed","snr","load","policy","arm","rep"))+".npz"
        path=stage/name
        require(digest(path)==records[name]["sha256"],"unverified job")
        seed,db=int(j["seed"]),int(j["snr"])
        truth=root.parent/f"iq/{seed}-{db}/truth.npz"
        require(digest(truth)==inputs[str((seed,db))]["truth.npz"],"changed payloads")
        with np.load(truth,allow_pickle=False) as z:
            tb=z["tb"]
        with np.load(path,allow_pickle=False) as z:
            r,e=z["rows"],z["events"]
        fail=(r["status"]==0)&(e["primary"]==0)
        take=e["action"]>0
        passed=(r["status"]==0)&(r["crc"]==1)
        exact=(r["payload"]==tb).all(1)
        require(int((passed&~exact).sum())==int(j["undetected"]),"unverified CRC misses")
        on=take&passed&exact&(r["ready"]-r["target"]<1000000)
        require(on.sum()==int(j["rescued_on"]) and take.sum()==int(j["retries"]),"count mismatch")
        d=dict(fail=fail,take=take,on=on,prior=cumulative(take)-take)
        if j["policy"]=="online":
            d["cause"],_=classify(fail,take,e["skip_time"]>0)
        values.setdefault(key,{})[j["policy"]]=d
    require(len(values)==72 and all(set(v)=={"online","legacy"} for v in values.values()),
            "incomplete pairs")
    result=[]
    for model in ("Net","Quad"):
        cohort=[v for k,v in values.items() if k[3]==model]
        require(len(cohort)==36,"incomplete model")
        def join(p,f):
            return np.concatenate([v[p][f] for v in cohort])
        x={k:join("online",k) for k in ("fail","take","on","prior","cause")}
        y={k:join("legacy",k) for k in ("fail","take","on","prior")}
        require(np.array_equal(x["fail"],y["fail"]),"different opportunities")
        extra=x["take"]&~y["take"]
        missing=y["take"]&~x["take"]
        shared=y["take"]&x["take"]
        for name,mask in [("added",extra),("shared",shared),("omitted",missing)]+[
                ("omitted_"+k,missing&(x["cause"]==k)) for k in ("limit","credit","forecast","time","score")]:
            result.append(dict(model=model,group=name,attempts=int(mask.sum()),
                 online_success=int(x["on"][mask].sum()),legacy_success=int(y["on"][mask].sum()),
                 prior_extra_spend=int((mask&(x["prior"]>y["prior"])).sum()),
                 legacy_success_after_extra_spend=int((mask&y["on"]&(x["prior"]>y["prior"])).sum())))
        for k in ("attempts","legacy_success"):
            require(result[-6][k]==sum(a[k] for a in result[-5:]),"incomplete reasons")
    with out.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("report",type=Path)
    p.add_argument("out",type=Path)
    opt=p.parse_args()
    inspect(opt.report,opt.out)
