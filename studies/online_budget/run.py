"""Write-once CPU replay. The receiver accepts IQ and weights, no truth or future rows."""
import argparse
import ctypes as ct
from functools import lru_cache
from hashlib import sha256
import importlib.util
from itertools import product
from pathlib import Path
import platform
import subprocess
import traceback

import numpy as np
from replication import bank,campaign,prior,replay
from replication.bank import digest,read,require,save
from .setup import BANK,HERE,BUILD,P,reference,tables,emit

NEW=list(product(P["seeds"],P["snr"]))
PREVIOUS=list(product((771001,772001,773001),P["snr"]))


def sources():
    origin={k:digest(HERE/k) for k in ["setup.py","run.py","protocol.md","plan.json","local.sh",
            "audit_policy.py","online.mk","online.hpp","test_online.cpp"]}
    origin.update({"build/"+name:digest(BUILD/name) for name in
                   ["receiver.cpp","replicate.cpp","online.so","lookup.json","calibration.hpp"]})
    return origin


def validate():
    env=reference()
    lookup=read(BUILD/"lookup.json")
    matrix,meta=tables()
    require(lookup["plan"]==digest(HERE/"plan.json") and lookup["models"]==env["models"]
            and lookup["freeze"]==digest(BANK/"freeze.json")
            and all(lookup[k]==v for k,v in meta.items())
            and lookup["table"]==digest(BUILD/"calibration.hpp")==sha256(emit(matrix).encode()).hexdigest(),
            "stale calibration")
    return env


def order(stage):
    require(stage in ("host","fixed"),"clock")
    q=[]
    for i,(db,load) in enumerate(product(P["snr"],P["cpu"])):
        for j,s in enumerate(P["seeds"]):
            n=i*len(P["seeds"])+j
            policies=P["policies"] if n%2==0 else P["policies"][::-1]
            for p in policies:
                arms=P["arms"] if (n//2+P["policies"].index(p))%2==0 else P["arms"][::-1]
                q.extend((s,db,load,p,a,int(stage=="host")) for a in arms)
    if stage=="host":
        q.extend([(*j[:-1],2) for j in q[::-1]])
    require(len(set(q))==len(q)==(144 if stage=="host" else 72),"replay schedule")
    return q


def filename(job):
    return "-".join(map(str,job))+".npz"


@lru_cache(maxsize=1)
def online_library():
    spec=importlib.util.spec_from_file_location("replication._online",replay.__file__)
    lib=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    fn=ct.CDLL(str(BUILD/"online.so")).repeat_window
    fn.argtypes=replay.library().argtypes
    fn.restype=ct.c_int
    lib.library=lambda:fn
    return lib


def execute(iq,g,w,arm,policy,load,host):
    require(arm in P["arms"] and policy in P["policies"] and load in P["cpu"],"unknown treatment")
    api=online_library() if policy=="online" else replay
    return api.run(iq,g,w["phase"],w["proposal"],w[arm],paced=host,blocked=load=="blocked")


def smoke():
    from .audit_policy import check_job
    env=validate()
    g=prior.parameters()
    campaign.validate(BANK,g,36,raw=False)
    w=campaign.arrays(BANK)
    key=(672001,3)
    require(bank.verify(BANK,key,36)==env["inputs"][str(key)],"old IQ changed")
    path=bank.folder(BANK,key)
    iq=np.fromfile(path/"adc.cf32le","<c8",count=3240096)
    iq.flags.writeable=False
    with np.load(path/"truth.npz",allow_pickle=False) as z:
        tb=z["tb"][:324]
    h,u,_=replay.run(iq,g,w["phase"],w["proposal"])
    scores={}
    for host,p,a in product((False,True),P["policies"],P["arms"]):
        r,e,m=execute(iq,g,w,a,p,"blocked",host)
        y=check_job(r,e,m,(h,u),tb,a,p,"blocked",host,w[a])
        scores.setdefault(a,e["probability"].copy())
        require(np.array_equal(scores[a],e["probability"]),"score changed")
        print(a,p,"host" if host else "fixed",int(y["take"].sum()),int(y["on"].sum()),flush=True)
    try:
        execute(iq[:-1],g,w,"Net","online","normal",True)
    except ValueError:
        print("PASS same primary, scores, executed corrections, budget, deadline and truncated input")
    else:
        raise AssertionError("truncated input accepted")


def no_overlap(out,keys=NEW,extra=()):
    cohorts=[(BANK,bank.ALL),*extra,(out,keys)]
    payloads=set()
    counts=[]
    for root,keys in cohorts:
        count=bank.check_split(root,keys,36)
        for s in sorted({k[0] for k in keys}):
            key=next(k for k in keys if k[0]==s)
            with np.load(bank.folder(root,key)/"truth.npz",allow_pickle=False) as z:
                payloads.update(map(bytes,z["tb"]))
        counts.append(count)
        require(len(payloads)==sum(counts),"payload overlap")
    require(counts[-1]==34992,"wrong new cohort size")
    return counts


def run_stage(root,stage,g,w,freeze,*,order=order,sources=sources,execute=execute):
    dest=root/stage
    dest.mkdir()
    jobs=order(stage)
    require(digest(root/"freeze.json")==freeze and read(root/"freeze.json")["sources"]==sources(),
            "unsealed or changed source")
    locked=read(root/"freeze.json")
    state=dict(start=campaign.now(),stage=stage,status="running",freeze=freeze,records={})
    save(dest/"manifest.json",state)
    try:
        prev=x=None
        for i,j in enumerate(jobs,1):
            s,db,load,policy,arm,_=j
            key=s,db
            if key!=prev:
                x=None
                x=replay.samples(root,key,36)
                prev=key
            h=locked["inputs"][str(key)]["adc.cf32le"]
            require(sha256(x).hexdigest()==h,"incorrect IQ")
            r,e,m=execute(x,g,w,arm,policy,load,stage=="host")
            require(sha256(x).hexdigest()==h and all(sha256(a).hexdigest()==locked["models"][k+".f32"]
                      for k,a in w.items()),"mutated inputs or weights")
            name=filename(j)
            path=dest/name
            np.savez(path,rows=r,events=e)
            state["records"][name]=dict(job=list(j),sha256=digest(path),stats=m,end=campaign.now())
            save(dest/"manifest.json",state)
            print(campaign.now(),stage,i,"/",len(jobs),name,flush=True)
        require(list(state["records"])==locked["order"][stage] and locked["sources"]==sources(),
                "incomplete stage or code drift")
        state["status"]="complete"
    except BaseException:
        state["status"]="failed"
        (dest/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        state["end"]=campaign.now()
        save(dest/"manifest.json",state)


def review_inputs(root, frozen, g):
    lock=validate()
    require(lock==campaign.validate(BANK,g,36,raw=False) and lock["models"]==frozen["models"]
            and lock["grant"]==frozen["grant"] and frozen["distinct"]==no_overlap(root),
            "model or dataset mismatch")
    return campaign.arrays(BANK), None


def run(root,workers):
    require(not root.exists() and workers>=1,"use a fresh run directory and positive worker count")
    require(len(set(NEW))==9 and not set(NEW)&set(bank.ALL+PREVIOUS),"held-out seeds")
    env=validate()
    g=prior.parameters()
    campaign.validate(BANK,g,36,raw=False)
    w=campaign.arrays(BANK)
    root.mkdir(parents=True)
    provenance=dict(start=campaign.now(),status="generating",plan=P,source=sources(),workers=workers)
    save(root/"progress.json",provenance)
    try:
        bank.generate(root,NEW,36,workers)
        counts=no_overlap(root)
        require(validate()==env and provenance["source"]==sources(),"changed during generation")
        print("Distinct payloads",counts,flush=True)
        locked=dict(start=provenance["start"],generated=campaign.now(),plan=P,sources=sources(),
                    models=env["models"],grant=env["grant"],receiver=digest(BANK/"freeze.json"),
                    lookup=read(BUILD/"lookup.json"),distinct=counts,platform=platform.platform(),
                    environment=campaign.version(),compiler=subprocess.check_output(["c++","--version"],
                    text=True).splitlines()[0],origin="synthetic",physical_ues=0,hardware_access=False,
                    order={k:list(map(filename,order(k))) for k in ("host","fixed")},
                    inputs={str(k):bank.verify(root,k,36) for k in NEW})
        save(root/"freeze.json",locked)
        token=digest(root/"freeze.json")
        provenance["freeze"]=token
        # Both binaries are loaded before the first timed replay.
        replay.library()
        online_library()
        for stage in ("host","fixed"):
            provenance["status"]=stage
            save(root/"progress.json",provenance)
            run_stage(root,stage,g,w,token)
        require(locked["sources"]==sources() and validate()==env and digest(root/"freeze.json")==token,
                "changed after freeze")
        provenance["status"]="complete"
    except BaseException:
        provenance.update(failed_at=provenance["status"],status="failed")
        (root/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        provenance["end"]=campaign.now()
        save(root/"progress.json",provenance)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    sub.add_parser("smoke")
    measure=sub.add_parser("run")
    measure.add_argument("output",type=Path)
    measure.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    if args.command=="smoke":
        smoke()
    else:
        run(args.output.resolve(),args.workers)
