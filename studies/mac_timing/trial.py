"""Run only the sealed Mac pacing experiment on existing or held-out IQ."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import platform
import traceback

import numpy as np
from replication import bank, campaign, prior, replay
from replication.bank import require, read, save, digest
from .runtime import BANK, ROOT, BUILD, HERE, PLAN as P, execute

ARM = P["arms"]
PROFILES = P["profiles"]
CASES = list(product(P["seeds"],P["snr"],P["cpu"]))
NEW = list(product(P["seeds"],P["snr"]))


def order(stage,profile=None):
    jobs=[]
    if stage=="aa":
        for i,(seed,db,load) in enumerate(P["old"]):
            for a in (ARM if i%2==0 else ARM[::-1]):
                shift=(i+ARM.index(a))%3
                for p in PROFILES[shift:]+PROFILES[:shift]:
                    jobs.append((seed,db,load,a,p,1))
    elif stage in ("host","fixed") and profile in PROFILES:
        for i,(db,load) in enumerate(product(P["snr"],P["cpu"])):
            for j,seed in enumerate(P["seeds"]):
                for a in (ARM if (i+j)%2==0 else ARM[::-1]):
                    jobs.append((seed,db,load,a,profile,int(stage=="host")))
    else:
        raise ValueError("unknown campaign")
    if stage!="fixed":
        jobs.extend([(*j[:-1],2) for j in jobs[::-1]])
    return jobs


def name(job):
    return "-".join(map(str,job))+".npz"


def sources():
    fixed = ["plan.json","protocol.md","pacer.hpp","host.mk","overlay.py","runtime.py",
             "trial.py","local.sh","test_pacer.cpp"]
    paths = [HERE/f for f in fixed]+[BUILD/f for f in ("paced.so","receiver.cpp","replicate.cpp")]
    return {str(p.relative_to(ROOT)):digest(p) for p in paths}


def selection(path):
    v=read(path)
    require(v["profile"] in PROFILES and v["source"]==sources() and v["plan"]==P
            and v["status"]=="complete" and digest(path.parent.parent/"aa/manifest.json")==v["aa"],
            "missing or stale host selection")
    return v["profile"]


def generate(out,choose,workers):
    profile=selection(choose)
    out.mkdir(parents=True)
    state=dict(start=campaign.now(),workers=workers,source=sources(),plan=P,
               profile=profile,choice=digest(choose),status="generating")
    try:
        require(len(set(NEW))==9 and not set(NEW)&set(bank.ALL),"unseen inputs required")
        save(out/"generation.json",state)
        bank.generate(out,NEW,36,workers)
        # Compare exact payloads with every training, calibration and historical test stream.
        before=bank.check_split(BANK,bank.ALL,36)
        count=bank.check_split(out,NEW,36)
        payloads=set()
        for folder,keys in [(BANK,bank.ALL),(out,NEW)]:
            seeds=set()
            for seed,db in keys:
                if seed in seeds:
                    continue
                seeds.add(seed)
                with np.load(bank.folder(folder,(seed,db))/"truth.npz",allow_pickle=False) as t:
                    payloads.update(map(bytes,t["tb"]))
        require(count==34992 and len(payloads)==before+count,"reused payloads")
        state.update(distinct=count, compared=before, status="complete")
    except BaseException:
        state["status"]="failed"
        (out/"generation-failure.log").write_text(traceback.format_exc())
        raise
    finally:
        state["end"]=campaign.now()
        save(out/"generation.json",state)


def run(root,stage,g,profile=None,choice=None):
    folder=root/stage
    folder.mkdir(parents=True)
    data=BANK if stage=="aa" else root
    jobs=order(stage,profile)
    require(len(jobs)==len(set(jobs)), "job collision")
    if stage=="fixed":
        require(read(root/"host/manifest.json")["status"]=="complete","host not sealed")
    env=campaign.validate(BANK,g,36,raw=False)
    # Bind both checkouts and source archives to the reference through its actual files.
    commit=P["reference"]
    require(env["source"]["src/runtime/receiver.cpp"] ==
            "acb8821f0c3df1e7ed6d2955d02d9aa231db5834e371816d9db46913b09c0c0d"
            and env["source"]["src/runtime/replicate.cpp"] ==
            "ce0fd63d0d2efa910ee0f748cb7f536c73e316b70c9d3b1297b9efdf58e4ffd5",
            "different reference receiver")
    w=campaign.arrays(BANK)
    state=dict(start=campaign.now(), status="running", stage=stage, origin="synthetic",physical_ues=0,
               hardware_access=False,platform=platform.platform(), environment=campaign.version(),
               source=sources(),receiver=digest(BANK/"freeze.json"),commit=commit,grant=env["grant"],
               models=env["models"], plan=P,choice=choice,profile=profile,order=list(map(name,jobs)),
               inputs={str(k):bank.verify(data,k,36) for k in dict.fromkeys(j[:2] for j in jobs)},
               records={})
    if stage=="aa":
        require(all(state["inputs"][k]==env["inputs"][k] for k in state["inputs"]), "development bank drift")
    else:
        generation=read(root/"generation.json")
        require(generation["choice"]==choice and generation["source"]==sources()
                and generation["profile"]==profile and generation["status"]=="complete","unsealed new data")
        state["generation"]=digest(root/"generation.json")
    save(folder/"freeze.json",state)
    state["freeze"]=digest(folder/"freeze.json")
    mf=folder/"manifest.json"
    save(mf,state)
    try:
        prev=x=None
        for i,j in enumerate(jobs,1):
            seed,db,load,arm,p,rep=j
            key=seed,db
            if key!=prev:
                x=None
                x=replay.samples(data,key,36)
                prev=key
            expected=state["inputs"][str(key)]["adc.cf32le"]
            require(sha256(x).hexdigest()==expected,"ADC mismatch")
            rows,events,stats,trace=execute(p,x,g,w,arm,load,stage!="fixed")
            require(sha256(x).hexdigest()==expected and all(
                sha256(v).hexdigest()==state["models"][k+".f32"] for k,v in w.items()), "input mutation")
            path=folder/name(j)
            np.savez(path,rows=rows,events=events,pacing=trace)
            state["records"][path.name]=dict(job=list(j),stats=stats,sha256=digest(path),end=campaign.now())
            save(mf,state)
            print(campaign.now(),stage,i,"/",len(jobs),path.name,stats["qos"],flush=True)
        require(state["source"]==sources() and list(state["records"])==state["order"],"campaign drift")
        campaign.validate(BANK,g,36,raw=False)
        state["status"]="complete"
    except BaseException:
        (folder/"failure.log").write_text(traceback.format_exc())
        state["status"]="failed"
        raise
    finally:
        state["end"]=campaign.now()
        save(mf,state)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("aa","new"))
    parser.add_argument("output",type=Path)
    parser.add_argument("--choice",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    root=args.output.resolve()
    if args.stage=="aa":
        run(root,"aa",prior.parameters())
    else:
        require(args.choice and args.workers>0,"requires a locked A/A selection and positive workers")
        choose=args.choice.resolve()
        key=selection(choose)
        stamp=digest(choose)
        generate(root,choose,args.workers)
        g=prior.parameters()
        for mode in ("host","fixed"):
            require(digest(choose)==stamp and selection(choose)==key,"selection drift")
            run(root,mode,g,key,stamp)


if __name__=="__main__":
    main()
