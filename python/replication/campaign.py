"""Write-once study phases. Timed jobs never receive the evaluator's payloads."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import platform
import sys
import traceback

import numpy as np

from . import bank, order, replay
from .bank import require, read, save, digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ("phase","proposal","Table","Quad","Net")
FILES = [k+".f32" for k in MODELS] + ["phase-fit.json","calibration.json"]


def now():
    return datetime.now(timezone.utc).isoformat()


def version():
    from importlib import metadata
    return dict(python=sys.version.split()[0], machine=platform.machine(), os=platform.system(),
                release=platform.release(), packages={p:metadata.version(p)
                for p in ("sionna-no-rt","torch","numpy","scipy")})


def sources():
    files = [ROOT/"build/replication.so", ROOT/"Makefile", ROOT/"locks/macos-arm64-cp311.txt"]
    for directory in ("src","include","experiments"):
        files += [p for p in (ROOT/directory).rglob("*") if p.suffix in (".cpp",".h",".hpp",".c")]
    files += [HERE/k for k in ("bank.py","channel.py","order.py","plan.json","budget.json",
              "learn.py","prior.py","propose.py","replay.py","phase.json","phase.py","campaign.py")]
    files += [HERE.parent/k for k in ("native.py","fit.py","waveform.py")]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}


def split(traces):
    require(traces in (9,36),"unknown profile")
    return "full" if traces==36 else "smoke"


def jobs(clock,traces):
    split(traces)
    q=order.schedule(clock)
    if traces==36:
        return q
    # Integration exercise only. No significance calculation on a reduced design.
    return [j for j in q if j[0]==order.PLAN["seeds"][0] and j[1]==5 and j[-1]<2]


def inputs(root,traces,raw):
    return {str(key):bank.verify(root,key,traces,raw) for key in bank.ALL}


def model_hashes(root):
    return {k:digest(root/"models"/k) for k in FILES}


def arrays(root):
    return {k:np.fromfile(root/"models"/(k+".f32"),"<f4") for k in MODELS}


def grant_hashes(g):
    return {k:sha256(getattr(g,k)).hexdigest() for k in ("coeff","ptr","col","mapping")}


def freeze(root,g,traces,start,source):
    require(source==sources(),"implementation changed during fitting")
    state=dict(start=start,end=now(),profile=split(traces),origin="synthetic",physical_ues=0,
               hardware_access=False,version=version(),source=source,plan=order.PLAN,
               models=model_hashes(root),grant=grant_hashes(g),inputs=inputs(root,traces,True),
               distinct_payloads=bank.check_split(root,bank.ALL,traces))
    for key in ("host","fixed"):
        state[key]=list(map(order.name,jobs(key,traces)))
    require(not (root/"freeze.json").exists(), "already frozen")
    save(root/"freeze.json",state)
    return state


def validate(root,g,traces,raw=True):
    m=read(root/"freeze.json")
    require(m["profile"]==split(traces) and m["plan"]==order.PLAN and m["version"]==version()
            and m["source"]==sources() and m["models"]==model_hashes(root)
            and m["grant"]==grant_hashes(g) and m["inputs"]==inputs(root,traces,raw)
            and m["origin"]=="synthetic" and m["physical_ues"]==0 and not m["hardware_access"],
            "inputs, environment or code changed since freeze")
    for clock in ("host","fixed"):
        require(m[clock]==list(map(order.name,jobs(clock,traces))),"job order changed")
    return m


def measure(root,g,traces,clock):
    m=validate(root,g,traces,raw=False)
    w=arrays(root)
    directory=root/clock
    directory.mkdir()
    trace=dict(start=now(),clock=clock,freeze=digest(root/"freeze.json"),
               status="running",records={})
    manifest=directory/"manifest.json"
    save(manifest,trace)
    try:
        last=iq=None
        sequence=jobs(clock,traces)
        for i,j in enumerate(sequence,1):
            seed,db,load,arm,_=j
            key=seed,db
            if key!=last:
                iq=None
                iq=replay.samples(root,key,traces)
                last=key
            expected=m["inputs"][str(key)]["adc.cf32le"]
            require(sha256(iq).hexdigest()==expected,"unpaired input")
            rows,events,stats=replay.run(iq,g,w["phase"],w["proposal"],w[arm],
                                         paced=clock=="host",blocked=load=="blocked")
            require(sha256(iq).hexdigest()==expected and
                    all(sha256(x).hexdigest()==m["models"][k+".f32"] for k,x in w.items()),
                    "mutable samples or model")
            name=order.name(j)
            path=directory/name
            np.savez(path,rows=rows,events=events)
            trace["records"][name]=dict(job=list(j),stats=stats,end=now(),sha256=digest(path))
            save(manifest,trace)
            print(now(),clock,i,"/",len(sequence),name,flush=True)
        validate(root,g,traces,raw=False)
        require(list(trace["records"])==m[clock],"missing records")
        trace["status"]="complete"
    except BaseException:
        trace["status"]="failed"
        (directory/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        trace["end"]=now()
        save(manifest,trace)
