"""Post-run, read-only diagnostics and aggregate-only local tables for Mac timing."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from itertools import product
from math import isclose

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/"build/mac-timing"
NS=1000000
N=36*324


def check(x,msg):
    if not x:
        raise ValueError(msg)


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(path,records):
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(records)


def sealed(folder,stage):
    log=read(folder/"review/manifest.json")
    m=read(folder/stage/"manifest.json")
    check(log["status"]==m["status"]=="complete" and m["stage"]==stage
          and log["runs"][stage]==digest(folder/stage/"manifest.json")
          and m["source"]==log["source"] and m["plan"]==log["plan"]
          and list(m["records"])==m["order"],"broken chain of custody")
    for k,h in log["tables"].items():
        check(h==digest(folder/"review"/k),"modified table "+k)
    return m


def p99(x):
    return float(np.quantile(x,.99,method="inverted_cdf"))


def columns(r,e,t,load,profile):
    # CRC is a valid surrogate here only after checking zero undetected errors
    # against the independent truth audit, once per job.
    elapsed=r["ready"]-r["target"]
    delay=(r["index"]%81==67)&(load=="blocked")
    late=elapsed>=NS
    first=(r["status"]==0)&(e["primary"]>0)
    success=(r["crc"]==1)&~late
    fail=(r["status"]==0)&(e["primary"]==0)
    lag=r["returned"]-r["due"]
    check((lag>=0).all() and (late|~delay).all(),"invalid timing")
    started_late=r["start"]-r["target"]>=NS
    slept=np.zeros(len(r),bool)
    past=np.zeros_like(slept)
    overshoot=np.zeros(len(r),np.int64)
    if len(t):
        guard=t["guard"]
        requested=t["slack"]-guard
        if profile=="bounded":
            requested=np.minimum(requested,110000)
        used=t["slept"]>0
        check(np.all(t["slept"][used]-t["overshoot"][used]<=requested[used])
              and not np.any(used & (t["recovering"]!=0)),"invalid wait record")
        # Link a sleep at the end of j to j+1 in the same run only.
        slept[1:]=used[:-1]
        past[1:]=(used & (requested+t["overshoot"]>t["slack"]))[:-1]
        overshoot[1:]=t["overshoot"][:-1]
    return dict(elapsed=elapsed,on=success,first=first,forced=delay,late=late,lag=lag,
                release=r["due"]-r["target"],assemble=r["last"]-r["returned"],
                read_late=r["returned"]-r["target"]>=NS,
                bp=r["bp"]>0,cpu=r["cpu"],started_late=started_late,
                slept=slept,past=past,overshoot=overshoot,skip=e["skip_time"]>0,
                fail=fail,take=e["action"]>0,score=e["us"],retry=e["retry_ns"],
                receive=r["ready"]-r["start"],blocked=r["start"]-r["last"])


def unpack(folder,stage,m):
    table=rows(folder/"review"/("jobs.csv" if stage=="aa" else "host_jobs.csv"))
    check(len(table)==len(m["order"]),"missing job")
    data={}
    for i,(name,row) in enumerate(zip(m["order"],table,strict=True),1):
        rec=m["records"][name]
        spec=tuple(rec["job"])
        fields=("seed","snr","load","arm","profile","rep")
        check(tuple(row[k] for k in fields)==tuple(map(str,spec)) and spec not in data
              and int(row["order"])==i and int(row["undetected"])==0,"job mismatch")
        p=folder/stage/name
        check(digest(p)==rec["sha256"],"corrupt samples "+name)
        with np.load(p,allow_pickle=False) as z:
            d=columns(z["rows"],z["events"],z["pacing"],spec[2],spec[4])
        for k,src in (("on","on"),("fail","fail"),("late","timeouts"),("take","retries")):
            check(len(d[k])==N and d[k].sum()==int(row[src]),"row totals")
        check(isclose(d["elapsed"].mean()/1e3,float(row["mean_us"])),"clock mismatch")
        data[spec]=d
    return data


def describe(data,keys):
    def stack(k):
        return np.stack([[data[j+(i,)][k] for i in (1,2)] for j in keys])
    t,on,first,late,forced=(stack(k) for k in ("elapsed","on","first","late","forced"))
    check(np.array_equal(first[:,0],first[:,1]) and np.array_equal(forced[:,0],forced[:,1]),"unpaired")
    dt=np.abs(t[:,0]-t[:,1])/1e3
    dx=np.abs(on[:,0].sum(-1)-on[:,1].sum(-1))
    diff=on[:,0]^on[:,1]
    missed=late&~forced
    slept=stack("slept")
    wake=stack("overshoot")[slept]
    used=stack("take")
    return dict(arrivals=t.size,paired=dt.size,repeat_abs_mean_us=dt.mean(),repeat_abs_p99_us=p99(dt),
        repeat_on_flips=diff.sum(),repeat_first_flips=(diff&first[:,0]).sum(),
        abs_count_mean=dx.mean(),abs_count_max=dx.max(),timeouts=late.sum(),
        unforced=missed.sum(),unforced_with_bp=(missed&stack("bp")).sum(),
        unforced_after_sleep=(missed&slept).sum(),unforced_after_late_wake=(missed&stack("past")).sum(),
        unforced_start_late=(missed&stack("started_late")).sum(),
        chain_extra=(late[...,:-1]&late[...,1:]).sum(),
        wake_median_us=np.median(wake)/1e3 if wake.size else "",
        wake_p99_us=p99(wake)/1e3 if wake.size else "",late_wake=stack("past").sum(),
        mean_us=t.mean()/1e3,p99_us=p99(t)/1e3,read_lag_p99_us=p99(stack("lag"))/1e3,
        pre_rx_wait_us=stack("blocked").mean()/1e3,receive_us=stack("receive").mean()/1e3,
        rx_thread_us=stack("cpu").mean()/1e3,guard_rejected=stack("skip").sum(),
        score_us=stack("score")[stack("fail")].astype(np.float64).mean(),
        retries=used.sum(),retry_us=stack("retry")[used].mean()/1e3 if used.any() else "",
        late_retries=(used&late).sum(),retry_ms=stack("retry").sum()/1e6)

def peak(d):
    # Stages at the same arrival, never the sum of maxima at unrelated indices.
    i=int(np.argmax(d["elapsed"]))
    fields=("release","lag","assemble","blocked","receive")
    check(sum(d[k][i] for k in fields)==d["elapsed"][i],"unaccounted peak")
    return dict(peak_index=i,peak_us=d["elapsed"][i]/1e3,
                **{"peak_"+k+"_us":d[k][i]/1e3 for k in fields},
                peak_rx_cpu_us=d["cpu"][i]/1e3,
                previous_debt_us=max(d["elapsed"][i-1]-NS,0)/1e3 if i else "",
                previous_sleep=int(d["slept"][i]),peak_first_pass=int(d["first"][i]))


def repeat_checks(folder,label,stage,manifest,peaks):
    data=unpack(folder,stage,manifest)
    for i,(key,d) in enumerate(data.items(),1):
        seed,db,load,arm,p,rep=key
        peaks.append(dict(study=label,order=i,seed=seed,snr=db,load=load,arm=arm,
                          profile=p,rep=rep,**peak(d)))
    out=[]
    for p in sorted({k[4] for k in data}):
        for who,load in product(("both","Net","Quad"),("all","normal","blocked")):
            ks=sorted(k[:-1] for k in data if k[4]==p and k[5]==1
                      and who in (k[3],"both") and load in (k[2],"all"))
            check(len(ks)>0,"repeat coverage")
            out.append(dict(study=label,profile=p,arm=who,load=load,**describe(data,ks)))
    if stage=="aa":
        table=rows(folder/"review/profiles.csv")
        for r in table:
            z=next(row for row in out if row["profile"]==r["profile"]
                   and row["arm"]=="both" and row["load"]=="all")
            for k,v in (("repeat_abs_p99_us","paired_abs_p99_us"),("abs_count_mean","avg_abs_count"),
                        ("repeat_on_flips","all_disagreements"),("repeat_first_flips","first_disagreements"),
                        ("chain_extra","consecutive_late"),("unforced","unforced_timeouts")):
                check(isclose(z[k],float(r[v])),"repeat mismatch "+k)
    return out


def equal_counts(a,b):
    # Descriptive common-prefix check, never used to change a single live decision.
    qa,qb=(x["take"].reshape(-1,324) for x in (a,b))
    cap=np.minimum(qa.sum(-1),qb.sum(-1))[:,None]
    return [(q & (q.cumsum(-1)<=cap)).ravel() for q in (qa,qb)]


def exclusive(delta,other,arm):
    # All first-pass differences are deadline crossings. Report the earliest
    # stage that missed the deadline, without assigning an OS or radio cause.
    miss=delta["first"]&delta["late"]&other["on"]
    read=miss&delta["read_late"]
    queued=miss&delta["started_late"]&~read
    receiver=miss&~delta["started_late"]
    check((read|queued|receiver).sum()==miss.sum()
          and not (read&receiver).any(),"noncausal stage ordering")
    return {arm+"_late_"+stage:x.sum() for stage,x in (
        ("read",read),("wait",queued),("rx",receiver))}


def audit_new(folder,m):
    data=unpack(folder,"host",m)
    lines=[]
    contrast=[]
    plan=m["plan"]
    for s,db,load,i in product(plan["seeds"],plan["snr"],plan["cpu"],plan["rounds"]):
        a,p="Net",m["profile"]
        u=data[s,db,load,a,p,i]
        v=data[s,db,load,"Quad",p,i]
        na,nb=equal_counts(u,v)
        check(na.sum()==nb.sum() and np.array_equal(u["fail"],v["fail"]),"different comparison")
        change=(na&u["on"]).astype(int)-(nb&v["on"])
        contrast.append(change.reshape(36,324).sum(1))
        first=(u["on"]&u["first"]).sum()-(v["on"]&v["first"]).sum()
        rescue=(u["on"]&u["fail"]).sum()-(v["on"]&v["fail"]).sum()
        total=u["on"].sum()-v["on"].sum()
        check(first+rescue==total,"unexplained gap")
        mask=u["take"]^v["take"]
        one=exclusive(u,v,"mlp")
        two=exclusive(v,u,"quad")
        check(sum(two.values())-sum(one.values())==first,"first-pass decomposition")
        lines.append(dict(seed=s,snr=db,load=load,round=i,total=total,first=first,rescue=rescue,
            mlp_on=u["on"].sum(),quad_on=v["on"].sum(),
            mlp_only=(mask&u["take"]).sum(),quad_only=(mask&v["take"]).sum(),
            mlp_only_on=(mask&u["take"]&u["on"]).sum(),quad_only_on=(mask&v["take"]&v["on"]).sum(),
            shared=(u["take"]&v["take"]).sum(),matched_retries=na.sum(),
            matched_mlp_on=(u["on"]&na).sum(),matched_quad_on=(v["on"]&nb).sum(),**one,**two))
    d=np.stack(contrast).reshape(3,12,36)
    return lines,diagnose_prefix(d,lines,plan)


def diagnose_prefix(d,lines,plan):
    """Resample entire trajectories within batch and clock/CFO stratum as in stats.weights."""
    check(d.shape==(3,12,36) and len(lines)==36,"incomplete paired prefix")
    check([r["matched_mlp_on"]-r["matched_quad_on"] for r in lines]==d.sum(2).ravel().tolist(),
          "matched prefix drift")
    rng=np.random.default_rng(plan["rng"])
    w=np.zeros((plan["bootstrap"],3,36))
    for seed in range(3):
        for group in range(9):
            w[:,seed,group::9]=rng.multinomial(4,[.25]*4,len(w))
    sample=(w*d.sum(1)).sum(axis=(1,2))/36
    lo,hi=np.percentile(sample,[2.5,97.5])
    return dict(matched_retries=sum(int(r["matched_retries"]) for r in lines),
                mlp_on=sum(int(r["matched_mlp_on"]) for r in lines),
                quad_on=sum(int(r["matched_quad_on"]) for r in lines),
                difference=int(d.sum()),by_seed=d.sum((1,2)).tolist(),
                by_round=d.reshape(3,6,2,36).sum((0,1,3)).tolist(),
                per_run=float(d.sum()/36),lower=float(lo),upper=float(hi))


def reconcile(folder,lines):
    pairs=rows(folder/"review/pairs.csv")
    host={r["group"]:r for r in pairs if r["clock"]=="host"}
    total=host["all"]
    for k in ("first","rescue","total"):
        check(sum(r[k] for r in lines)==int(total[k]),"aggregate mismatch")
    check([r["total"] for r in lines]==list(map(int,total["by_run"].split())),"run mismatches")
    check(len(lines)==36 and len(pairs)==202,"incomplete new result")
    keys=set(("all","normal","blocked","round1","round2"))|{str(r["seed"]) for r in lines}
    passed=float(total["lo"])>0 and all(int(host[k]["total"])>0 for k in keys)
    check(passed==read(folder/"review/manifest.json")["passed"],"gate mismatch")
    return passed


def collect(first,second,new,dest):
    dest.mkdir(parents=True)
    config={}
    detail=[]
    profiles=[]
    peaks=[]
    for folder,tag,stage in ((first,"selection","aa"),(second,"followup","aa"),(new,"heldout","host")):
        m=sealed(folder,stage)
        if not config:
            frozen={k:m[k] for k in ("models","receiver","grant","commit","platform")}
            old=m["inputs"]
        check(all(m[k]==v for k,v in frozen.items()),"different reference")
        if stage=="aa":
            check(m["inputs"]==old,"different control inputs")
            profiles.extend(dict(study=tag,**r) for r in rows(folder/"review/profiles.csv"))
        config[tag]=dict(replay=digest(folder/stage/"manifest.json"),
                         review=digest(folder/"review/manifest.json"),start=m["start"],end=m["end"])
        detail.extend(repeat_checks(folder,tag,stage,m,peaks))
    check(m["choice"]==digest(first/"review/choice.json"),"changed configuration")
    check(sealed(new,"fixed")["inputs"]==m["inputs"],"different inputs")
    lines,diag=audit_new(new,m)
    config["offline_host_prefix"]=diag
    config["passed"]=reconcile(new,lines)
    for name,r in (("controls",profiles),("repeats",detail),("delivery",lines),("peaks",peaks)):
        save(dest/(name+".csv"),r)
    for name in ("pairs","summary","costs","sensitivity"):
        r=rows(new/("review/"+name+".csv"))
        if name=="pairs":
            hide={"by_run","trace_delta","rescue_trace","equal_trace"}
            r=[{k:v for k,v in t.items() if k not in hide} for t in r]
        save(dest/(name+".csv"),r)
    config.update(reference=frozen["commit"],platform=frozen["platform"],analyzer=digest(Path(__file__)),
                  files={p.name:digest(p) for p in sorted(dest.glob("*.csv"))})
    (dest/"summary.json").write_text(json.dumps(config,indent=2)+"\n")
    print("PASS aggregate checks. Host stability gate",config["passed"])


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output",type=Path)
    ap.add_argument("--first",type=Path,default=DEFAULT/"control-01")
    ap.add_argument("--second",type=Path,default=DEFAULT/"control-02")
    ap.add_argument("--new",type=Path,default=DEFAULT/"test-01")
    opts=ap.parse_args()
    collect(opts.first,opts.second,opts.new,opts.output)
