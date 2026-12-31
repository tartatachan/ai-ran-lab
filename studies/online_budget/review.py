"""Post-run verification of paired CPU and fixed-cost replays, including rejected actions."""
import argparse
from itertools import product
from pathlib import Path
import traceback

import numpy as np
from replication import audit,bank,campaign,check,order as original,prior,replay,report,stats
from replication.bank import digest,read,save,require
from . import audit_policy
from . import run as online
from .run import P,BANK,filename

N=36*324
CONTRASTS={"online":("online_Net","online_Quad"),"legacy":("legacy_Net","legacy_Quad"),
           "net_change":("online_Net","legacy_Net"),"quad_change":("online_Quad","legacy_Quad"),
           "vs_previous_quad":("online_Net","legacy_Quad")}
CLOCKS=("host","fixed")
write=report.write_table


def sealed(root,study=online):
    P,sources,order=study.P,study.sources,study.order
    token=digest(root/"freeze.json")
    progress=read(root/"progress.json")
    f=read(root/"freeze.json")
    require(progress["status"]=="complete" and progress["freeze"]==token and progress["source"]==sources()
            and f["sources"]==sources() and f["receiver"]==digest(BANK/"freeze.json")
            and f["plan"]==P and progress["plan"]==P and f["origin"]=="synthetic"
            and not f["hardware_access"] and f["physical_ues"]==0,"unsealed study")
    runs={k:read(root/k/"manifest.json") for k in CLOCKS}
    last=f["generated"]
    for k,m in runs.items():
        require(m["stage"]==k and m["status"]=="complete" and m["freeze"]==token
                and last<=m["start"]<=m["end"] and list(m["records"])==f["order"][k]
                ==list(map(filename,order(k))),"missing or changed replay "+k)
        last=m["end"]
    require(last<=progress["end"],"invalid finish")
    return f,runs


def collect(root,out,log,study=online):
    P,NEW=study.P,study.NEW
    methods=[p+"_"+a for p,a in product(P["policies"],P["arms"])]
    frozen,runs=sealed(root,study)
    g=prior.parameters()
    w,selector=study.review_inputs(root,frozen,g)
    arrays={clock:{m:[] for m in methods} for clock in CLOCKS}
    jobs={clock:[] for clock in CLOCKS}
    scenarios=[]
    for s,db in NEW:
        key=s,db
        require(frozen["inputs"][str(key)]==bank.verify(root,key,36),"data drift")
        truth=report.snapshot(bank.folder(root,key)/"truth.npz")
        if db==P["snr"][0]:
            scenarios.append(report.scenario(truth,36))
        # No dense reference, payload or terminal label enters the timed receiver.
        x=replay.samples(root,key,36)
        h,u,_=replay.run(x,g,w["phase"],w["proposal"])
        del x
        path=out/f"probe-{s}-{db}.npz"
        np.savez(path,rows=h,events=u)
        log["probe"][path.name]=digest(path)
        pred={}
        for k in CLOCKS:
            host=k=="host"
            m=runs[k]
            for load,i,p,a in product(P["cpu"],P["rounds"] if host else [0],P["policies"],P["arms"]):
                j=s,db,load,p,a,i
                name=filename(j)
                path=root/k/name
                rec=m["records"][name]
                require(rec["job"]==list(j) and rec["sha256"]==digest(path),"wrong job "+name)
                snap=report.snapshot(path)
                r,e,st=snap["rows"],snap["events"],rec["stats"]
                y=audit_policy.check_job(r,e,st,(h,u),truth["tb"],a,p,load,host,w[a],selector)
                pred.setdefault(a,e["probability"].copy())
                require(np.array_equal(pred[a],e["probability"]),"score changed across treatments")
                method=p+"_"+a
                row=dict(clock=k,seed=s,snr=db,load=load,policy=p,arm=a,rep=i,method=method,
                         order=frozen["order"][k].index(name)+1,**stats.metric(y,np.ones(N,bool)))
                row.update(veto=int(e["skip_time"].sum()),rejected=int(e["rejected"].sum()),
                           full_quota=int((y["take"].reshape(-1,324).sum(1)==12).sum()))
                require(row["fail"]==row["retries"]+row["veto"]+row["rejected"],"missing decisions")
                if host:
                    require(st["cpu_ns"]>0,"missing CPU measurement")
                    y.update(cpu=r["cpu"].copy(),decision=e["us"].astype(float),
                             retry=e["retry_ns"].copy(),lag=r["returned"]-r["due"],
                             before=r["start"]-r["target"])
                    row.update(process_cpu_us=st["cpu_ns"]/N/1000,thread_us=r["cpu"].mean()/1000,
                               peak_us=y["elapsed"].max()/1000,lag_peak_us=y["lag"].max()/1000)
                jobs[k].append(row)
                arrays[k][method].append(y)
        print("Audited",s,db,flush=True)
    for k in CLOCKS:
        rows=sorted(jobs[k],key=lambda r:r["order"])
        require([r["order"] for r in rows]==list(range(1,len(rows)+1)),"run indexing")
        write(out,k+"_jobs",rows)
        shape=3,len(stats.cases(k)),36,324
        for meth,v in arrays[k].items():
            arrays[k][meth]={f:np.stack([r[f] for r in v]).reshape(shape) for f in v[0]}
        for col in ("fail","possible","valid"):
            base=arrays[k][methods[0]][col]
            require(all(np.array_equal(v[col],base) for v in arrays[k].values()),"unmatched opportunities")
    return arrays,np.stack(scenarios),jobs


def gate(rows,P=P):
    required=["all","normal","blocked","round1","round2",*map(str,P["seeds"])]
    if not all(k in rows for k in required):
        return False
    aligned={**rows,**{str(old):rows[str(s)] for old,s in
                     zip(original.PLAN["seeds"],P["seeds"],strict=True)}}
    return bool(check.gate(aligned))


def costs(arms,host_jobs):
    for m,v in arms.items():
        rows=[r for r in host_jobs if r["method"]==m]
        take,fail,late=v["take"],v["fail"],v["timedout"]
        require(len(rows)==36 and take.sum()==sum(r["retries"] for r in rows),"cost denominator")
        gaps=np.abs(np.diff(v["elapsed"].reshape(3,6,2,36,324),axis=2)).ravel()
        yield dict(method=m,arrivals=take.size,failures=fail.sum(),traces=take.size//324,retries=take.sum(),
                   per_trace=take.sum(-1).mean(),full_quota=sum(r["full_quota"] for r in rows),
                   veto=sum(r["veto"] for r in rows),rejected=sum(r["rejected"] for r in rows),
                   rescued_on=(v["on"]&fail).sum(),hit_pct=100*(v["on"]&fail).sum()/take.sum(),
                   over_2ms=(v["elapsed"]>=2_000_000).sum(),
                   already_late=(v["before"]>=1_000_000).sum(),
                   peak_us=v["elapsed"].max()/1e3,late_retries=(late&take).sum(),
                   pre_rx_late_correct=((v["before"]>=1_000_000)&~fail&v["good"]).sum(),
                   score_us=v["decision"][fail].mean(),
                   score_p95_us=np.quantile(v["decision"][fail],.95,method="inverted_cdf"),
                   score_p99_us=np.quantile(v["decision"][fail],.99,method="inverted_cdf"),
                   retry_us=v["retry"][take].mean()/1e3,
                   decision_ms=v["decision"][fail].sum()/1e3,retry_ms=v["retry"].sum()/1e6,
                   thread_us=v["cpu"].mean()/1e3,process_cpu_us=np.mean([r["process_cpu_us"] for r in rows]),
                   repetition_p99_us=np.quantile(gaps,.99,method="inverted_cdf")/1e3)

def overlap(clock,tag,a,b,w):
    # Offline diagnostic only. Never use the realized count to change a decision.
    x,y=stats.common_prefix(a["take"],b["take"])
    delta=a["take"].sum(-1)-b["take"].sum(-1)
    left=a["on"]&x
    right=b["on"]&y
    d=left.astype(int)-right
    runs=delta.shape[0]*delta.shape[1]
    lo,hi=np.percentile(w@d.sum((1,3)).ravel()/runs,[2.5,97.5])
    one=a["take"]&~b["take"]
    two=b["take"]&~a["take"]
    return dict(clock=clock,contrast=tag,traces=delta.size,equal_count_traces=(delta==0).sum(),
                mean_abs_count=np.abs(delta).mean(),extra_attempts=delta.sum(),
                a_only=one.sum(),b_only=two.sum(),a_only_on=(a["on"]&one).sum(),
                b_only_on=(b["on"]&two).sum(),both=(a["take"]&b["take"]).sum(),
                prefix_tries=x.sum(),prefix_a_on=left.sum(),prefix_b_on=right.sum(),
                prefix_gain=d.sum(),prefix_lo=lo,prefix_hi=hi)


def interaction(clock,data,w,policies=P["policies"]):
    a,b=policies
    # Marginal difference of the two same-model controller changes.
    def effect(k):
        return (data[a+"_Net"][k].astype(int)-data[b+"_Net"][k]
                -data[a+"_Quad"][k]+data[b+"_Quad"][k])
    change=effect("on")
    n=change.shape[0]*change.shape[1]
    for metric,t in (("delivery",change),("rescue",change*data[a+"_Net"]["fail"]),
                     ("attempts",effect("take"))):
        lo,hi=np.percentile(w@t.sum((1,3)).ravel()/n,[2.5,97.5])
        yield dict(clock=clock,metric=metric,total=t.sum(),per_run=t.sum()/n,lo=lo,hi=hi)


def check_mask(mask,shape):
    # The reference scope counts packets per job, not per 324-packet trajectory.
    require(mask.shape[:2]==shape[:2] and mask.shape[2:]==(36,324)
            and np.all(mask.sum(axis=(-2,-1))==shape[2])
            and np.all(mask.sum(axis=-1)*36==shape[2]),"unexpected subgroup")


def summarize(out,arrays,scenes,jobs,study=online):
    P=study.P
    methods=[p+"_"+a for p,a in product(P["policies"],P["arms"])]
    contrasts=getattr(study, "CONTRASTS", CONTRASTS)
    gates=getattr(study, "GATES", P["policies"])
    weights={i:stats.weights(i) for i in (1,3)}
    summaries,pairs,diag,sens,joint=[],[],[],[],[]
    for k,data in arrays.items():
        host=k=="host"
        scopes=check.scopes(k)
        for tag,ix,cells,cohort in stats.selections(k):
            name=tag if cohort is None else str(P["seeds"][cohort])
            s=slice(None) if cohort is None else slice(cohort,cohort+1)
            subset={m:{f:v[f][s][:,ix] for f in report.KEEP} for m,v in data.items()}
            valid=np.ones_like(scenes[s],bool) if cells is None else np.isin(scenes[s],cells)
            mask=np.broadcast_to(valid[:,None],subset[methods[0]]["on"].shape)
            check_mask(mask,scopes[tag])
            figures={}
            for method,values in subset.items():
                r=stats.metric(values,mask)
                check.metric(r,int(np.prod(scopes[tag])))
                figures[method]=r
                summaries.append(dict(clock=k,group=name,method=method,**r))
            for label,(a,b) in contrasts.items():
                compare=stats.compare(subset[a],subset[b],mask,weights[len(mask)],not host and tag=="all")
                row=dict(clock=k,group=name,contrast=label,a=a,b=b,**compare)
                check.validate_pair(row,figures[a],figures[b],scopes[tag])
                pairs.append(row)
                if tag=="all":
                    diag.append(overlap(k,label,data[a],data[b],weights[3]))
                    on=([r["on"] for r in jobs[k] if r["method"]==m] for m in (a,b))
                    per_job=np.subtract(*on)
                    require(check.integers(row["by_run"])==per_job.tolist(),"job-level totals")
                    if host:
                        sens.append(dict(contrast=label,**stats.sensitivity(per_job)))
        joint.extend(interaction(k,data,weights[3],P["policies"]))
    require(len(summaries)==202*len(methods) and len(pairs)==202*len(contrasts),"coverage")
    idx={(r["clock"],r["group"],r["contrast"]):r for r in pairs}
    require(len(idx)==len(pairs),"duplicate comparison")
    check.check_intervals(idx)
    verdict={}
    for key in contrasts:
        records={r["group"]:r for r in pairs if r["clock"]=="host" and r["contrast"]==key}
        if key in gates:
            verdict[key]=gate(records,P)
        r=records["all"]
        print(key,r["total"],"rescue",r["rescue"],"first",r["first"],"CI",r["lo"],r["hi"],flush=True)
    require(all(idx[k,"all",P["policies"][0]]["total"]-idx[k,"all",P["policies"][1]]["total"]
                ==idx[k,"all","net_change"]["total"]-idx[k,"all","quad_change"]["total"]
                for k in CLOCKS),"interaction totals")
    for key,table in (("summary",summaries),("pairs",pairs),("costs",list(costs(arrays["host"],jobs["host"]))),
                      ("overlap",diag),("interaction",joint),("sensitivity",sens)):
        write(out,key,table)
    return verdict


def main(study=online):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root",type=Path)
    ap.add_argument("report",type=Path)
    args=ap.parse_args()
    root,out=args.root.resolve(),args.report.resolve()
    require(out.parent==root,"score inside the sealed run in a fresh folder")
    out.mkdir()
    scorers=[Path(m.__file__) for m in (stats,check,audit_policy,audit,report)]+[Path(__file__)]
    inputs=[root/k for k in ("freeze.json","progress.json","host/manifest.json","fixed/manifest.json")]
    log=dict(start=campaign.now(),status="running",probe={},scorers={f.name:digest(f) for f in scorers},
             runs={str(p.relative_to(root)):digest(p) for p in inputs})
    try:
        log["gate"]=summarize(out,*collect(root,out,log,study),study=study)
        sealed(root,study)
        require(all(digest(f)==log["scorers"][f.name] for f in scorers)
                and all(digest(root/k)==v for k,v in log["runs"].items()),"review drift")
        log["tables"]={f.name:digest(f) for f in sorted(out.glob("*.csv"))}
        log["status"]="complete"
        print("Original gate",log["gate"],flush=True)
    except BaseException:
        log["status"]="failed"
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        log["end"]=campaign.now()
        save(out/"manifest.json",log)


if __name__=="__main__":
    main()
