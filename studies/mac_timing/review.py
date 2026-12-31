"""Post-measurement checks. Never expose a test label or an oracle to the receiver."""
import argparse
from itertools import product
from pathlib import Path
import traceback

import numpy as np
from replication import audit, bank, campaign, check, order as original, prior, replay, report, stats
from replication.bank import digest, read, require, save
from .runtime import BANK, HERE, PLAN as P, SLOT
from .trial import ARM, CASES, NEW, PROFILES, name, order, selection, sources

N = 36 * 324
NS = 1000000
CONFIG = dict(count=N, traces=36, shard=324)
KEEP = tuple(report.KEEP)
write_table = report.write_table


def quantile(x, q):
    return float(np.quantile(x,q,method="inverted_cdf"))


def delta(y,z):
    require(np.array_equal(y["first"],z["first"]) and np.array_equal(y["forced"],z["forced"]),
            "unmatched first pass")
    missed = y["first"] & ~y["forced"] & (y["timedout"] != z["timedout"])
    gap = np.abs(y["elapsed"]-z["elapsed"])
    return dict(first_disagreements=int(missed.sum()),
                all_disagreements=int((y["on"] != z["on"]).sum()),
                abs_count=abs(int(y["on"].sum())-int(z["on"].sum())),
                abs_p99_us=abs(quantile(y["elapsed"],.99)-quantile(z["elapsed"],.99))/1e3,
                abs_time_mean_us=gap.mean()/1e3,abs_time_p95_us=quantile(gap,.95)/1e3,
                abs_time_p99_us=quantile(gap,.99)/1e3)


def backlog(late):
    # A late packet is still outstanding at the next scheduled arrival.
    late=late.reshape(-1)
    begin=np.flatnonzero(late & ~np.r_[False,late[:-1]])
    end=np.flatnonzero(late & ~np.r_[late[1:],False])+1
    lengths=end-begin
    return int((lengths>=2).sum()),int(lengths.max(initial=0)),int(np.maximum(lengths-1,0).sum())


def paced_info(y,r,t,st):
    late=y["timedout"]
    series,longest,chains=backlog(late)
    extra=late & ~y["forced"]
    primary=extra & y["first"]
    lag=r["returned"]-r["due"]
    correct=y["on"]
    carry=np.maximum(0,r["ready"][:-1]-r["target"][1:])
    used=t["slept"]>0
    require(not len(t) or (t.dtype==SLOT and len(t)==N and
            np.array_equal(t["slack"],NS-y["elapsed"]) and
            not (used & (t["recovering"]>0)).any() and
            not (used & (t["slack"]<t["guard"]+90000)).any()),"invalid pacing trace")
    return dict(qos=st["qos"],process_cpu_us=st["cpu_ns"]/N/1e3,thread_cpu_us=y["cpu"].mean()/1e3,
        forced=int(y["forced"].sum()), unforced_timeouts=int(extra.sum()),
        unforced_first_late=int(primary.sum()),
        before_start=int((primary & (r["start"]-r["target"]>=NS)).sum()),
        chains=series,longest=longest,consecutive_late=chains,carry_max_us=carry.max()/1e3,
        over_2ms=int((y["elapsed"]>=2*NS).sum()),max_us=y["elapsed"].max()/1e3,
        lag_p99_us=quantile(lag,.99)/1e3,lag_max_us=lag.max()/1e3,
        score_us=y["decision"][y["fail"]].mean(),
        retry_us=y["retry"].sum()/1e3,deliveries=int(correct.sum()),
        offcpu_proxy=int(((r["ready"]-r["start"]-r["cpu"])>100000).sum()),
        sleeps=int(used.sum()),sleep_us_per_slot=t["slept"].sum()/N/1e3,
        wake_p99_us=quantile(t["overshoot"][used],.99)/1e3 if used.any() else "",
        wake_max_us=t["overshoot"].max(initial=0)/1e3 if used.any() else "",
        catch_up=int(t["recovering"].sum()),**{k:st[k] for k in st if k.startswith("ru_")})


def verified(root,stage,profile=None,choice=None):
    folder=root/stage
    state=read(folder/"manifest.json")
    freeze=read(folder/"freeze.json")
    require(not freeze["records"] and freeze["status"]=="running"
            and state["status"]=="complete" and state["freeze"]==digest(folder/"freeze.json")
            and all(state[k]==v for k,v in freeze.items() if k not in ("records","status"))
            and state["receiver"]==digest(BANK/"freeze.json") and state["source"]==sources()
            and state["stage"]==stage and state["profile"]==profile and state["plan"]==P
            and state["choice"]==choice and state["origin"]=="synthetic"
            and not state["hardware_access"] and state["physical_ues"]==0,"incomplete or changed records")
    require(list(state["records"])==state["order"]==list(map(name,order(stage,profile))),"job order")
    if stage!="aa":
        require(state["generation"]==digest(root/"generation.json"),"generation record drift")
    return state


def one(root,stage,run,job,ref,tb,w,timing):
    seed,db,load,arm,p,rep=job
    key=name(job)
    path=root/stage/key
    item=run["records"][key]
    require(item["job"]==list(job) and digest(path)==item["sha256"],"record mismatch "+key)
    snapshot=report.snapshot(path)
    r,e,t=snapshot["rows"],snapshot["events"],snapshot["pacing"]
    st=item["stats"]
    paced=stage!="fixed"
    require(st["cpu_ns"]>0 and st["qos"]==st["qos_after"] and
            (p=="base" or st["qos"]==33) and
            t.dtype==SLOT and t.shape==((N if paced and p=="adaptive" else 0),),"worker records")
    audit.validate(r,st,CONFIG,True,timing,21*N,int(paced))
    require(e.dtype==replay.EVENT and e.shape==r.shape and
            np.array_equal(r["sample_end"],r["block_end"]), "grant windows")
    y=audit.inspect(r,e,ref,tb,w,load=="blocked",paced)
    y["first"]=y["valid"] & ~y["fail"]
    require(not (y["first"] & ~y["good"]).any(),"first-pass CRC does not match truth")
    m=dict(stage=stage,seed=seed,snr=db,load=load,arm=arm,profile=p,rep=rep,
           order=run["order"].index(key)+1,**stats.metric(y,np.ones(N,dtype=bool)))
    if paced:
        y.update(audit.timings(r,y,load))
        m.update(paced_info(y,r,t,st))
    return {k:y[k] for k in (*KEEP,"first","forced") if k in y},m,e["probability"].copy()


def pooled(group):
    return {k:np.concatenate([a[k] for a in group]) for k in group[0]}


def run_cost(rows):
    # Per-run values are equally weighted as every job has exactly N arrivals.
    totals=("forced","unforced_timeouts","unforced_first_late","before_start","chains",
            "consecutive_late","over_2ms","offcpu_proxy","sleeps","catch_up","ru_nvcsw",
            "ru_nivcsw","ru_minflt","ru_majflt")
    maxima=("longest","carry_max_us","max_us","lag_max_us")
    avgs=("process_cpu_us","thread_cpu_us","sleep_us_per_slot")
    return dict(**{k:sum(r[k] for r in rows) for k in totals},
                **{k:max(r[k] for r in rows) for k in maxima},
                **{k:np.mean([r[k] for r in rows]) for k in avgs})


def rank(row):
    return (row["unforced_first_late"]+row["first_disagreements"],
            row["unforced_timeouts"],row["avg_abs_p99_us"],row["process_cpu_us"])


def aa(root,out,g,w,log):
    run=verified(root,"aa")
    timing=audit.reference_times(CONFIG,replay.reads(36,True),True)
    previous=BANK/"report"
    probe=read(previous/"manifest.json")
    require(probe["status"]=="complete" and probe["freeze"]==run["receiver"],"old probe")
    collected={p:[] for p in PROFILES}
    rows,contrasts=[],[]
    for seed,db,load in P["old"]:
        key=seed,db
        m=bank.verify(BANK,key,36,True)
        require(m==run["inputs"][str(key)],"input drift")
        tb=report.snapshot(bank.folder(BANK,key)/"truth.npz")["tb"]
        f=previous/f"probe-{seed}-{db}.npz"
        require(digest(f)==probe["probe"][f.name],"reference changed")
        z=report.snapshot(f)
        ref=z["rows"],z["events"]
        for arm in ARM:
            fixed_score=None
            for p in PROFILES:
                pair=[]
                for rep in P["rounds"]:
                    job=seed,db,load,arm,p,rep
                    v,row,score=one(root,"aa",run,job,ref,tb,w[arm],timing)
                    if fixed_score is None:
                        fixed_score=score
                    require(np.array_equal(score,fixed_score),"different model output")
                    pair.append(v)
                    rows.append(row)
                gaps=delta(*pair)
                contrasts.append(dict(seed=seed,snr=db,load=load,arm=arm,profile=p,**gaps))
                collected[p].extend(pair)
    scores=[]
    for p in PROFILES:
        group=[r for r in rows if r["profile"]==p]
        pairs=[d for d in contrasts if d["profile"]==p]
        y=pooled(collected[p])
        gap=np.concatenate([np.abs(a["elapsed"]-b["elapsed"]) for a,b in
                            zip(collected[p][::2],collected[p][1::2],strict=True)])
        r=dict(profile=p,**stats.metric(y,np.ones_like(y["on"])),**run_cost(group))
        r.update(first_disagreements=sum(z["first_disagreements"] for z in pairs),
                 all_disagreements=sum(z["all_disagreements"] for z in pairs),
                 avg_abs_count=np.mean([z["abs_count"] for z in pairs]),
                 avg_abs_p99_us=np.mean([z["abs_p99_us"] for z in pairs]),
                 paired_abs_mean_us=gap.mean()/1e3,paired_abs_p95_us=quantile(gap,.95)/1e3,
                 paired_abs_p99_us=quantile(gap,.99)/1e3)
        r["criterion"]=rank(r)[0]
        scores.append(r)
    write_table(out,"jobs",sorted(rows,key=lambda r:r["order"]))
    write_table(out,"repeat_pairs",contrasts)
    write_table(out,"profiles",scores)
    chosen=min(scores,key=rank)
    choice=dict(status="complete",aa=digest(root/"aa/manifest.json"),source=sources(),plan=P,
                reviewer=digest(Path(__file__)),profile=chosen["profile"], ranks={r["profile"]:rank(r) for r in scores},
                table=digest(out/"profiles.csv"),time=campaign.now())
    log["profile"]=choice["profile"]
    save(out/"choice.json",choice)
    print("A/A locked",choice["profile"],choice["ranks"],flush=True)


def gate(records):
    required=["all",*map(str,P["seeds"]),*P["cpu"],"round1","round2"]
    if not all(k in records for k in required):
        return False
    # Share the reference gate implementation. Only the identifiers of the
    # three held-out cohorts change.
    aligned={**records,**{str(a):records[str(b)] for a,b in
                           zip(original.PLAN["seeds"],P["seeds"],strict=True)}}
    return bool(check.gate(aligned))


def aggregate(mode,arms,scenes):
    # [independent batch, SNR x load x repeat, trajectory, original arrival].
    for k in ("snr","cpu","rounds","radio","jam","bootstrap","rng","deadline_ns"):
        require(P[k]==original.PLAN[k],"design change")
    summaries,pairs=[],[]
    weight={n:stats.weights(n) for n in (1,3)}
    for tag,ix,cells,cohort in stats.selections(mode):
        name_=tag if cohort is None else str(P["seeds"][cohort])
        s=slice(None) if cohort is None else slice(cohort,cohort+1)
        subset={a:{k:arr[s][:,ix] for k,arr in data.items()} for a,data in arms.items()}
        valid=np.ones_like(scenes[s],bool) if cells is None else np.isin(scenes[s],cells)
        mask=np.broadcast_to(valid[:,None],subset["Net"]["on"].shape)
        require((mask.sum(-1)==mask.sum(-1).flat[0]).all(),"unbalanced cells")
        for a,y in subset.items():
            summaries.append(dict(clock=mode,group=name_,arm=a,**stats.metric(y,mask)))
        d=stats.compare(subset["Net"],subset["Quad"],mask,weight[len(mask)],
                        diagnostic=(mode=="fixed" and tag=="all"))
        pairs.append(dict(clock=mode,group=name_,base="Quad",**d))
    return summaries,pairs


def score(root,out,g,w,log,choose):
    p=selection(choose)
    stages=("host","fixed")
    runs={k:verified(root,k,p,digest(choose)) for k in stages}
    log.update(profile=p,choice=digest(choose),probe={})
    require(runs["host"]["end"]<=runs["fixed"]["start"] and
            runs["host"]["inputs"]==runs["fixed"]["inputs"] and
            read(choose)["time"]<=read(root/"generation.json")["start"],"clock or input order")
    require(bank.check_split(root,NEW,36)==34992,"duplicate new payloads")
    timing=audit.reference_times(CONFIG,replay.reads(36,True),True)
    values={k:{a:[] for a in ARM} for k in stages}
    logs={k:[] for k in stages}
    scenes=[]
    for seed,db in NEW:
        pack=seed,db
        require(bank.verify(root,pack,36,raw=True)==runs["host"]["inputs"][str(pack)],"new bank")
        truth=report.snapshot(bank.folder(root,pack)/"truth.npz")
        if db==P["snr"][0]:
            scenes.append(report.scenario(truth,36))
        # The stock unpaced, always-try dense path is run after both clocks.
        x=replay.samples(root,pack,36)
        r,e,_=replay.run(x,g,w["phase"],w["proposal"])
        del x
        ref=r,e
        probe=out/f"probe-{seed}-{db}.npz"
        np.savez(probe,rows=r,events=e)
        log["probe"][probe.name]=digest(probe)
        fixed_score={}
        for k in stages:
            for load,rep,arm in product(P["cpu"],P["rounds"] if k=="host" else [0],ARM):
                job=seed,db,load,arm,p,rep
                v,row,score_arr=one(root,k,runs[k],job,ref,truth["tb"],w[arm],timing)
                fixed_score.setdefault(arm,score_arr)
                require(np.array_equal(fixed_score[arm],score_arr),"score changed across load")
                logs[k].append(row)
                values[k][arm].append({f:v[f] for f in KEEP})
        print("Verified",seed,db,flush=True)
    scenes=np.stack(scenes)
    summaries,pairs=[],[]
    costs=[]
    for k in stages:
        dim=(3,12 if k=="host" else 6,36,324)
        data={a:{f:np.stack([v[f] for v in values[k][a]]).reshape(dim) for f in KEEP} for a in ARM}
        for field in ("valid","possible","fail"):
            require(np.array_equal(data["Net"][field],data["Quad"][field]),"first path drift")
        m,d=aggregate(k,data,scenes)
        summaries.extend(m)
        pairs.extend(d)
        write_table(out,k+"_jobs",sorted(logs[k],key=lambda r:r["order"]))
        if k=="host":
            for a in ARM:
                rows=[r for r in logs[k] if r["arm"]==a]
                costs.append(dict(arm=a,**run_cost(rows)))
    write_table(out,"summary",summaries)
    write_table(out,"pairs",pairs)
    write_table(out,"costs",costs)
    # Verify numeric coverage using the original independent checks and the
    # actual run-level delivery counts, including cases with negative deltas.
    index={(r["clock"],r["group"],r["arm"]):r for r in summaries}
    pair={(r["clock"],r["group"]):r for r in pairs}
    require(len(index)==404 and len(pair)==202,"coverage")
    check.check_intervals(pair)
    for mode in stages:
        for tag,shape in check.scopes(mode).items():
            key=str(P["seeds"][original.PLAN["seeds"].index(int(tag))]) if tag.isdigit() and int(tag)>10 else tag
            a,b=[index[mode,key,arm] for arm in ARM]
            for row in (a,b):
                check.metric(row,int(np.prod(shape)))
            check.validate_pair(pair[mode,key],a,b,shape)
        a,b=([r["on"] for r in logs[mode] if r["arm"]==arm] for arm in ARM)
        delta_=np.subtract(a,b)
        require(delta_.tolist()==check.integers(pair[mode,"all"]["by_run"]),"unpaired jobs")
        if mode=="host":
            write_table(out,"sensitivity",[stats.sensitivity(delta_)])
    rows={r["group"]:r for r in pairs if r["clock"]=="host"}
    log["passed"]=gate(rows)
    print("Original host test",log["passed"])
    for k in ("all",*map(str,P["seeds"]),*P["cpu"],"round1","round2"):
        print(k,rows[k]["total"],rows[k]["lo"],rows[k]["hi"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=["select","score"])
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--choice",type=Path)
    args=parser.parse_args()
    root,out=args.root.resolve(),args.out.resolve()
    require(out.parent==root,"put each report in its own run directory")
    out.mkdir()
    src={Path(m.__file__).name:digest(Path(m.__file__)) for m in (audit,report,stats,check)}
    src["review.py"]=digest(Path(__file__))
    stages=["aa"] if args.task=="select" else ["host","fixed"]
    state=dict(start=campaign.now(),stage=args.task,status="running",plan=P,scorer=src,
               source=sources(),runs={k:digest(root/k/"manifest.json") for k in stages})
    try:
        g=prior.parameters()
        campaign.validate(BANK,g,36,raw=False)
        w=campaign.arrays(BANK)
        if args.task=="select":
            aa(root,out,g,w,state)
        else:
            score(root,out,g,w,state,args.choice.resolve())
        require(src["review.py"]==digest(Path(__file__)) and state["source"]==sources()
                and all(state["runs"][k]==digest(root/k/"manifest.json") for k in stages),"review drift")
        state["tables"]={f.name:digest(f) for f in sorted(out.iterdir()) if f.suffix in (".csv",".json")}
        state["status"]="complete"
    except BaseException:
        state["status"]="failed"
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        state["end"]=campaign.now()
        save(out/"manifest.json",state)


if __name__=="__main__":
    main()
