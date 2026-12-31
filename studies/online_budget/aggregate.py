"""Export aggregate-only CSV tables. The check command needs only Python 3.11."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path

SIZES={"host":419904,"fixed":209952}
FILES=("summary","pairs","overlap","interaction","sensitivity","costs")
HIDE={"trace_delta","rescue_trace","by_run","equal_trace"}


def check(ok,why):
    if not ok:
        raise ValueError(why)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def table(folder,key):
    with (folder/(key+".csv")).open() as stream:
        return list(csv.DictReader(stream))


def unique(rows,*keys):
    mapped={tuple(r[k] for k in keys):r for r in rows}
    check(len(mapped)==len(rows),"duplicate keys")
    return mapped


def check_counts(r,n):
    count=lambda k:int(r[k])
    check(count("packets")==n and 0<=count("on")<=count("correct")<=count("valid")<=n,
          "invalid delivery denominator")
    check(count("on")==count("rescued_on")+count("initial_on")
          and count("late_correct")==count("correct")-count("on")
          and count("late_correct")<=count("timeouts")<=n and 0<=count("undetected")<=count("valid")-count("correct"),
          "delivery reconciliation")
    check(count("rescued_on")<=count("saved")<=count("retries")<=count("fail")
          and float(r["low_us"])>=155,"retry consistency")
    for k,number in {"bler_pct":100*(1-(count("correct")+count("undetected"))/count("valid")),
                     "kbps":256*count("on")/n,"timeout_pct":100*count("timeouts")/n,
                     "charge_ms":(2*count("fail")+110*count("retries"))/1000}.items():
        check(isclose(float(r[k]),number,abs_tol=1e-9),"invalid "+k)


def audit(folder):
    meta=read(folder/"evidence.json")
    check(set(meta["tables"])==set(FILES),"coverage")
    for k in FILES:
        check(digest(folder/(k+".csv"))==meta["tables"][k],"changed "+k)
    summary=unique(table(folder,"summary"),"clock","group","method")
    pairs=unique(table(folder,"pairs"),"clock","group","contrast")
    reserve = meta["version"] == "reserve-1"
    check(reserve or meta["version"] == "online-budget-1", "unknown study")
    arms = ("Net", "Quad", "Table") if reserve else ("Net", "Quad")
    controls = ("reserve", "static") if reserve else ("online", "legacy")
    models = [p+"_"+a for p in controls for a in arms]
    contrasts = {k:(k+"_Net",k+"_Quad") for k in controls}
    contrasts.update({a.lower()+"_change":(controls[0]+"_"+a,controls[1]+"_"+a) for a in arms})
    if reserve:
        contrasts["vs_table"]=("reserve_Net","reserve_Table")
    else:
        contrasts["vs_previous_quad"]=("online_Net","legacy_Quad")
    check(len(summary)==202*len(models) and len(pairs)==202*len(contrasts),"missing endpoint")
    check(meta["origin"]=="synthetic" and meta["physical_ues"]==0 and len(set(meta["seeds"]))==3,
          "wrong cohort")
    for (clock,key,contrast),r in pairs.items():
        check((r["a"],r["b"])==contrasts[contrast],"unpaired methods")
        a,b=(summary[clock,key,r[k]] for k in ("a","b"))
        check(int(r["packets"])==int(a["packets"])==int(b["packets"]),"paired denominator")
        for delta,count in (("total","on"),("first","initial_on"),("rescue","rescued_on")):
            check(int(r[delta])==int(a[count])-int(b[count]),"changed contrast")
        check(int(r["total"])==int(r["won"])-int(r["lost"])
            ==int(r["rescue"])+int(r["first"]),"decomposition")
    for clock,n in SIZES.items():
        for m in models:
            row=summary[clock,"all",m]
            check_counts(row,n)
            check(int(row["retries"])<=12*n//324,"excess retries")
            groups=[meta["seeds"],[3,5,7],["normal","blocked"],["slow","mid","fast","wide"],
                    ["clean","band","hop"]]
            if clock=="host":
                groups.append(["round1","round2"])
            for group in groups:
                for k in ("on","retries","timeouts","valid","correct","packets","rescued_on","undetected"):
                    check(int(row[k])==sum(int(summary[clock,str(s),m][k]) for s in group),
                          "subgroup mismatch "+k)
    check(set(meta["gate"]) == set(contrasts if reserve else controls), "gate coverage")
    for policy in meta["gate"]:
        r=pairs["host","all",policy]
        required=["all","normal","blocked","round1","round2",*map(str,meta["seeds"])]
        passed=(0<float(r["lo"])<=float(r["hi"]) and
                all(int(pairs["host",key,policy]["total"])>0 for key in required))
        check(meta["gate"][policy]==passed,"gate drift")
        print(policy,"net",r["total"],"rescued",r["rescue"],"first",r["first"],"passed",passed)
    print("PASS checksums, budgets, subgroup totals and paired delivery counts")


def export(src,dest):
    manifest=read(src/"manifest.json")
    require=check
    require(manifest["status"]=="complete","incomplete report")
    for k,h in manifest["tables"].items():
        require(h==digest(src/k),"changed raw table "+k)
    frozen=read(src.parent/"freeze.json")
    require(digest(src.parent/"freeze.json")==manifest["runs"]["freeze.json"],"changed freeze")
    info=dict(version=frozen["plan"]["version"],platform=frozen["platform"],compiler=frozen["compiler"],
              environment=frozen["environment"],reference=frozen["plan"]["reference"],
              origin=frozen["origin"],physical_ues=frozen["physical_ues"],seeds=frozen["plan"]["seeds"],
              distinct=frozen["distinct"],gate=manifest["gate"],sealed=digest(src/"manifest.json"),
              runs=manifest["runs"],tables={})
    dest.mkdir(parents=True)
    for k in FILES:
        records=table(src,k)
        out=dest/(k+".csv")
        with out.open("x",newline="") as f:
            w=csv.DictWriter(f,[key for key in records[0] if key not in HIDE],
                             extrasaction="ignore",lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        info["tables"][k]=digest(out)
    (dest/"evidence.json").write_text(json.dumps(info,indent=2)+"\n")
    audit(dest)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("summary",type=Path)
    ap.add_argument("--from-report",type=Path)
    args=ap.parse_args()
    if args.from_report:
        export(args.from_report,args.summary)
    else:
        audit(args.summary)
