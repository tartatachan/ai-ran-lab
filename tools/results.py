"""Export or verify aggregate-only evidence from three sealed studies. Python 3.11."""
import argparse
import csv
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {"base": "reproduction", "reserve": "reserve-study", "online": "online-study"}
COUNTS = {"host": 419904, "fixed": 209952}
POINTS = "packets valid correct undetected on rescued_on initial_on late_correct fail retries saved bler_pct mean_us p95_us p99_us timeouts timeout_pct kbps charge_ms low_us".split()
PAIRS = "runs won lost total rescue first mean lo hi rescue_lo rescue_hi first_lo first_hi by_batch equal equal_n equal_lo equal_hi".split()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(f):
    return json.loads(f.read_text())


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def rows(f):
    with f.open(newline="") as src:
        return list(csv.DictReader(src))


def write(f, data):
    with f.open("x", newline="") as dst:
        w = csv.DictWriter(dst, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def export(build, out):
    data, delta, evidence = [], [], {}
    for study, name in STUDIES.items():
        run = build/name
        report = run/"report"
        m = read(report/"manifest.json")
        lock = read(run/"freeze.json")
        base = study == "base"
        token = m["freeze"] if base else m["runs"]["freeze.json"]
        require(m["status"] == "complete" and token == digest(run/"freeze.json")
                and lock["origin"] == "synthetic" and lock["physical_ues"] == 0
                and not lock["hardware_access"], "unverified source")
        hashes = m["files" if base else "tables"]
        for k in ("summary.csv", "pairs.csv", "host_jobs.csv") + (() if base else ("costs.csv",)):
            require(hashes[k] == digest(report/k), "changed result " + k)
        if base:
            require(digest(report/"verification.json") == hashes["verification.json"], "base verdict")
            gate = read(report/"verification.json")["host_gate"]
        else:
            gate = m["gate"]
        inputs = {**lock["inputs"], **lock.get("extension", {})}
        jobs = rows(report/"host_jobs.csv")
        costs = {} if base else {r["method"]:r for r in rows(report/"costs.csv")}
        evidence[study] = dict(freeze=token, report=digest(report/"manifest.json"), host_gate=gate,
                               seeds=lock["plan"]["seeds"], models=lock["models"],
                               inputs={k: v["adc.cf32le"] for k, v in inputs.items()})
        for r in rows(report/"summary.csv"):
            if r["group"] != "all":
                continue
            key = "arm" if base else "method"
            method = r[key]
            cpu = peak = score = p95 = p99 = ""
            if r["clock"] == "host":
                sample = [x for x in jobs if x[key] == method]
                require(len(sample) == 36, "missing CPU costs")
                cpu = fmean(float(x["process_cpu_us"]) for x in sample)
                peak = max(float(x["max_us" if base else "peak_us"]) for x in sample)
                if base:
                    # The base jobs lack a failure counter. Aggregate timing across
                    # all failures using the explicit counts in the matched table.
                    require(hashes["matched.csv"] == digest(report/"matched.csv"), "changed matching table")
                    key_of = lambda x: tuple(x[k] for k in ("seed","snr","load","arm","rep"))
                    counts = {key_of(x):int(x["fail"]) for x in rows(report/"matched.csv")}
                    require(sum(counts[key_of(x)] for x in sample)==int(r["fail"]), "failure counts")
                    score = sum(float(x["decision_us"])*counts[key_of(x)] for x in sample)/int(r["fail"])
                else:
                    score, p95, p99 = [costs[method][k] for k in ("score_us","score_p95_us","score_p99_us")]
            data.append(dict(study=study, clock=r["clock"], method=method,
                             **{k:r[k] for k in POINTS}, process_cpu_us=cpu, peak_us=peak,
                             score_us=score, score_p95_us=p95, score_p99_us=p99))
        for r in rows(report/"pairs.csv"):
            if r["group"] not in ("all", "normal", "blocked", "round1", "round2", "3", "5", "7",
                                  "slow", "mid", "fast", "wide", "clean", "band", "hop"):
                continue
            tag = r["base" if base else "contrast"]
            a, b = ("Net", tag) if base else (r["a"], r["b"])
            delta.append(dict(study=study, clock=r["clock"], group=r["group"], contrast=tag,
                              a=a, b=b, **{k:r[k] for k in PAIRS}))
    out.mkdir(parents=True)
    write(out/"metrics.csv", data)
    write(out/"contrasts.csv", delta)
    evidence["hashes"] = {f.name:digest(f) for f in out.glob("*.csv")}
    (out/"evidence.json").write_text(json.dumps(evidence, indent=2)+"\n")


def verify(out):
    meta = read(out/"evidence.json")
    for name in ("metrics.csv","contrasts.csv"):
        require(digest(out/name) == meta["hashes"][name], "changed table " + name)
    for study, n in {"base":37, "reserve":27, "online":9}.items():
        require(len(meta[study]["inputs"]) == n, "input coverage")
    data = rows(out/"metrics.csv")
    index = {(r["study"],r["clock"],r["method"]):r for r in data}
    require(len(index) == len(data) == 26, "missing study arms")
    for (_,clock,_), r in index.items():
        n = COUNTS[clock]
        on = int(r["on"])
        require(int(r["packets"]) == n and int(r["initial_on"]) + int(r["rescued_on"]) == on
                and int(r["correct"]) - on == int(r["late_correct"]) and int(r["retries"]) <= 12*n//324
                and 0 <= int(r["undetected"]) <= int(r["valid"])-int(r["correct"])
                and isclose(float(r["bler_pct"]), 100*(1-(int(r["correct"])+int(r["undetected"]))/int(r["valid"])))
                and float(r["low_us"]) >= 155 and isclose(float(r["kbps"]), 256*on/n)
                and isclose(float(r["charge_ms"]), (2*int(r["fail"])+110*int(r["retries"]))/1000),
                "invalid delivery or credit")
    pairs = rows(out/"contrasts.csv")
    comparisons = {(r["study"], r["clock"], r["group"], r["contrast"]):r for r in pairs}
    require(len(comparisons) == len(pairs) == 13*(15+13), "incomplete contrasts")
    for (study, clock, group, tag), r in comparisons.items():
        change = int(r["total"])
        batches = list(map(int,r["by_batch"].split()))
        require(len(batches) == 3 and change == sum(batches) == int(r["won"])-int(r["lost"])
                == int(r["first"])+int(r["rescue"]), "invalid paired difference")
        if group != "all":
            continue
        a, b = (index[study,clock,r[k]] for k in ("a","b"))
        require(change == int(a["on"])-int(b["on"]) and
                int(r["rescue"]) == int(a["rescued_on"])-int(b["rescued_on"]), "wrong baseline")
        groups = [["normal","blocked"], ["3","5","7"], ["slow","mid","fast","wide"], ["clean","band","hop"]]
        if clock == "host":
            groups.append(["round1","round2"])
        for labels in groups:
            require(change == sum(int(comparisons[study,clock,g,tag]["total"]) for g in labels), "strata drift")
        if clock == "host" and tag in meta[study]["host_gate"]:
            passing = (min(batches) > 0 and 0 < float(r["lo"]) <= float(r["hi"])
                       and all(int(comparisons[study,clock,g,tag]["total"]) > 0
                               for g in ("normal","blocked","round1","round2")))
            require(passing == meta[study]["host_gate"][tag], "inconsistent host gate")
            print(study, r["a"], "minus", r["b"], change, "retry", r["rescue"],
                  "first", r["first"], "passed", passing)
    print("PASS aggregate hashes, delivery, paired changes, subgroups and host criteria")


def compare(left, right):
    ref, trial = (read(p/"evidence.json") for p in (left, right))
    for study in STUDIES:
        for key in ("inputs", "seeds", "models"):
            require(ref[study][key] == trial[study][key], study+" "+key+" differ")
    for table in ("metrics.csv", "contrasts.csv"):
        fixed = [[r for r in rows(p/table) if r["clock"]=="fixed"] for p in (left,right)]
        require(fixed[0] == fixed[1], "fixed comparison differs in "+table)
    print("PASS 73 IQ hashes, frozen model hashes and fixed-clock aggregate tables")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT/"docs/evidence")
    parser.add_argument("--from-build", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    if args.from_build:
        export(args.from_build, args.output)
    verify(args.output)
    if args.compare:
        verify(args.compare)
        compare(args.compare, args.output)
