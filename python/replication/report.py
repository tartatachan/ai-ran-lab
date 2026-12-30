"""Score sealed receiver output. Load the historical fingerprints only after scoring."""
import csv
from hashlib import sha256
from pathlib import Path
import traceback

import numpy as np

from . import audit, bank, campaign, check, order, replay, stats
from .bank import read, save, digest, require
from .order import PLAN as P

HERE = Path(__file__).resolve().parent
KEEP = ("take valid fail passed good on elapsed timedout balance charge possible").split()


def snapshot(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def sealed(root, mode, m):
    run = read(root/mode/"manifest.json")
    require(run["status"] == "complete" and run["clock"] == mode
            and run["freeze"] == digest(root/"freeze.json")
            and list(run["records"]) == m[mode] and m["end"] <= run["start"] <= run["end"],
            "missing, incomplete or changed replay " + mode)
    return run


def scenario(truth, traces):
    freq = np.abs(truth["cfo"][::324])
    require(np.isin(freq, [0, 1200, 4800]).all(), "frequency offsets")
    strata = 3*truth["clock"][::324] + np.searchsorted([0, 1200, 4800], freq)
    require(np.array_equal(strata, np.arange(traces) % 9), "timing strata")
    z = truth["codes"].reshape(traces, 324, 2)
    cells = 3*z[:, :, 0] + z[:, :, 1]
    for i in range(12):
        require(np.all((cells == i).sum(1) == 27), "unbalanced radio conditions")
    return cells


def score_job(root, mode, j, records, cfg, timing, ref, tb, w):
    seed, db, load, arm, rep = j
    name = order.name(j)
    path = root/mode/name
    rec = records[name]
    require(rec["job"] == list(j) and digest(path) == rec["sha256"], "changed record " + name)
    data = snapshot(path)
    r, e, st = data["rows"], data["events"], rec["stats"]
    host = mode == "host"
    n = cfg["count"]
    audit.validate(r, st, cfg, True, timing, 21*n, int(host))
    require(st["cpu_ns"] > 0 and e.dtype == replay.EVENT and e.shape == r.shape
            and np.array_equal(r["sample_end"], r["block_end"]), "ABI or sample count")
    fields = audit.inspect(r, e, ref, tb, w, load == "blocked", host)
    if host:
        fields.update(audit.timings(r, fields, load))
    y = {k: v.reshape(cfg["traces"], 324) for k, v in fields.items()}
    metrics = audit.retry_perf(y, host)
    if host:
        metrics.update(audit.decompose(y, [st], "win"))
        require(abs(metrics["release_us"] - 307.5) < 1.e-7, "frontier drift")
    row = dict(clock=mode, seed=seed, snr=db, load=load, arm=arm, rep=rep,
               order=list(records).index(name)+1, **metrics)
    return {k: y[k] for k in KEEP}, row, data


def cohort_order(traces):
    # Physical replay rotates batches inside each SNR. Bootstrap strata keep
    # each batch together across all SNRs, loads and repetitions.
    scheduled = {j[:2] for j in campaign.jobs("fixed", traces)}
    keys = [(s, db) for s in P["seeds"] for db in P["snr"] if (s, db) in scheduled]
    require(set(keys) == scheduled, "unknown test cohort")
    return keys


def collect(root, out, g, traces, runs, state):
    cfg = dict(count=324*traces, shard=324, traces=traces)
    timing = audit.reference_times(cfg, replay.reads(traces, True), True)
    weights = campaign.arrays(root)
    values = {mode: {a: [] for a in P["arms"]} for mode in runs}
    logs, matched, scenes = [], [], []
    # Stack by seed, SNR, load and repeat, independent of physical run order.
    cases = cohort_order(traces)
    for seed, db in cases:
        key = (seed, db)
        truth = snapshot(bank.folder(root, key)/"truth.npz")
        if db == cases[0][1]:
            scenes.append(scenario(truth, traces))
        # Independent dense 512-sample reads. This path attempts every proposed retry.
        iq = replay.samples(root, key, traces)
        h, u, _ = replay.run(iq, g, weights["phase"], weights["proposal"])
        del iq
        path = out/f"probe-{seed}-{db}.npz"
        np.savez(path, rows=h, events=u)
        state["probe"][path.name] = digest(path)
        for load in P["cpu"]:
            for arm in P["arms"]:
                fixed = None
                for mode in reversed(runs):
                    reps = P["rounds"] if mode == "host" else [0]
                    if traces == 9:
                        reps = reps[:1]
                    for rep in reps:
                        j = (seed, db, load, arm, rep)
                        y, row, data = score_job(root, mode, j, runs[mode]["records"], cfg, timing,
                                                 (h, u), truth["tb"], weights[arm])
                        values[mode][arm].append(y)
                        logs.append(row)
                        if mode == "fixed":
                            fixed = data
                        else:
                            matched.append(dict(seed=seed, snr=db, load=load, arm=arm, rep=rep,
                                                **audit.matched(data, fixed, truth["tb"])))
        print("Checked", seed, db, flush=True)
    for arms in values.values():
        for arm, series in arms.items():
            arms[arm] = {k: np.stack([d[k] for d in series]).reshape(len(scenes), -1, traces, 324)
                         for k in KEEP}
        for k in ("valid", "fail", "possible"):
            require(all(np.array_equal(arms["Net"][k], arms[b][k]) for b in check.BASES),
                    "inconsistent primary outcomes")
    return values, np.stack(scenes), logs, matched


def write_table(out, name, rows):
    if rows:
        with (out/(name+".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def fingerprint(rows, fields):
    lines = (",".join(str(row[k]) for k in fields.split()) + "\n" for row in rows)
    return sha256("".join(lines).encode()).hexdigest()


def verify_reference(m, summaries, jobs, pairs):
    ref = read(HERE/"reference.json")
    require(m["profile"] == ref["profile"] == "full", "full reference only")
    ident = {"grant": m["grant"] == ref["grant"]}
    for key, names in ref["inputs"].items():
        for f, expected in names.items():
            ident[key+" "+f] = m["inputs"][key][f] == expected
    for f, expected in ref["models"].items():
        ident[f] = m["models"][f] == expected
    fixed = {d["arm"]: d for d in summaries if d["clock"] == "fixed" and d["group"] == "all"}
    for arm, keys in ref["fixed"].items():
        ident["counts "+arm] = all(fixed[arm][k] == v for k, v in keys.items())
    ident["fixed_jobs"] = fingerprint(jobs,
        "seed snr load arm rep packets valid on correct retries saved late_correct undetected"
        ) == ref["fixed_jobs"]
    rows = sorted((p for p in pairs if p["clock"] == "fixed"), key=lambda p: (p["group"], p["base"]))
    ident["fixed_pairs"] = fingerprint(rows,
        "group base won lost trace_delta rescue_trace equal_trace") == ref["fixed_pairs"]
    return dict(all_match=all(ident.values()), checks=ident)


def summarize(out, m, values, scenes, logs, matched):
    summaries, pairs, sensitivity, events = [], [], [], []
    full = m["profile"] == "full"
    for mode, data in values.items():
        jobs = sorted((r for r in logs if r["clock"] == mode), key=lambda r: r["order"])
        write_table(out, mode+"_jobs", jobs)
        events.extend(stats.opportunities(mode, data))
        if full:
            rows, contrasts, signs = stats.evaluate(mode, data, scenes)
            summaries.extend(rows)
            pairs.extend(contrasts)
            sensitivity.extend(signs)
        else:
            for arm, v in data.items():
                mask = np.ones_like(v["on"])
                summaries.append(dict(clock=mode, group="all", arm=arm, **stats.metric(v, mask)))
    write_table(out, "summary", summaries)
    write_table(out, "pairs", pairs)
    write_table(out, "sensitivity", sensitivity)
    write_table(out, "opportunities", events)
    write_table(out, "matched", matched)
    verdict = {"profile": m["profile"], "host_gate": None, "historical_reference": None}
    if full and "host" in values:
        verdict["host_gate"] = check.verify(out, bootstrap=True)
    if full:
        fixed = sorted((r for r in logs if r["clock"] == "fixed"), key=lambda r: r["order"])
        verdict["historical_reference"] = verify_reference(m, summaries, fixed, pairs)
    save(out/"verification.json", verdict)
    render(out, summaries, pairs, verdict)
    return verdict


def render(out, summaries, pairs, verdict):
    lines = ["# Local receiver replay", "",
             "One simulated transmitter. The deadline is strictly below 1 ms from scheduled arrival.",
             "Host time is measured. Fixed time is modeled.", ""]
    if verdict["profile"] == "smoke":
        lines.extend(["This reduced run only checks integration. It cannot establish a gain.", ""])
    lines.extend(["| Clock | Policy | Arrivals | On time | Retries | Recovered on time | BLER (%) | "
                  "Mean (µs) | P95 (µs) | P99 (µs) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    labels = {"Net": "MLP", "Table": "Lookup", "Quad": "Quadratic"}
    for r in summaries:
        if r["group"] == "all":
            lines.append(f"| {r['clock']} | {labels[r['arm']]} | {r['packets']:,} | {r['on']:,} | "
                         f"{r['retries']:,} | {r['rescued_on']:,} | {r['bler_pct']:.3f} | "
                         f"{r['mean_us']:.3f} | {r['p95_us']:.3f} | {r['p99_us']:.3f} |")
    if pairs:
        lines.extend(["", "### MLP minus baseline", "",
                      "| Clock | Baseline | Net | Retry | First pass | Per run | Paired 95% CI per run | Gate |",
                      "|---|---|---:|---:|---:|---:|---|---|"])
        for p in pairs:
            if p["group"] != "all":
                continue
            gate = "n/a"
            if p["clock"] == "host":
                gate = "pass" if verdict["host_gate"][p["base"]] else "fail"
            lines.append(f"| {p['clock']} | {labels[p['base']]} | {p['total']:+d} | {p['rescue']:+d} | "
                         f"{p['first']:+d} | {p['mean']:+.3f} | [{p['lo']:+.3f}, {p['hi']:+.3f}] | {gate} |")
        lines.append("")
        ref = verdict["historical_reference"]
        if ref["all_match"]:
            lines.append("All held-out input, model, grant and fixed-clock checks match the reference.")
        else:
            misses = ", ".join(k for k, v in ref["checks"].items() if not v)
            lines.append("Reference differences require investigation. The following checks differ. "+misses)
    if verdict["host_gate"] is None:
        lines.extend(["", "The full paced-host criterion was not evaluated."])
    body = "\n".join(lines) + "\n"
    (out/"report.md").write_text(body, encoding="utf-8")
    print(body, flush=True)


def analyze(root, g, fixed_only=False):
    frozen = read(root/"freeze.json")
    traces = {"smoke": 9, "full": 36}[frozen["profile"]]
    out = root/"report"
    i = 0
    while out.exists():
        i += 1
        out = root/f"report-{i:02d}"
    out.mkdir()
    print("Scoring in", out, flush=True)
    files = ["stats.py", "check.py", "audit.py", "report.py", "reference.json", "__main__.py"]
    state = dict(start=campaign.now(), status="running", freeze=digest(root/"freeze.json"),
                 scorer={k: digest(HERE/k) for k in files}, probe={})
    save(out/"manifest.json", state)
    try:
        m = campaign.validate(root, g, traces)
        require(bank.check_split(root, bank.ALL, traces) == m["distinct_payloads"], "payload overlap")
        require(not fixed_only or not (root/"host").exists(), "unexpected host run")
        modes = ("fixed",) if fixed_only else ("host", "fixed")
        runs = {mode: sealed(root, mode, m) for mode in modes}
        if "host" in runs:
            require(runs["host"]["end"] <= runs["fixed"]["start"], "interleaved clocks")
        state["runs"] = {mode: digest(root/mode/"manifest.json") for mode in modes}
        verdict = summarize(out, m, *collect(root, out, g, traces, runs, state))
        require(state["scorer"] == {k: digest(HERE/k) for k in files}, "scorer drift")
        state["files"] = {p.name: digest(p) for p in sorted(out.iterdir()) if p.name != "manifest.json"}
        state["status"] = "complete"
        return verdict
    except BaseException:
        state["status"] = "failed"
        (out/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        state["end"] = campaign.now()
        save(out/"manifest.json", state)
