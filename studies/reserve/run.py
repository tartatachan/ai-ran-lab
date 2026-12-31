"""Train a new comparison, seal the inputs, then run balanced fixed and paced replays."""
import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path
import platform
import shutil
import subprocess
import traceback

import numpy as np
from replication import bank, campaign, learn, prior, replay
from replication.bank import digest, read, require, save
from studies.online_budget import audit_policy, run as paired
from studies.online_budget.setup import BANK, reference
from .build import HERE, ROOT, BUILD
from .fit import PLAN as P, WIDTH, examples, fit, predict
from .native import execute, library, oracle
from .price import STATES, LIMIT, prices

EXTRA = list(product(P["extra_train"], P["snr"]))
NEW = list(product(P["seeds"], P["snr"]))
CONTRASTS = {
    "reserve": ("reserve_Net", "reserve_Quad"),
    "static": ("static_Net", "static_Quad"),
    "vs_table": ("reserve_Net", "reserve_Table"),
    "net_change": ("reserve_Net", "static_Net"),
    "quad_change": ("reserve_Quad", "static_Quad"),
    "table_change": ("reserve_Table", "static_Table"),
}
GATES = tuple(CONTRASTS)


def plan():
    for field in ("snr", "cpu", "rounds", "radio", "jam", "rng", "bootstrap", "deadline_ns", "arms"):
        require(P[field] == bank.PLAN[field], "protocol drift")
    require(P["traces"] == 36 and P["shard"] == 324 and P["prior"] == [5,24]
            and P["policies"] == ["reserve", "static"] and len(P["initializations"]) == 3,
            "unsupported design")
    old = {s for s, _ in bank.ALL + paired.NEW + paired.PREVIOUS}
    seeds = sorted(list(old) + P["extra_train"] + P["seeds"])
    require(len(EXTRA) == 18 and len(NEW) == 9 and min(np.diff(seeds)) >= 36, "overlapping cohorts")


def sources():
    paths = [p for p in HERE.iterdir() if p.suffix in {".py", ".cpp", ".hpp", ".mk", ".json", ".sh"}]
    paths.extend(paired.HERE / k for k in ("run.py", "setup.py", "review.py", "audit_policy.py"))
    paths.extend(BUILD / k for k in ("receiver.cpp", "replicate.cpp", "reserve.so"))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def order(stage):
    require(stage in ("host", "fixed"), "unknown clock")
    first = []
    for i, (db, load) in enumerate(product(P["snr"], P["cpu"])):
        for j, seed in enumerate(P["seeds"]):
            policies = P["policies"][::1 if (i+j)%2 == 0 else -1]
            for policy in policies:
                k = (i+j+P["policies"].index(policy)) % 3
                for arm in P["arms"][k:] + P["arms"][:k]:
                    first.append((seed, db, load, policy, arm, int(stage == "host")))
    require(len(first) == len(set(first)) == 108, "invalid first round")
    return first if stage == "fixed" else first + [(*j[:-1], 2) for j in reversed(first)]


def samples(root):
    return paired.no_overlap(root, NEW, [(root/"extension", EXTRA)])


def train(root, g):
    folder = root/"models"
    folder.mkdir()
    w = campaign.arrays(BANK)
    extra = learn.labels(root/"extension", g, w["phase"], w["proposal"], EXTRA, 36)
    np.savez(folder/"extension.npz", **dict(zip(("x","y","slot","stream","snr"), extra)))
    original = examples(BANK/"models/train.npz")
    valid = examples(BANK/"models/calibration.npz")
    train_set = tuple(np.concatenate(pair) for pair in zip(original, extra, strict=True))
    require(set(train_set[3]) == {seed+i for seed, _ in bank.TRAIN+EXTRA for i in range(36)}
            and set(valid[3]) == {seed+i for seed, _ in bank.CALIBRATE for i in range(36)},
            "incorrect training or calibration IDs")
    fit(train_set, valid, folder)


def arrays(root):
    w = campaign.arrays(BANK)
    for key, dims in (("Net", (1024,)), ("Quad", (1024,)), ("Table", (1024,)),
                      ("members", (3, WIDTH)), ("prices", (STATES, LIMIT))):
        a = np.fromfile(root/"models"/(key+".f32"), "<f4").reshape(dims)
        require(np.isfinite(a).all(), "invalid parameters")
        a.flags.writeable = False
        w[key] = a
    require([w[k][0] for k in P["arms"]] == [6, 3, 1], "model swap")
    valid = examples(BANK/"models/calibration.npz")
    curve = np.concatenate([predict(valid[0], w[k], w["members"]) for k in P["arms"]])
    require(np.array_equal(prices(curve), w["prices"]), "price drift")
    return w


def hashes(w):
    return {k+".f32": sha256(a).hexdigest() for k, a in w.items()}


def base_labels():
    recorded = read(BANK/"run.json")["training"]
    for name in ("train.npz", "calibration.npz"):
        require(recorded[name] == digest(BANK/"models"/name), "base training archive changed")


def training_files(root):
    base_labels()
    return {name: digest(base/"models"/name) for base, names in
            [(root, ("fit.json", "extension.npz")), (BANK, ("train.npz", "calibration.npz"))]
            for name in names}


def review_inputs(root, frozen, g):
    plan()
    w = arrays(root)
    lock = reference()
    require(lock == campaign.validate(BANK, g, 36, raw=False) and frozen["grant"] == lock["grant"]
            and frozen["models"] == hashes(w) and frozen["distinct"] == samples(root)
            and frozen["training"] == training_files(root)
            and frozen["extension"] == {str(k): bank.verify(root/"extension", k, 36) for k in EXTRA},
            "input or training drift")
    return w, oracle(w)


def preview(g, w):
    """A disjoint calibration trajectory exercises both controls before held-out replay."""
    path = bank.folder(BANK, bank.CALIBRATE[0])
    iq = np.fromfile(path/"adc.cf32le", "<c8", count=3240096)
    iq.flags.writeable = False
    with np.load(path/"truth.npz", allow_pickle=False) as z:
        tb = z["tb"][:324]
    h, u, _ = replay.run(iq, g, w["phase"], w["proposal"])
    for arm, policy in product(P["arms"], P["policies"]):
        r, e, st = execute(iq, g, w, arm, policy, "blocked", False)
        audit_policy.check_job(r, e, st, (h, u), tb, arm, policy, "blocked", False, w[arm], oracle(w))
    print("All six calibration replays verified", flush=True)


def run(root, workers):
    plan()
    require(not root.exists() and workers > 0, "use a fresh output path and a positive worker count")
    root.parent.mkdir(parents=True, exist_ok=True)
    require(shutil.disk_usage(root.parent).free > 30_000_000_000, "need 30 GB for this study")
    g = prior.parameters()
    env = reference()
    require(campaign.validate(BANK, g, 36, raw=False) == env, "wrong base bank")
    root.mkdir()
    state = dict(start=campaign.now(), plan=P, status="training", source=sources(), workers=workers)
    save(root/"progress.json", state)
    try:
        bank.generate(root/"extension", EXTRA, 36, workers)
        extension = {str(k): bank.verify(root/"extension", k, 36) for k in EXTRA}
        base_labels()
        train(root, g)
        w = arrays(root)
        preview(g, w)
        state.update(status="generating", models=hashes(w), training=training_files(root))
        save(root/"progress.json", state)
        # The held-out generator is called only after training and calibration have ended.
        bank.generate(root, NEW, 36, workers)
        frozen = dict(start=state["start"], generated=campaign.now(), plan=P, sources=state["source"],
                      models=state["models"], grant=env["grant"], receiver=digest(BANK/"freeze.json"),
                      training=state["training"], distinct=samples(root), extension=extension,
                      platform=platform.platform(), environment=campaign.version(),
                      compiler=subprocess.check_output(["c++","--version"], text=True).splitlines()[0],
                      origin="synthetic", physical_ues=0, hardware_access=False,
                      order={k: list(map(paired.filename, order(k))) for k in ("host","fixed")},
                      inputs={str(k): bank.verify(root, k, 36) for k in NEW})
        require(state["source"] == sources() and hashes(w) == hashes(arrays(root))
                and reference() == env and state["training"] == training_files(root), "changed during setup")
        save(root/"freeze.json", frozen)
        state["freeze"] = digest(root/"freeze.json")
        library()
        for clock in ("host", "fixed"):
            state.update(status=clock)
            save(root/"progress.json", state)
            paired.run_stage(root, clock, g, w, state["freeze"], order=order, sources=sources, execute=execute)
        require(digest(root/"freeze.json") == state["freeze"] and reference() == env, "changed after replay")
        state["status"] = "complete"
    except BaseException:
        state.update(failed_at=state["status"], status="failed")
        (root/"failure.log").write_text(traceback.format_exc())
        raise
    finally:
        state["end"] = campaign.now()
        save(root/"progress.json", state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    run(args.output.resolve(), args.workers)
