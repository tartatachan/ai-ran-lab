"""Generate replay-only ADC files and separate evaluator labels, with content checks."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
import os

from .order import PLAN

PROPOSAL = [(seed, 5) for seed in (431001, 432001, 433001)]
TRAIN = ([(451001, db) for db in PLAN["snr"]] + [(453001, 3)]
         + [(seed, 5) for seed in (441001, 442001, 443001)]
         + [(seed, db) for seed in (471001, 481001, 491001, 501001) for db in PLAN["snr"]])
CALIBRATE = [(seed, db) for seed in (461001, 511001) for db in PLAN["snr"]]
TEST = [(seed, db) for seed in PLAN["seeds"] for db in PLAN["snr"]]
ALL = PROPOSAL + TRAIN + CALIBRATE + TEST


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return __import__("hashlib").file_digest(f, "sha256").hexdigest()


def save(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def read(path):
    return json.loads(path.read_text())


def folder(root, key):
    return root / "iq" / ("%d-%d" % key)


def generator_id():
    p = Path(__file__).parent
    h = sha256()
    for f in (p/"channel.py", p/"bank.py", p.parent/"waveform.py", p/"plan.json"):
        h.update(f.read_bytes())
    return h.hexdigest()


def verify(root, key, traces, raw=True):
    d = folder(root, key)
    m = read(d/"manifest.json")
    require(m["source"] == generator_id() and m["key"] == list(key) and m["traces"] == traces,
            f"unexpected waveform configuration for {key}")
    require((d/"adc.cf32le").stat().st_size == 8*traces*3240096, "ADC length")
    for name in (["adc.cf32le", "truth.npz"] if raw else ["truth.npz"]):
        require(m[name] == digest(d/name), f"{name} changed for {key}")
    return m


@lru_cache(maxsize=1)
def transmitter():
    from waveform import grant
    from .channel import configure
    configure()
    return grant()


def build(job):
    import numpy as np
    from .channel import synthesize, RADIO, CFO, settings
    root, key, traces = job
    d = folder(root, key)
    if (d/"manifest.json").exists():
        return verify(root, key, traces)
    d.mkdir(exist_ok=True, parents=True)
    seed, db = key
    cfg = settings(seed, traces)
    truth = []
    with (d/"adc.part").open("wb") as out:
        for j in range(traces):
            _, adc, t, _ = synthesize(transmitter(), CFO, dict(RADIO, snr_db=db), cfg, j)
            require(adc.shape == (3240096,) and np.isfinite(adc).all(), "invalid ADC samples")
            adc.tofile(out)
            truth.append(t)
    os.replace(d/"adc.part", d/"adc.cf32le")
    np.savez(d/"truth.npz", **{k: np.concatenate([t[k] for t in truth]) for k in truth[0]})
    meta = dict(key=list(key), traces=traces, source=generator_id())
    meta.update({k: digest(d/k) for k in ("adc.cf32le", "truth.npz")})
    save(d/"manifest.json", meta)
    print("Generated", key, traces, "trajectories", flush=True)
    return meta


def generate(root, keys, traces, jobs):
    tasks = [(root, key, traces) for key in keys]
    if jobs == 1:
        return list(map(build, tasks))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(build, tasks))


def check_split(root, keys, traces):
    import numpy as np
    seen, cohorts = set(), {}
    for key in keys:
        seed, db = key
        verify(root, key, traces, raw=False)
        with np.load(folder(root, key)/"truth.npz", allow_pickle=False) as f:
            t = dict(f)
        ids = seed + np.arange(324*traces)//324
        require(np.array_equal(t["seed"], ids), "wrong trajectory identity")
        require(t["tb"].shape == (324*traces, 32) and t["tb"].dtype == np.uint8, "payload shape")
        if seed in cohorts:
            require(all(np.array_equal(t[k], v) for k,v in cohorts[seed].items()),
                    "different payload or channel draws across SNR")
        else:
            cohorts[seed] = t
            data = set(map(bytes, t["tb"]))
            require(len(data) == len(ids) and not data.intersection(seen), "payload overlap")
            seen.update(data)
    return len(seen)
