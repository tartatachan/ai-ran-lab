"""Run the full benchmark or a reduced integration check without hardware."""
import argparse
from pathlib import Path
import shutil
import traceback
import unittest


def train(root, traces):
    from . import campaign, learn, phase, prior, propose
    out = root/"models"
    out.mkdir()
    g = prior.parameters()
    gate = phase.fit(g, out, quick=traces == 9)
    proposal = propose.fit(root, g, gate, traces)
    weights = learn.calibrate(root, g, gate, proposal, traces)
    for key, v in dict(weights, phase=gate, proposal=proposal).items():
        v.astype("<f4", copy=False).tofile(out/(key+".f32"))
    return g, {f.name: campaign.digest(f) for f in sorted(out.iterdir())}


def run(root, jobs, smoke, fixed_only):
    from . import bank, campaign
    if root.exists():
        raise FileExistsError(f"Choose a fresh output directory. Already present: {root}")
    traces = 9 if smoke else 36
    # Only reject jobs where even ADC data alone cannot fit.
    root.parent.mkdir(exist_ok=True, parents=True)
    raw = len(bank.ALL)*traces*3240096*8
    free = shutil.disk_usage(root.parent).free
    bank.require(free >= raw, f"ADC alone needs {raw/1e9:.2f} GB plus space for logs and replay")
    root.mkdir(mode=0o700)
    print(f"Writing to {root}. ADC data alone uses {raw/1e9:.2f} GB.", flush=True)
    source = campaign.sources()
    state = dict(start=campaign.now(), version=campaign.version(), status="generating",
                 profile=campaign.split(traces), jobs=jobs, fixed_only=fixed_only,
                 source=source, driver=bank.digest(Path(__file__)))
    bank.save(root/"run.json", state)
    try:
        bank.generate(root, bank.ALL, traces, jobs)
        state.update(generated=campaign.now(), status="fitting")
        bank.save(root/"run.json", state)
        g, state["training"] = train(root, traces)
        campaign.freeze(root, g, traces, state["start"], source)
        state.update(frozen=campaign.now(), status="replaying")
        bank.save(root/"run.json", state)
        if not fixed_only:
            campaign.measure(root, g, traces, "host")
        campaign.measure(root, g, traces, "fixed")
        state.update(replayed=campaign.now(), status="scoring")
        bank.save(root/"run.json", state)
        from .report import analyze
        analyze(root, g, fixed_only)
        state["status"] = "complete"
    except BaseException:
        (root/"failure.log").write_text(traceback.format_exc())
        state.update(failed_at=state["status"], status="failed")
        raise
    finally:
        state["end"] = campaign.now()
        bank.save(root/"run.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("build/reproduction"))
    parser.add_argument("--jobs", type=int, default=2, help="workers for IQ generation only")
    opts = parser.add_mutually_exclusive_group()
    opts.add_argument("--smoke", action="store_true", help="reduced training and replay, no host gate")
    opts.add_argument("--fixed-only", action="store_true", help="skip measured host replay")
    opts.add_argument("--score-only", action="store_true", help="audit an existing completed replay")
    opts.add_argument("--test", action="store_true", help="run protocol unit tests")
    args = parser.parse_args()
    if args.test:
        from . import tests
        unittest.main(module=tests, argv=["replication"], verbosity=2)
        return
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.root.resolve()
    if args.score_only:
        from . import bank, prior, report
        fixed = (root/"run.json").is_file() and bank.read(root/"run.json")["fixed_only"]
        report.analyze(root, prior.parameters(), fixed_only=fixed)
    else:
        run(root, args.jobs, args.smoke, args.fixed_only)


if __name__ == "__main__":
    main()
