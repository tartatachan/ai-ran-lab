"""Create the secondary Mac A/A build without touching the primary study."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
ROOT = HERE.parents[2]
OUT = ROOT/"build/mac_bounded"


def replace(text, old, new):
    if text.count(old)!=1:
        raise ValueError("unrecognized primary source anchor "+old)
    return text.replace(old,new)


def section(text, begin, end, body):
    i=text.index(begin)
    return replace(text,text[i:text.index(end,i)],body)


def prepare():
    plan=json.loads((SRC/"plan.json").read_text())
    plan.update(profiles=["base","bounded"],version="mac-bounded-1")
    files={"plan.json":json.dumps(plan,indent=2)+"\n","__init__.py":""}
    for f in ("protocol.md","local.sh"):
        files[f]=(HERE/f).read_text()
    for f in ("pacer.hpp","overlay.py","host.mk","runtime.py","test_pacer.cpp","trial.py","review.py"):
        files[f]=(SRC/f).read_text()

    files["overlay.py"]=replace(files["overlay.py"],'ROOT/"build/mac_timing"','ROOT/"build/mac_bounded"')
    test=section(files["test_pacer.cpp"],"    macpace::Plan p;","    std::array",
                 (HERE/"test_policy.inc").read_text())
    files["test_pacer.cpp"]=test
    h=section(files["pacer.hpp"],"struct Plan {","struct State {",(HERE/"plan.hpp").read_text()+"\n")
    h=replace(h,"min_lead = 115000, max_lead = 320000","min_lead = 480000, max_lead = 650000")
    h=replace(h,"s.slack <= 0","s.slack <= 200000")
    files["pacer.hpp"]=replace(h,"const auto until = next - s.guard;",
                                  "const auto until = plan.deadline(next,ready);")

    rt=replace(files["runtime.py"],'BUILD = ROOT/"build/mac_timing"','BUILD = HERE')
    rt=replace(rt,'level = so.mac_qos(int(profile!="base"))','level = so.mac_qos(0)')
    rt=replace(rt,'(profile=="base" or level==33)','level==33')
    rt=section(rt,'    if profile=="base":\n        run()', '    require(so.mac_qos(0)==caller',
               '    run()\n')
    files["runtime.py"]=rt.replace('"adaptive"','"bounded"')
    files["review.py"]=files["review.py"].replace('"adaptive"','"bounded"')
    trial=replace(files["trial.py"],"shift=(i+ARM.index(a))%3","shift=(i+ARM.index(a))%len(PROFILES)")
    trial=replace(trial,'choices=("aa","new")','choices=("aa",)')
    files["trial.py"]=trial
    OUT.mkdir(exist_ok=True,parents=True)
    for name,content in files.items():
        (OUT/name).write_text(content)
    sources=[SRC/k for k in ("plan.json","pacer.hpp","overlay.py","host.mk","runtime.py",
                               "test_pacer.cpp","trial.py","review.py")]
    sources.extend(HERE/f for f in ("protocol.md","plan.hpp","test_policy.inc","prepare.py","local.sh"))
    manifest={str(p.relative_to(ROOT)):sha256(p.read_bytes()).hexdigest() for p in sources}
    (OUT/"source.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    prepare()
