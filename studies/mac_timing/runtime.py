"""Isolated Mac host policies around the frozen ABI. Only synthetic memory reads."""
import ctypes as ct
from functools import lru_cache
import importlib.util
from pathlib import Path
import resource
import threading
import time

import numpy as np
from replication import bank, replay, campaign

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BANK = ROOT/"build/reproduction"
BUILD = ROOT/"build/mac_timing"
PLAN = bank.read(HERE/"plan.json")
SLOT = np.dtype([(f,"<i8") for f in "slack guard recovering slept overshoot interrupted".split()])
require = bank.require


@lru_cache(maxsize=1)
def native():
    # A second local module instance keeps the stock receiver and its ctypes
    # binding intact. The two instances share the same source, input and layout.
    spec = importlib.util.spec_from_file_location("replication._paced",replay.__file__)
    tuned = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tuned)
    so = ct.CDLL(str(BUILD/"paced.so"))
    f = so.repeat_window
    f.argtypes = replay.library().argtypes
    f.restype = ct.c_int
    tuned.library = lambda: f
    so.mac_qos.argtypes = [ct.c_int]
    so.mac_bind.argtypes = [ct.c_void_p,ct.c_int64]
    so.mac_release.argtypes = []
    return so,tuned


def execute(profile, x, g, w, arm, load, paced=True):
    require(profile in PLAN["profiles"] and arm in PLAN["arms"] and load in PLAN["cpu"],
            "invalid runtime or policy")
    so,tuned = native()
    out,errors = [],[]
    n = len(x)//3240096*324
    require(0<n<=11664 and n//324*3240096==len(x), "incomplete grant bank")
    adaptive = profile=="adaptive" and paced
    trace = np.zeros(n if adaptive else 0, dtype=SLOT)
    caller = so.mac_qos(0)

    def run():
        try:
            previous = so.mac_qos(0)
            level = so.mac_qos(int(profile!="base"))
            require(level>=0 and (profile=="base" or level==33),"requested QoS unavailable")
            if adaptive:
                require(so.mac_bind(trace.ctypes.data,n)==0,"trace binding")
            try:
                runtime = tuned if profile=="adaptive" else replay
                usage = resource.getrusage(resource.RUSAGE_SELF)
                cpu = time.thread_time_ns()
                rows,events,stats = runtime.run(x,g,w["phase"],w["proposal"],w[arm],
                                              paced=paced,blocked=load=="blocked")
                cpu = time.thread_time_ns()-cpu
                end = resource.getrusage(resource.RUSAGE_SELF)
                stats.update(qos_before=previous,qos=level,qos_after=so.mac_qos(0),thread_ns=cpu)
                for k in ("ru_nvcsw","ru_nivcsw","ru_minflt","ru_majflt"):
                    stats[k] = int(getattr(end,k)-getattr(usage,k))
            finally:
                if adaptive:
                    require(so.mac_release()==0,"short or invalid pacing trace")
            require(level==stats["qos_after"],"worker QoS changed")
            if adaptive:
                require(np.array_equal(trace["slack"],1000000-rows["ready"]+rows["target"]),
                        "slot trace shifted")
                require(np.all(trace["slept"][trace["recovering"]==1]==0),"sleep during catch-up")
            out.append((rows,events,stats,trace))
        except BaseException as exc:
            errors.append(exc)

    if profile=="base":
        run()
    else:
        worker = threading.Thread(target=run, name="airan-mac-cpu")
        worker.start()
        worker.join()
    require(so.mac_qos(0)==caller,"caller QoS changed")
    if errors:
        raise errors[0]
    return out[0]


def smoke():
    from replication.prior import parameters
    g = parameters()
    campaign.validate(BANK,g,36,raw=False)
    w = campaign.arrays(BANK)
    x = np.fromfile(bank.folder(BANK,(672001,3))/"adc.cf32le", "<c8", count=3240096)
    require(len(x)==3240096,"truncated smoke")
    x.flags.writeable=False
    for arm in PLAN["arms"]:
        ref = None
        for p in PLAN["profiles"]:
            r,e,_,_ = execute(p,x,g,w,arm,"blocked",False)
            selection = np.c_[r["crc"],r["payload"],e["primary"],e["action"],e["probability"]]
            if ref is None:
                ref=selection
            require(np.array_equal(selection,ref),"changed unpaced output")
            r,e,s,t=execute(p,x,g,w,arm,"blocked")
            require((r["ready"]>=r["target"]).all() and s["completed"]==324,"paced terminal")
            print(arm,p,s["qos"],s["cpu_ns"]//324000,"us CPU/packet",len(t),flush=True)
            if p=="adaptive":
                require((t["slept"]>0).any() and (t["recovering"]>0).any(),"missing sleep or recovery")
    try:
        execute("adaptive",x[:-1],g,w,"Net","normal")
    except ValueError:
        print("PASS truncated bank, fixed equivalence, paced windows and debt recovery")
    else:
        raise AssertionError("invalid bank accepted")


if __name__=="__main__":
    smoke()
