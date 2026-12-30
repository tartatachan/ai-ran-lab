"""Native receiver boundary for a complete bank. No ground truth or RF labels."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import numpy as np
from native import Span, vector
from .bank import folder, require
from .channel import settings


def fields(names, dtype="<i8"):
    return [(k, dtype) for k in names.split()]


ROW = np.dtype(
    fields("index status segment reset target first last sample_end start synced ready cpu nms bp crc front_ns")
    + fields("cp half pilot raw_hz hz noise shift peak ratio", "<f8")
    + [("llr","u1",32),("payload","u1",32)]
    + fields("candidates origin lost relock age") + fields("confidence score margin prior_drop delay","<f8")
    + fields("armed offered retained run") + fields("point error speed correction","<f8")
    + fields("enabled level prior_vote restored_rb transitions alarms")
    + fields("slope benefit shadow_speed phase_score","<f8")
    + fields("fir_ns head_ns due returned call block_end"), align=True)
EVENT = np.dtype(
    fields("primary source chosen action slack skip_time select_ns retry_ns retry_bp write_ns")
    + [("x","<f4",16),("score","<f4"),("angle","<f4"),("need","<i8"),("candidate","<f4"),
       ("original","<i4"),("feature","<f4",10),("probability","<f4"),("us","<f4"),
       ("request","<i4"),("rejected","<i4")], align=True)
STATS = ("t0 stream_ns cpu_ns cold_ns completed missing gaps timeout overflow rejected restart bad "
         "stale skipped_seq reads high calls samples recv_ns").split()
OPT = np.dtype(fields("count shard mode blocks pace") + fields("noise factor","<f4") +
               fields("arm kind"), align=True)
MODES = {"hp": 1, "prior": 2, "undo": 3, "scale": 4, "full": 7}


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(Path(__file__).resolve().parents[2]/"build/replication.so"))
    f = lib.repeat_window
    f.argtypes = [ct.c_int,ct.c_int,ct.POINTER(Span),ct.c_size_t,ct.c_int,
                  ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t]
    f.restype = ct.c_int
    return f


@lru_cache(maxsize=4)
def reads(traces, window):
    if window:
        widths = np.tile(np.array([500]*6 + [27] + [500]*13 + [473], dtype="<i8"),324)
        stop = widths.cumsum()
        start = stop-widths
    else:
        start = np.arange(0, 3240000, 512, dtype="<i8")
        stop = np.minimum(start+512,3240000)
    require(stop[-1] == 3240000 and np.all(stop>start), "bad block schedule")
    low = start*96//125
    base = np.arange(traces)[:, None]*324*7680
    return np.column_stack(((base+low).ravel(), np.tile(start,traces),
                            np.tile(stop*96//125-low,traces),np.tile(stop-start,traces))).astype("<i8")


def samples(root, key, traces):
    # Resident memory removes disk IO from the timed replay.
    x = np.fromfile(folder(root,key)/"adc.cf32le","<c8")
    vector(x, "<c8", traces*3240096)
    x.flags.writeable=False
    return x


def run(iq, g, gate, proposal=None, scorer=None, *, mode="full", paced=False, blocked=False):
    traces, tail = divmod(iq.size,3240096)
    require(1<=traces<=36 and not tail, "truncated input")
    probe = scorer is None
    require((mode=="full" and proposal is not None) or (mode!="full" and probe), "invalid mode")
    require(not (probe and (paced or blocked)), "probe cannot be timed")
    n = traces*324
    blocks = reads(traces, not probe)
    opt = np.array((n,324,9,len(blocks),int(paced),1.,.675,2,4),dtype=OPT)
    code = np.zeros(1300, "<f4")
    if proposal is not None:
        code[:276] = vector(proposal, "<f4", 276)
    if probe:
        code[276+28:276+54]=1
    else:
        code[276:] = vector(scorer, "<f4", 1024)
    r = np.empty(n,ROW)
    e = np.zeros(n,EVENT)
    stats = np.zeros(len(STATS),"<i8")
    arrays = [opt,vector(iq,"<c8",traces*3240096),blocks,None,vector(g.coeff,"<f4",14832),
              vector(gate,"<f4",594),vector(g.ptr,"<i4",665),vector(g.col,"<i4",3844),
              vector(g.mapping,"<i4",864),r,stats]
    views = (Span*len(arrays))()
    for i,a in enumerate(arrays):
        if a is not None:
            views[i]=Span(a.ctypes.data,a.nbytes)
    rc = library()(probe,blocked,views,len(arrays),MODES[mode],code.ctypes.data,code.nbytes,
                   e.ctypes.data,e.nbytes)
    require(rc==0, f"native replay rejected input ({rc})")
    m=dict(zip(STATS,map(int,stats)))
    require(m["completed"]==n and m["samples"]==iq.size and m["calls"]==len(blocks)+traces
            and not m["gaps"] and np.array_equal(r["index"],np.arange(n)), "incomplete replay")
    if not probe:
        require(np.array_equal(r["sample_end"],np.arange(n)*7680+2324)
                and np.array_equal(r["sample_end"],r["block_end"]), "grant window")
        if paced:
            require(np.all(r["due"]-r["target"]==307500), "read schedule drift")
    return r,e,m
