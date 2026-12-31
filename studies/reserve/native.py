"""Pinned C++ entry point. No truth, measurements from future packets or test SNR."""
import ctypes as ct
from functools import lru_cache
import importlib.util

import numpy as np
from replication import replay
from replication.bank import require
from .build import BUILD
from .fit import PLAN, WIDTH, predict
from .price import requests, STATES, LIMIT


@lru_cache(maxsize=1)
def library():
    fn = ct.CDLL(str(BUILD/"reserve.so")).reserve_window
    fn.argtypes = list(replay.library().argtypes) + [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_size_t, ct.c_int]
    fn.restype = ct.c_int
    return fn


def buffers(w):
    members, table = w["members"], w["prices"]
    for a, shape in ((members, (3, WIDTH)), (table, (STATES, LIMIT))):
        require(a.shape == shape and a.dtype == np.dtype("<f4") and a.flags.c_contiguous
                and not a.flags.writeable, "invalid model layout")
    return members, table


def execute(iq, g, w, arm, policy, load, host):
    require(arm in PLAN["arms"] and policy in PLAN["policies"] and load in PLAN["cpu"], "unknown arm")
    members, table = buffers(w)
    fn = library()
    # Each invocation owns its Python binding. The native scope is thread-local.
    spec = importlib.util.spec_from_file_location("replication._reserve", replay.__file__)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)

    def call(*args):
        return fn(*args, members.ctypes.data, members.size, table.ctypes.data, table.size,
                  int(policy == "reserve"))

    api.library = lambda: call
    return api.run(iq, g, w["phase"], w["proposal"], w[arm], paced=host, blocked=load == "blocked")


def oracle(w):
    members, table = buffers(w)

    def audit(arm, policy, model, x, fail, take, value):
        require(arm in PLAN["arms"] and policy in PLAN["policies"] and model is w[arm], "wrong model")
        expected = predict(x, model, members)
        require(np.array_equal(expected, value[fail]), "float32 score mismatch")
        want = requests(fail, take, value, table) if policy == "reserve" else fail & (value >= model[1])
        return expected, want

    return audit
