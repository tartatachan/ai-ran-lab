"""Typed boundary for the memory-only C++ receiver. No payload truth crosses it."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path

import numpy as np

from waveform import COUNT, check

ADAPTIVE, CNN, TRANSFORMER = 1, 2, 3
FIRST, PROBE, BUDGET = 0, 1, 2
RESULT = np.dtype([(k, '<i4') for k in ('status', 'primary', 'candidate', 'retry', 'crc', 'nms', 'bp')]
                  + [('score', '<f4'), ('features', '<f4', 26), ('payload', 'u1', 32)], align=True)


class Span(ct.Structure):
    _fields_ = [('data', ct.c_void_p), ('size', ct.c_size_t)]


@lru_cache(maxsize=1)
def library():
    lib = ct.CDLL(str(Path(__file__).resolve().parents[1]/'build/receiver.so'))
    lib.run_receiver.argtypes = [ct.c_int]*3 + [ct.POINTER(Span), ct.c_size_t] + [ct.c_void_p, ct.c_size_t]*2
    lib.run_receiver.restype = ct.c_int
    lib.neural_estimate.argtypes = [ct.c_int] + [ct.c_void_p, ct.c_size_t]*3
    lib.neural_estimate.restype = ct.c_int
    return lib


def vector(a, dtype, length):
    check(isinstance(a, np.ndarray) and a.dtype == np.dtype(dtype) and a.shape == (length,)
          and a.flags.c_contiguous and a.flags.aligned, f"expected {length} contiguous {dtype}")
    return a


def estimate(family, weights, pilots):
    vector(weights, '<f4', {CNN: 1796, TRANSFORMER: 2536}[family])
    vector(pilots, '<c8', 72)
    out = np.empty(144, '<c8')
    rc = library().neural_estimate(family, weights.ctypes.data, weights.size,
                                   pilots.ctypes.data, 144, out.ctypes.data, 288)
    check(rc == 0, f"neural_estimate rejected input ({rc})")
    return out


def replay(g, iq, mode=FIRST, scorer=None, blocked=False, family=ADAPTIVE, weights=None, soft=None):
    if scorer is None:
        scorer = np.zeros(1024, '<f4')
        scorer[28:54] = 1
    if weights is None:
        weights = np.empty(0, '<f4')
    arrays = [vector(iq, '<c8', COUNT*10000+96), vector(g.coeff, '<f4', 14832),
              vector(weights, '<f4', {ADAPTIVE: 0, CNN: 1796, TRANSFORMER: 2536}[family]),
              vector(g.ptr, '<i4', 665), vector(g.col, '<i4', 3844),
              vector(g.mapping, '<i4', 864), vector(scorer, '<f4', 1024)]
    spans = (Span*len(arrays))(*(Span(a.ctypes.data if a.size else None, a.nbytes) for a in arrays))
    out = np.empty(COUNT, RESULT)
    if soft is not None:
        vector(soft, '<f4', COUNT*864)
        check(soft.flags.writeable and not any(np.shares_memory(a,soft) for a in arrays),
              "need a separate writable LLR buffer")
    output = (None, 0) if soft is None else (soft.ctypes.data, soft.nbytes)
    rc = library().run_receiver(family, mode, int(blocked), spans, len(arrays),
                                out.ctypes.data, out.nbytes, *output)
    check(rc == 0, f"run_receiver failed ({rc})")
    return out


def verified(rows, truth):
    check(truth.shape == (COUNT, 32) and truth.dtype == np.uint8, "expected 324 payloads")
    return (rows['status'] == 0) & (rows['crc'] == 1) & (rows['payload'] == truth).all(axis=1)
