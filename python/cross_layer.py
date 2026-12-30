"""Paired-observation experiment for the 3C single-user scheduling policy."""
import ctypes as ct
from dataclasses import dataclass

import numpy as np
import torch
from scipy.special import expit

import fit
import heads
from experiment import train_admission
from native import PROBE, Span, library, replay, vector, verified
from waveform import COUNT, check, grant, simulate

OFFER = np.dtype([(k, '<i4') for k in ('valid', 'primary', 'local', 'chase')]
                 + [('x', '<f4', 16)], align=True)
DECISION = np.dtype([(k, '<i4') for k in ('arrival', 'birth', 'delayed', 'repeat',
                                          'action', 'ack', 'request', 'local')]
                    + [('link', '<f4'), ('predictions', '<f4', 3)], align=True)
HEAD = 269
FIT_SEEDS = (601, 602, 603)
TEST_SEED = 801


@dataclass
class Pairs:
    # The C++ policy receives only offers. Exact payload checks stay in Python.
    offers: np.ndarray
    correct: np.ndarray


def combine(g, a, b):
    arrays = (vector(g.ptr, '<i4', 665), vector(g.col, '<i4', 3844),
              vector(a, '<f4', COUNT*864), vector(b, '<f4', COUNT*864))
    spans = (Span*4)(*(Span(x.ctypes.data, x.nbytes) for x in arrays))
    fn = library().combine_pairs
    fn.argtypes = [ct.POINTER(Span), ct.c_size_t, ct.c_void_p, ct.c_size_t]
    fn.restype = ct.c_int
    out = np.empty((COUNT, 33), 'u1')
    rc = fn(spans, 4, out.ctypes.data, out.nbytes)
    check(rc == 0, f"soft combining failed ({rc})")
    return out


def observations(g, seed, scorers):
    """Index by payload and transmission type. A delayed grant has one alternative draw."""
    def observe(branch):
        iq, truth = simulate(g, 10*seed+branch, payload_seed=seed)
        llr = np.zeros(COUNT*864, '<f4')
        r = replay(g, iq, PROBE, soft=llr)
        return r, llr, truth

    repeat, soft, truth = observe(2)
    offers = np.zeros(2*COUNT, OFFER)
    correct = np.zeros((2, COUNT, 3), bool)
    for j, o in enumerate(offers.reshape(2, COUNT)):
        r, llr, reference = observe(j)
        check(np.array_equal(reference, truth), "mismatched payloads")
        both = (r['status'] == 0) & (repeat['status'] == 0)
        merged = combine(g, llr, soft)
        o['valid'] = r['status'] == 0
        o['primary'] = r['primary']
        o['local'] = r['crc'] & (r['retry'] != 0)
        o['chase'] = both & (merged[:, 0] == 1)
        exact = verified(r, truth)
        correct[j, :, 0] = exact & (r['primary'] == 1)
        correct[j, :, 1] = exact & (r['retry'] != 0)
        correct[j, :, 2] = (o['chase'] == 1) & (merged[:, 1:] == truth).all(1)
        f = r['features']
        x = o['x']
        x[:, 0] = expit(fit.scores(f, scorers['mlp']))
        x[:, 1] = 110.  # fixed local cost in microseconds
        x[:, 2] = fit.scores(f, scorers['table'])
        x[:, 3:11] = f[:, [1, 2, 9, 10, 12, 13, 14, 15]]
        x[:, 11:15] = f[:, 22:26]
        # Column 15 is filled from prior feedback by the scheduler.
    return Pairs(offers, correct)


def training_rows(pairs):
    """Only training uses the next three potential outcomes as displacement labels."""
    now = pairs.offers[:COUNT]
    ids = np.flatnonzero((now['valid'] == 1) & (now['primary'] == 0))
    ids = ids[ids < COUNT-3]
    q = .5
    link = []
    for ack in now['primary']:
        link.append(q)
        q = .875*q + .125*int(ack)
    x = now['x'][ids].astype(float)
    x[:, 15] = np.asarray(link)[ids]
    displaced = pairs.correct[0, :, 0] & ~pairs.correct[1, :, 0]
    lost = displaced[ids[:, None]+[1, 2, 3]].mean(1)
    y = np.column_stack((pairs.correct[0, ids, 1:3], lost))
    return x, y


def train_policy(g, scorers):
    trials = [training_rows(observations(g, seed, scorers)) for seed in FIT_SEEDS]
    x, y = (np.vstack(columns) for columns in zip(*trials))
    options = dict(fit_seed=811, epochs=90, decay=.002, step=.01)
    return np.concatenate([heads.train(x, y[:, j], options, j) for j in range(3)])


def schedule(offers, w, full, table):
    vector(offers, OFFER, 2*COUNT)
    vector(w, '<f4', 3*HEAD)
    fn = library().schedule_trace
    fn.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p, ct.c_size_t]*3
    fn.restype = ct.c_int
    rows = np.empty(COUNT, DECISION)
    rc = fn(int(full), int(table), offers.ctypes.data, offers.nbytes, w.ctypes.data, w.size,
            rows.ctypes.data, rows.nbytes)
    check(rc == 0, f"MAC replay failed ({rc})")
    return rows


def report(pairs, rows):
    delivered = set()
    for t, r in enumerate(rows):
        b = int(r['birth'])
        if b < 0:
            continue
        check(0 <= t-b < 4 and rows['arrival'][b], "invalid service age")
        choice = 2 if r['repeat'] else int(r['local'])
        if r['ack'] and pairs.correct[r['delayed'], b, choice]:
            check(b not in delivered, "duplicate delivery")
            delivered.add(b)
    return tuple(int(rows[k].sum()) for k in ('arrival', 'local', 'request', 'repeat')) + (len(delivered),)


def main():
    torch.set_num_threads(1)
    g = grant()
    scorers = train_admission(g)
    w = train_policy(g, scorers)
    pairs = observations(g, TEST_SEED, scorers)
    print(f"Single-user MAC | {COUNT} slots | modeled service | paired observations")
    print("load   heads    arrivals local requests repeat exact")
    for full in (False, True):
        for table in (True, False):
            rows = schedule(pairs.offers, w, full, table)
            label = 'full' if full else 'gaps'
            method = 'table' if table else 'mlp'
            print(f"{label:6} {method:6}  " + " ".join(f"{v:6d}" for v in report(pairs, rows)))


if __name__ == '__main__':
    main()
