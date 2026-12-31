"""Finite-horizon value of reserving one retry, computed before replay."""
import numpy as np

from replication.bank import require

SLOTS = 324
LIMIT = 12
STATES = SLOTS * (SLOTS + 1) // 2


def prices(probabilities, slots=SLOTS):
    """Row t*(t+1)/2+f uses f failures strictly before slot t. Column k counts retries."""
    p = np.sort(np.asarray(probabilities, dtype=float))
    require(p.ndim == 1 and len(p) and np.all((p >= 0) & (p <= 1))
            and 1 <= slots <= SLOTS, "invalid reserve problem")
    suffix = np.r_[np.cumsum(p[::-1])[::-1], 0.]
    price = np.empty((slots * (slots + 1) // 2, LIMIT), dtype="<f4")
    # V(t,f,k) is the expected number of additional successful repairs.
    # Keep only t+1 during the backwards sweep. Column LIMIT is always zero.
    v = np.zeros((slots + 1, LIMIT + 1))
    for t in range(slots - 1, -1, -1):
        f = np.arange(t + 1)[:, None]
        k = np.arange(LIMIT)
        rate = (f + 5) / (t + 24)
        no_failure = v[:t+1, :-1]
        skip = v[1:t+2, :-1]
        spend = v[1:t+2, 1:]
        delta = np.clip(skip - spend, 0., 1.)
        start = t * (t + 1) // 2
        price[start:start+t+1] = delta
        i = np.searchsorted(p, delta, side="right")
        upside = (suffix[i] - (len(p) - i) * delta) / len(p)
        eligible = 350 + 4*(t+1) - 2*(f+1) - 110*(k+1) >= 155
        v[:t+1, :-1] = no_failure + rate * (skip - no_failure + eligible * upside)
    return price


def requests(fail, take, probability, table):
    """Reconstruct the price at each decision from the observed prefix alone."""
    def previous(x):
        return (np.cumsum(x.reshape(-1, SLOTS), axis=1).ravel() - x)

    t = np.arange(len(fail)) % SLOTS
    row = t * (t + 1) // 2 + previous(fail)
    k = previous(take)
    require(np.all(k <= LIMIT) and table.shape == (STATES, LIMIT), "invalid prefix")
    return fail & (k < LIMIT) & (probability >= table[row, np.minimum(k, LIMIT - 1)])
