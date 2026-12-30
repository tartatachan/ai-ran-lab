"""CPU replay with fresh synthetic IQ, independent labels and separate policy fits."""
import numpy as np
import torch

import fit
import models
from native import BUDGET, CNN, FIRST, PROBE, TRANSFORMER, estimate, replay, verified
from waveform import COUNT, check, grant, noise, simulate

TRAIN = (101, 102, 103, 104, 105, 106)
CALIBRATION = 201
TEST = 301
CLEAN = 401


def failed(rows):
    return (rows['status'] == 0) & (rows['primary'] == 0)


def train_admission(g):
    x, y, group = [], [], []
    for index, seed in enumerate(TRAIN, start=1):
        iq, truth = simulate(g, seed)
        r = replay(g, iq, PROBE)
        mask = failed(r)
        check(np.array_equal(r['retry'] > 0, mask), "incomplete training intervention")
        x.append(r['features'][mask])
        y.append(verified(r, truth)[mask].astype('<f4'))
        group.append(np.full(mask.sum(), index))
    calibration, _ = simulate(g, CALIBRATION)
    # Collect features without spending any retries or using validation outcomes.
    abstain = np.zeros(1024, '<f4')
    abstain[1] = 1
    abstain[28:54] = 1
    r = replay(g, calibration, BUDGET, abstain)
    return fit.fit_scorers(np.vstack(x), np.concatenate(y), np.concatenate(group),
                           r['features'][failed(r)])


def train_estimators():
    estimators = {}
    pilots = noise(np.random.default_rng(732), (72,))
    for family, name in ((CNN, "cnn"), (TRANSFORMER, "transformer")):
        net = models.train(name)
        packed = models.export(net, family-1)
        np.testing.assert_allclose(estimate(family, packed, pilots), models.predict(net, pilots),
                                   atol=2.e-5, rtol=2.e-5)
        estimators[name] = (family, packed)
    return estimators


def evaluate(g, iq, scorers, estimators):
    """Run the same samples with independent receiver state and frozen weights."""
    traces = {"first": replay(g, iq, FIRST)}
    for name, (family, w) in estimators.items():
        traces[name] = replay(g, iq, family=family, weights=w)
    for name, w in scorers.items():
        rows = replay(g, iq, BUDGET, w)
        mask = failed(rows)
        np.testing.assert_array_equal(rows['primary'], traces['first']['primary'])
        np.testing.assert_array_equal(rows['status'], traces['first']['status'])
        np.testing.assert_allclose(rows['score'][mask], fit.scores(rows['features'][mask], w),
                                   atol=2.e-5, rtol=2.e-5)
        check(np.count_nonzero(rows['retry']) <= 12, "retry cap exceeded")
        traces[name] = rows
    return traces


def summary(rows, truth):
    valid = rows['status'] == 0
    correct = verified(rows, truth)
    return (int(valid.sum()), int(rows['primary'].sum()), int(np.count_nonzero(rows['retry'])),
            int((correct & (rows['retry'] != 0)).sum()), int(rows['crc'].sum()), int(correct.sum()))


def main():
    torch.set_num_threads(1)
    g = grant()
    iq, truth = simulate(g, CLEAN, clean=True)
    check(verified(replay(g, iq), truth).all(), "clean reference failed")
    print(f"Clean reference: {COUNT}/{COUNT} exact payloads")
    scorers = train_admission(g)
    estimators = train_estimators()
    iq, truth = simulate(g, TEST)
    results = evaluate(g, iq, scorers, estimators)
    print(f"Test seed {TEST} | {COUNT} arrivals | unpaced CPU replay")
    print("path          synced primary retries rescued CRC_OK exact")
    for name, rows in results.items():
        print(f"{name:12} " + " ".join(f"{n:6d}" for n in summary(rows, truth)))


if __name__ == '__main__':
    main()
