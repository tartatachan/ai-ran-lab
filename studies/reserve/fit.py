"""Train once from disjoint synthetic failures. See README for the packed CPU layout."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

import fit as base
from replication import learn
from replication.bank import require, save, read
from .price import prices

PLAN = read(Path(__file__).with_name("plan.json"))
WIDTH = 961  # 26*24+24 + 24*12+12 + 12+1
NET = 6


def train_member(z, y, seed):
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(26, 24), nn.ReLU(), nn.Linear(24, 12),
                        nn.ReLU(), nn.Linear(12, 1))
    with torch.no_grad():
        net[-1].bias.fill_(-3.6)
    x = torch.from_numpy(z.astype("<f4"))
    target = torch.from_numpy(y.astype("<f4"))
    opt = torch.optim.AdamW(net.parameters(), lr=.006, weight_decay=.012)
    for _ in range(PLAN["epochs"]):
        for ids in torch.randperm(len(x)).split(1024):
            loss = nn.functional.binary_cross_entropy_with_logits(net(x[ids])[:, 0], target[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
    packed = np.concatenate([a.detach().numpy().T.ravel() for a in net.parameters()])
    require(packed.shape == (WIDTH,) and np.isfinite(packed).all(), "invalid MLP")
    return packed


def member(z, a):
    h = np.maximum(0., z @ a[:624].reshape(26, 24) + a[624:648])
    h = np.maximum(0., h @ a[648:936].reshape(24, 12) + a[936:948])
    return h @ a[948:960] + a[960]


def logits(x, w, members):
    if w[0] == NET:
        z = base.transform(x, w)
        return np.mean([member(z, a) for a in members], axis=0)
    raw = base.scores(x, w).astype("<f4").astype(float)
    return logit(np.clip(raw, 1e-6, 1 - 1e-6)) if w[0] == 1 else raw


def predict(x, w, members):
    return expit(w[-2] * logits(x, w, members) + w[-1]).astype("<f4")


def scale(z, labels):
    """A monotone logistic calibration on the independent calibration split."""
    require(np.isfinite(z).all() and set(np.unique(labels)) == {0, 1}, "invalid calibration")

    def objective(theta):
        a, b = theta
        v = a*z + b
        errors = expit(v) - labels
        return (np.logaddexp(0, v) - labels*v).sum(), np.array([z @ errors, errors.sum()])

    result = minimize(objective, [1., 0.], method="L-BFGS-B", jac=True, bounds=[(.01, 10.), (-20., 20.)])
    require(result.success and np.isfinite(result.x).all(), "calibration did not converge")
    return result.x, float(result.fun)


def static_cut(train_scores, scores, valid):
    """Search the historical grid and apply the exact prefix ledger at both fixed loads."""
    _, y, t, g, db = valid
    cuts = np.unique(np.quantile(train_scores, 1 - learn.RATES).astype("<f4"))
    groups, ids = np.unique(np.c_[g, db], axis=0, return_inverse=True)
    where = t, ids.ravel()
    x = np.full((324, len(groups)), -np.inf, np.float32)
    hits = np.zeros_like(x, int)
    x[where], hits[where] = scores, y
    require(np.isfinite(x).sum() == len(y), "duplicate calibration slots")
    cap = np.minimum(12, (195 + 4*np.arange(1,325)[:,None] - 2*np.isfinite(x).cumsum(0)) // 110)
    total = np.zeros(len(cuts), int)
    tries = np.zeros_like(total)
    for busy in (False, True):
        used = np.zeros((len(groups), len(cuts)), int)
        for j in range(324):
            if busy and j % 81 in (67, 68):
                continue
            take = (used < cap[j, :, None]) & (x[j, :, None] >= cuts)
            total += (take * hits[j, :, None]).sum(0)
            used += take
        tries += used.sum(0)
    k = max(range(len(cuts)), key=lambda i: (total[i], -tries[i], cuts[i]))
    return cuts[k], dict(hits=int(total[k]), tries=int(tries[k]))


def examples(path):
    with np.load(path, allow_pickle=False) as z:
        return tuple(z[k] for k in ("x", "y", "slot", "stream", "snr"))


def fit(train, valid, out):
    x, y, _, g, _ = train
    require(not set(g).intersection(valid[3]) and np.isfinite(x).all()
            and x.shape == (len(y), 26) and set(np.unique(y)) == {0, 1}, "invalid training split")
    center = base.weights(x)
    z = base.transform(x, center)
    members = np.stack([train_member(z, y, seed) for seed in PLAN["initializations"]])
    members.tofile(out/"members.f32")

    def candidates():
        net = center.copy()
        net[0] = NET
        yield "Net", "relu-24-12-mean", net
        for split in (False, True):
            yield "Table", "by_action" if split else "shared", base.tabulate(x, y, g, center, split)
        for ridge in PLAN["ridge"]:
            yield "Quad", f"ridge-{ridge}", base.glm(z, y, center, True, ridge)

    trials, best = [], {}
    for name, recipe, w in candidates():
        a, loss = scale(logits(valid[0], w, members), valid[1])
        w[-2:] = a
        predictions = predict(valid[0], w, members)
        w[1], counts = static_cut(predict(x, w, members), predictions, valid)
        trial = dict(arm=name, recipe=recipe, threshold=float(w[1]), log_loss=loss/len(valid[1]), **counts)
        trials.append(trial)
        rank = counts["hits"], -counts["tries"]
        if name not in best or rank > best[name][0]:
            best[name] = rank, trial, w, predictions
        print("Fitted", trial, flush=True)
    selected, curves = {}, []
    for name in PLAN["arms"]:
        _, trial, w, predictions = best[name]
        curves.append(predictions)
        w.tofile(out/f"{name}.f32")
        selected[name] = trial
    # All arms use the very same opportunity price, including tied table scores.
    prices(np.concatenate(curves)).tofile(out/"prices.f32")
    save(out/"fit.json", dict(selected=selected, trials=trials, train=len(y), positives=int(y.sum()),
                              calibration=len(valid[1]), valid_positives=int(valid[1].sum())))
