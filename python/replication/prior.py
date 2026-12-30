"""Rebuild the short-grant filter from a separate, deterministic TDL-C draw."""
from dataclasses import replace
import numpy as np
import torch
from scipy.linalg import solve_triangular
from sionna.phy import config
from sionna.phy.channel import cir_to_ofdm_channel
from sionna.phy.channel.tr38901 import TDL

from waveform import grant, check
from .channel import configure, power


def mixture():
    seed = 91001
    freqs = torch.arange(-150, 150, dtype=torch.float32)*15000.
    blocks = []
    for speed in (3, 40, 80, 120):
        substream = seed*1000 + speed
        config.seed = substream
        torch.manual_seed(substream)
        model = TDL("C", 300.e-9, 2.6e9, min_speed=speed/3.6, max_speed=speed/3.6,
                    spec_version="19.2", device="cpu")
        for _ in range(32):
            a, tau = model(32, 14, 14000.)
            h = cir_to_ofdm_channel(freqs, a, tau, normalize=False)
            blocks.append(h[:, 0, 0, 0, 0].numpy().copy())
    h = np.concatenate(blocks)[np.random.default_rng(seed).permutation(4096)]
    h *= np.float32(1/np.sqrt(np.mean(abs(h)**2, dtype=np.float64)))
    return h


def parameters():
    configure()
    g = grant()
    h = mixture()[:, :4, 78:222]
    y = h.reshape(len(h), -1).astype(np.complex128)
    p = y[:, :144:2]
    r = y.T @ p.conj()/len(y)
    l = np.linalg.cholesky(r[:144:2] + np.eye(72)*(power(5)/2))
    a = solve_triangular(l, r.conj().T, lower=True).conj().T
    _, u = np.linalg.eigh(a.conj().T@a)
    u = u[:, -12:]
    left = a@u
    right = solve_triangular(l.conj().T, u, lower=False).conj().T
    var = (np.mean(abs(y)**2, axis=0)-np.sum(abs(left)**2, axis=1)).reshape(4, 144)
    check(var.min() > 0, "invalid prior variance")
    left = left.astype('<c8').reshape(4, 144, 12)
    loss = (np.abs(left[1:, :, :-4])**2).sum(-1)
    drift = (np.abs(left[1:, :, -4:]-left[2, :, -4:])**2).sum(-1)
    var = var[1:].astype('<f4')
    c = np.concatenate([g.coeff[:144], right.astype('<c8').ravel().view('<f4'),
                        left[1:].ravel().view('<f4'), var.ravel(), (var+loss+drift).ravel(),
                        left[0, ::2].ravel().view('<f4')])
    check(c.shape == (14832,) and c.dtype == np.float32 and np.isfinite(c).all(), "filter pack")
    return replace(g, coeff=c)
