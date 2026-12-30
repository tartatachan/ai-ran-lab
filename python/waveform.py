"""Independent transmitter and fixed-grant adapter for one CPU simulation."""
from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import resample_poly
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter

COUNT = 324
BINS = np.arange(-72, 72)
TAPS = np.array([0, 2, 5, 9, 16])
POWER = np.array([.44, .27, .16, .09, .04])
BASIS = np.exp((-2j*np.pi/512)*BINS[:, None]*TAPS)
CP = (40, 36, 36, 36)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def coefficients(pilot):
    """Rank-12 LMMSE at a fixed design SNR. The actual noise is estimated in C++."""
    cov = (BASIS*POWER) @ BASIS.conj().T + 1.e-6*np.eye(144)
    chol = np.linalg.cholesky(cov[::2, ::2] + .5*10**(-.4)*np.eye(72))
    g = np.linalg.solve(chol, cov[::2]).conj().T
    _, u = np.linalg.eigh(g.conj().T @ g)
    u = u[:, -1:-13:-1]
    left = g @ u
    right = np.linalg.solve(chol.conj().T, u).conj().T

    def variance(rank):
        return np.tile(np.maximum(1.e-6, 1 - np.sum(abs(left[:, :rank])**2, axis=1)), 3)

    filt = np.concatenate((pilot.conj()*.5, right.ravel(), np.tile(left, (3, 1)).ravel()))
    packed = np.concatenate((filt.astype('<c8').view('<f4'), variance(12), variance(4),
                             left[::2].ravel().astype('<c8').view('<f4'))).astype('<f4')
    check(packed.shape == (14832,) and np.isfinite(packed).all(), "bad filter")
    return packed
@torch.inference_mode()
def permutation(tb):
    enc=tb._tb_encoder
    check(tb.n==enc.cw_lengths_sum==enc.ldpc_encoder.n==864 and
          tb._num_cbs==enc.num_tx==1 and enc.k_padding==0 and tb.tb_size==256 and
          tb._cb_crc_decoder is None and tb._tb_crc_decoder.crc_degree=="CRC16" and
          tb._descrambler is not None,"unsupported grant")
    def apply(x):
        return torch.index_select(tb._descrambler(x),-1,tb._output_perm_inv)
    k=torch.arange(1,865,dtype=torch.float32).reshape(1,1,-1)
    q=apply(k).reshape(-1)
    p=q.numpy().astype(np.int32)
    check(np.array_equal(np.sort(abs(p)),np.arange(1,865)) and
          np.array_equal(q.numpy(),p),"not a signed permutation")
    for x in (torch.sin(k),torch.cos(k/37),-k):
        src=x.numpy().reshape(-1)[np.abs(p)-1]
        check(np.array_equal(apply(x).numpy().ravel(),np.where(p<0,-src,src)),
              "unexpected descrambler or layout")
    return p



@dataclass(frozen=True)
class Grant:
    tx: PUSCHTransmitter
    coeff: np.ndarray
    ptr: np.ndarray
    col: np.ndarray
    mapping: np.ndarray


def grant():
    p = PUSCHConfig()
    p.carrier.n_size_grid = 12
    p.carrier.n_cell_id = 0
    p.carrier.slot_number = 8
    p.carrier.subcarrier_spacing = 15
    p.mapping_type = "B"
    p.symbol_allocation = [0, 4]
    p.n_rnti = 4660
    p.num_layers = p.num_antenna_ports = 1
    p.dmrs.n_id = p.dmrs.n_scid = 0
    p.dmrs.dmrs_port_set = [0]
    p.dmrs.config_type = p.dmrs.length = 1
    p.dmrs.num_cdm_groups_without_data = p.dmrs.type_a_position = 2
    p.dmrs.additional_position = 0
    p.tb.mcs_table = 1
    p.tb.mcs_index = 4
    p.tb.n_id = 0
    p.check_config()
    check((p.tb_size, p.num_coded_bits, p.dmrs_symbol_indices) == (256, 864, [0]),
          "incompatible PUSCH configuration")
    tx = PUSCHTransmitter(p, return_bits=False, output_domain="freq", device="cpu")
    tb = PUSCHReceiver(tx, return_tb_crc_status=True, device="cpu")._tb_decoder
    pcm = tb._decoder.pcm.astype(np.int32).tocsr()
    pcm.sort_indices()
    check(pcm.shape == (664, 1024) and pcm.nnz == 3844 and np.all(pcm.data == 1),
          f"unsupported LDPC graph {pcm.shape}")
    return Grant(tx, coefficients(np.asarray(p.dmrs_grid[0, ::2, 0])),
                 pcm.indptr.astype('<i4'), pcm.indices.astype('<i4'), permutation(tb))


def noise(rng, shape):
    z = rng.standard_normal((*shape, 2), dtype=np.float32)
    return z.view(np.complex64)[..., 0] * np.float32(2**-.5)


def channels(rng, count):
    return ((noise(rng, (count, len(TAPS))) * np.sqrt(POWER)) @ BASIS.T).astype('<c8')


@torch.inference_mode()
def simulate(g, seed, clean=False, payload_seed=None):
    """Return complex 10 MS/s samples and separate, evaluator-only payload bytes."""
    rng = np.random.default_rng(seed)
    source = rng if payload_seed is None else np.random.default_rng(payload_seed)
    bits = source.integers(0, 2, (COUNT, 256), dtype=np.uint8)
    grid = g.tx(torch.from_numpy(bits[:, None]).float())[:, 0, 0].numpy()
    check(grid.shape == (COUNT, 4, 144), "bad resource grid")
    sigma = np.full(COUNT, .001)
    cfo = np.zeros(COUNT)
    if not clean:
        h = channels(rng, COUNT)
        # A packet sees a fixed multipath response with residual symbol phase drift.
        drift = rng.uniform(-.23, .23, (COUNT, 1, 1))
        grid *= h[:, None, :] * np.exp(1j*drift*np.arange(4)[None, :, None])
        sigma = 10**(-rng.uniform(1., 8., COUNT)/20)
        cfo = rng.uniform(-250., 250., COUNT)
        for i in range(0, COUNT, 3):
            start = 12*rng.integers(0, 11)
            grid[i, :, start:start+24] += 1.1*noise(rng, (4, 24))
    spectrum = np.zeros((COUNT, 4, 512), dtype='<c8')
    spectrum[:, :, BINS % 512] = grid
    s = np.fft.ifft(spectrum, norm="ortho")
    packet = np.concatenate([np.concatenate((v[:, -cp:], v), axis=1)
                             for v, cp in zip(s.transpose(1, 0, 2), CP)], axis=1)
    packet *= np.exp((2j*np.pi/7.68e6)*cfo[:, None]*np.arange(packet.shape[1]))
    # 64 input samples of guard before the burst. The 96 extra ADC samples
    # account for the receiver's symmetric, streaming FIR window.
    prefix = np.zeros((COUNT, 3072), dtype='<c8')
    prefix[:, 64:64+packet.shape[1]] = packet
    adc = noise(rng, (COUNT, 10000))
    adc *= np.sqrt(125/96)*sigma[:, None]
    adc[:, :4000] += resample_poly(prefix, 125, 96, axis=1)
    return np.pad(adc.ravel(), 48), np.packbits(bits, axis=1)
