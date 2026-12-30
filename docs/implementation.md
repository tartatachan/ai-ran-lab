# Receiver and policy guide

This page covers the compact `make replay` and `make cross-layer` examples. The [full delivery study](reproduction.md) uses a separate channel prior, learned proposal, calibration procedure and timing protocol.

## From samples to a transport block

[waveform.py](../python/waveform.py) builds a fixed SISO grant with Sionna. It has 12 resource blocks, 15 kHz spacing, one Type 1 DM-RS symbol and three QPSK data symbols. One payload contains 256 bits. Sionna supplies the transmitter, pilot sequence, LDPC graph and signed bit permutation. The receiver sees samples and grant parameters. Only the evaluator compares decoded bytes with the 32 transmitted bytes.

| Stage | Input and output | Source |
| --- | --- | --- |
| Stream adapter | 3,240,096 complex samples at 10 MS/s, including 96 FIR context samples, to 324 windows at 7.68 MS/s | [Receiver](../src/runtime/receiver.cpp), [FIR window](../include/airan/s8b3.hpp) |
| Synchronization | Timing and carrier estimates, guard-band noise estimate and a 512-point FFT for each symbol | [Synchronizer](../src/phy/s8b3_sync.cpp) |
| Channel estimation | 72 complex pilot observations to 144 channel estimates per data symbol | [Conventional](../src/phy/s8c_gate.cpp), [neural](../src/phy/s7_network.hpp) |
| Equalization and demapping | 432 QPSK symbols to 864 signed log-likelihood ratios (LLRs) | [Front end](../src/phy/s8c_front.cpp) |
| LDPC and CRC | Layered normalized min-sum with early stopping, belief propagation fallback and CRC16 | [Decoder](../src/phy/s6b_stage.cpp), [layout](../include/airan/s6b.hpp) |
| Local recovery | Failed first pass to proposed correction, score, budget check and optional second decode | [Correction](../experiments/loop3/flow.cpp), [phase](../experiments/loop4/restore.cpp), [features](../experiments/loop5/gain.cpp), [budget](../include/airan/admit.hpp) |

The conventional estimator factors the LMMSE filter into two matrices with 12 retained modes. Its design prior uses five taps and 4 dB SNR. The filter costs roughly 12 × (72 + 432) complex multiply-adds per grant. Each LDPC iteration visits 3,844 graph edges. The decoder checks convergence at iterations 1, 2, 4, 6, 8, 12, 16 and 20.

The [CNN and Transformer](../python/models.py) learn corrections to the LS pilot and the midpoint between adjacent pilots. Each of 72 tokens has two real inputs and four real outputs. The CNN uses three width-five convolutions and 1,796 parameters. The Transformer uses one 12-dimensional, three-head encoder with 1,672 trainable parameters and 864 fixed position values. Attention forms three 72 × 72 score matrices. Both replacements use the same conventional variance table. The tests compare native estimates against PyTorch with absolute and relative tolerances of 0.00002.

## Why a packet is retried

The rule proposes a prior-channel correction, a phase change or an LLR rescaling. The [scorer](../python/fit.py) decides whether to run a second decoder on that proposal. Its 26 inputs describe channel and phase history, soft-bit reliability, syndrome and posterior statistics, the candidate action and its effect on the LLRs. The table uses two selected features and 64 cells. The quadratic model includes 351 second-order terms. The MLP uses 24 tanh units and one logit.

Training tries every proposal on separate streams. A successful label requires CRC and an exact payload match. Each model uses the 88th percentile of its own calibration scores as its cutoff. In evaluation a failed packet costs 2 µs to score and an accepted retry costs 110 µs. The ledger starts at 350 µs, earns 4 µs per slot and holds 155 µs in reserve. A retry needs 160 µs of remaining time. The limit is 12 per stream. These are modeled charges. The receiver replay runs without pacing and does not report wall-clock deadlines.

## How the MAC shares a grant

[cross_layer.py](../python/cross_layer.py) generates three independent channel observations for each payload. One represents immediate transmission, one represents any delayed first grant and one represents a repeat. Each observation starts with reset receiver history. The C++ [soft buffer](../experiments/layer3c/mac.hpp) combines the first and repeated RV0 LLRs and runs LDPC again. These outcomes are prepared offline so both schedulers see the same choices.

The [three heads](../python/heads.py) estimate local recovery, recovery after combining, and the fraction of the next three new payloads that a delay would lose. They use 16 inputs, including prior feedback, the two local scores and the modeled retry cost. Each head offers a table and a 12-unit MLP. Only training uses future loss labels. The [joint decision](../experiments/layer3c/joint.hpp) compares the value of local compute and a grant, including the opportunity cost of displacing a new packet.

The [scheduler](../src/runtime/cross.hpp) consumes only the selected outcome. It simulates 1 ms slots, 400 µs first-pass service plus scheduled stalls, a four-slot packet lifetime and at most one repeat. A request can expire or miss a cutoff. The run stops at slot 324 without draining the queue. The final count includes each correctly delivered payload once. It is a finite-slot count and has no 1 ms on-time guarantee.

## Reproduction

The [receiver driver](../python/experiment.py) uses seeds 101–106 for training, 201 for cutoff calibration, 301 for testing and 401 for the clean check. It draws per-packet SNR from 1–8 dB, carrier offset from ±250 Hz and phase drift from ±0.23 radians per symbol. Every third packet has interference across two adjacent resource blocks. Model seeds are 732 for the MLP and 733 for the estimators. The MAC example uses payload seeds 601–603 for fitting and 801 for testing, with channel seeds 10 times the payload seed plus 0, 1 or 2.

The [reference output](../examples/replay.expected) was produced with CPython 3.11.15 and Apple Clang 21 on macOS arm64. A clean run must recover 324 of 324 payloads. Small numerical differences can change noisy decisions at thresholds. The Python tests check the budget, branch outcomes and score agreement directly.

The [Python adapter](../python/native.py) rejects incompatible shapes, dtypes and noncontiguous buffers. A negative native status invalidates the call. Replays allocate fresh state. Sionna adapter checks fail if its internal grant layout changes. The synthetic channel, fixed grant and two possible first-grant observations limit transfer to other waveforms and continuously evolving channels.
