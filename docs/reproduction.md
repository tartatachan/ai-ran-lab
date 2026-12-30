# Reproduce the MLP delivery comparison

The receiver gets one chance to repair a failed first decode. A shared model proposes a correction. The lookup table, quadratic model and MLP decide which proposals deserve a second decode. The primary comparison is MLP minus quadratic. The lookup table is the second baseline. This single-user CPU experiment uses synthetic IQ and local retries. There is no over-the-air retransmission.

## Run from a clean checkout

Use an idle Apple Silicon Mac with the C/C++ build tools, CPython 3.11 and uv. The [lock](../locks/macos-arm64-cp311.txt) covers this platform. The alternate native build needs OpenSSL headers and libcrypto. Other platforms and numerical libraries may produce different inputs or decisions.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --require-hashes --only-binary :all: -r locks/macos-arm64-cp311.txt
make test-replication
make reproduce
cat build/reproduction/report/report.md
```

Reserve 40 GB of disk space for a full run. The ADC files alone occupy 34.53 GB. The paced section takes at least 21 minutes, in addition to synthesis, training, fixed-cost replay and scoring. Set `JOBS=1` for a single waveform generator on a memory-constrained machine. All replays run sequentially. Avoid concurrent builds, sleep or power-mode changes during measurement.

| Command | Purpose | Output directory |
| --- | --- | --- |
| `make reproduce` | Full training, both clocks and the paced comparison | `build/reproduction` |
| `make reproduce-fixed REPRO_ROOT=build/fixed` | Full training and fixed costs only | `build/fixed` |
| `make reproduce-smoke` | Integration test with nine trajectories per input, smaller phase training and six jobs per clock | `build/reproduction-smoke` |

The smoke run needs about 10 GB. It evaluates one test batch at 5 dB and produces no statistical verdict. For a much smaller receiver example, use `make replay`.

Each new run requires an unused directory. Set `REPRO_ROOT=build/run2` or `SMOKE_ROOT=build/smoke2` for another run. To rescore completed jobs, keep the binary, sources and environment unchanged and use `make score-reproduction REPRO_ROOT=build/reproduction`. It writes a new report directory without replacing earlier results.

## What stays fixed

[The waveform generator](../python/replication/channel.py) sends 256-bit blocks at 1 ms intervals. Each 324-packet trajectory crosses four Doppler profiles and three interference modes in random order, with 27 packets per combination. The Doppler center and spread pairs in Hz are (12, 20), (180, 140), (360, 55) and (0, 360). Interference is absent, band-limited or hopping. Clock offsets of 0, 8 and 32 ppm pair with absolute carrier offsets of 0, 1,200 and 4,800 Hz.

The [C++ receiver](../src/runtime/receiver.cpp) reads 10 MS/s samples, resamples to 7.68 MS/s and processes 2,324 samples per grant. The planned release is 307.5 µs after arrival. The rank-12 [LMMSE prior](../python/replication/prior.py) uses 4,096 TDL-C draws at a design SNR of 5 dB. The three arms share synchronization, equalization, soft demapping, LDPC, CRC, the phase gate and the proposal network.

| Stage | Independent input | Result |
| --- | --- | --- |
| [Phase gate](../python/replication/phase.py) | 40 training and 8 validation trajectories of 1,200 packets | A temporal convolution selects phase prediction |
| [Proposal](../python/replication/propose.py) | Two training batches and one calibration batch at 5 dB | A 16 → 12 → 3 network scores candidate corrections |
| [Retry admission](../python/replication/learn.py) | 19 training and 6 calibration seed/SNR pairs | Three separately fitted selectors and cutoffs |
| [Held-out replay](../python/replication/plan.json) | Seeds 671001, 672001, 673001 at 3, 5, 7 dB | Each seed contributes 36 trajectories of 324 packets |

[The split](../python/replication/bank.py) keeps entire trajectories together across SNRs. The full reference has 47,169 failed first passes and 1,374 successful repairs for training, then 14,777 failures and 422 repairs for cutoff selection. A repair label requires a valid CRC and exact agreement with the transmitted bytes. The test set contains 34,992 distinct payloads. Different SNRs, loads and rounds reuse them.

[All selectors](../python/fit.py) receive 26 measurements, including soft-bit statistics, decoder feedback and the proposed correction. The table searches 325 feature pairs with three trajectory folds and 8 × 8 quantile bins. The quadratic logistic model fits 26 linear and 351 quadratic terms at three regularization strengths. The MLP tests 24 tanh units with one or four outputs at epochs 12, 24 and 40. Training scores supply candidate cutoffs. Calibration maximizes recovered packets under the budget, breaking ties in favor of fewer retries. The original choices were a common table, ridge 20 and a single-output MLP at epoch 40.

## What counts as a gain

- A delivery must pass CRC, match the original bytes and finish strictly before 1 ms from scheduled arrival. Latency covers all arrivals. BLER uses CRC failures among valid decisions. Missing captures stay in the delivery denominator.
- Each trajectory starts with 350 µs of credit, accrues 4 µs per packet and keeps 155 µs in reserve. The [budget](../python/replication/budget.json) charges 2 µs per failed first pass and 110 µs per retry. A retry needs 160 µs of slack. Each trajectory permits at most 12 retries. Actual CPU use and retry counts may differ.
- The [run order](../python/replication/order.py) rotates the three selectors across batches, then reverses the entire first round. Each policy processes 419,904 arrivals. The blocked load injects 200, 350 and 1,350 µs waits at fixed positions in each 81-packet cycle. Timing includes waiting and arrival jitter. IQ is already resident in memory.
- Fixed costs model 390 µs for a first-pass success and 485 µs for failure plus the same decision and retry charges. Waiting carries forward within a trajectory using the original 1,338 µs recurrence. One round covers 209,952 arrivals per policy. This diagnostic isolates selection from host jitter. It makes no real-time claim.
- The [paired analysis](../python/replication/stats.py) resamples complete trajectories within each batch and nine timing strata 20,000 times. Each trajectory retains its SNR, load and round repeats. Intervals are in packets per run of 11,664 arrivals. Subgroups are descriptive.
- A baseline passes the [original criterion](../python/replication/check.py) only if the overall 95% lower bound is positive and the net is strictly positive for each batch, each load total and each round total. A successful program exit means measurement and validation completed. The report records pass or fail separately for each comparison.

## Audit the result

Read `report/report.md` and `report/verification.json` first. The latter checks [historical fingerprints](../python/replication/reference.json) after scoring. It compares the nine test inputs and labels, the grant, five fitted parameter files, 54 fixed-cost jobs and the paired trajectory deltas. Investigate mismatches before attributing a change to timing. Timing-dependent counts are always measured anew.

| Output | What to check |
| --- | --- |
| `freeze.json`, `models/calibration.json` | Input, implementation and model hashes, software versions, cutoff trials and selected recipes |
| `host/`, `fixed/` | Job order, raw receiver events, timestamps and hashes |
| `report/summary.csv`, `report/pairs.csv` | Net wins and losses, first-pass timing, recovered packets, BLER, throughput and latency tails |
| `report/host_jobs.csv`, `report/fixed_jobs.csv` | Individual runs, measured CPU costs and budget charges |
| `report/opportunities.csv`, `report/matched.csv` | Which candidates each policy chose and how the two clocks differed |
| `report/sensitivity.csv` | All 262,144 ways to keep one round per batch, SNR and load combination |

After replay, an [independent audit](../python/replication/audit.py) checks the ledger and compares the windowed path with dense 512-sample reads that attempt every candidate. It verifies the primary decisions, LLR digests, features, chosen corrections and actual outcomes. Invalid records stop scoring. Keep the output directory and failure logs for diagnosis.

To recheck the complete aggregate tables without raw IQ or trained weights, run the following command from the checkout.

```sh
.venv/bin/python python/replication/check.py --dir build/reproduction/report --bootstrap
```

Add `--require Quad` or `--require Table` to request a nonzero exit status when that host comparison fails. The [original results](results.md) describe the reference workload. The experiment compares calibrated selectors in a shared receiver. It cannot establish universal superiority of an MLP, a radio-hardware gain or a MAC scheduling gain.
