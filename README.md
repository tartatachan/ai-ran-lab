# AI-RAN Lab

AI-RAN Lab runs a single-user 5G NR uplink receiver on a CPU. It tests when a second decoding attempt can save a failed packet before its 1 ms deadline.

The C++ receiver processes synthetic IQ, estimates the channel, equalizes the signal and runs LDPC decoding. On a failed CRC, a shared network proposes a correction. A second model estimates whether a retry will work. The receiver checks both remaining time and processing credit before it retries.

![CPU receiver and local recovery](docs/receiver.svg)

## Run a small example

With Make and C11 and C++17 compilers, run the native examples and tests without a radio or GPU.

```sh
make demo
make test
sh studies/reserve/local.sh example
```

For the receiver examples and benchmark, use CPython 3.11 on an Apple Silicon Mac. Install the locked dependencies and verify their notices.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --require-hashes --only-binary :all: -r locks/macos-arm64-cp311.txt
.venv/bin/python tools/check_notices.py
make test-replay
make replay
make cross-layer
```

The clean channel should recover all 324 payloads. The noisy example compares conventional, CNN and Transformer channel estimates on the same samples. A separate MAC simulation weighs local repair, HARQ and new traffic. See the [expected output](examples/replay.expected) and [receiver guide](docs/implementation.md).

## Reproduce the delivery experiment

Start in a fresh checkout after installation. Allow 90 GB of free disk space and several hours on an idle host. The command generates all IQ, trains the models, runs every policy in forward and reverse order and checks each decision against the transmitted bytes.

```sh
sh studies/reproduce.sh
```

| Experiment | What it tests | Results |
|---|---|---|
| [Base](docs/reproduction.md) | A lookup table, quadratic model and one MLP use a fixed cutoff per model. | `build/reproduction/report/` |
| [Reserve](studies/reserve/README.md) | All three scorers train on more data. Each uses a fixed cutoff and a shared estimate of the value of saving a retry. The neural scorer averages three MLPs. | `build/reserve-study/tables/` |
| [Online](studies/online_budget/README.md) | The original MLP and quadratic model use observed failure rates to adjust their cutoffs. | `build/online-study/tables/` |

For a smaller check, run `make reproduce-smoke`. For a single full comparison, pass `base`, `reserve` or `online` to the script. Run `base` first. The [Mac timing diagnostics](studies/mac_timing/README.md) separately test thread placement and wake-up delays.

## Read the results

Each full comparison replays 34,992 distinct payloads under three SNRs and two CPU loads. Two rounds produce 419,904 scheduled arrivals per policy. A delivery counts only when the CRC passes, the bytes match and the receiver finishes before the deadline. The fixed-cost replay isolates packet selection. The paced replay also measures queueing, CPU work and late completions.

With the same reserve policy, the MLP ensemble delivered 380 and 346 more packets on time than the lookup table across two builds. Its margins over the quadratic model were 1 and 16 packets. Neither quadratic comparison met the stability criterion. Changing the MLP's budget policy alone added 259 and 267 on-time deliveries.

Verify both sets of bundled results with `python3 tools/results.py docs/repeat --compare docs/evidence`. After a full run, compare your regenerated IQ, model hashes and fixed-cost outcomes with the reference.

```sh
.venv/bin/python tools/results.py build/verified --from-build build --compare docs/evidence
```

See the [paired results](docs/validation.md), [earlier measurements](docs/results.md) and [online control results](studies/online_budget/RESULTS.md). The comparisons cover local retries. Neural channel estimation and simulated HARQ run in separate experiments.

## Deployment

The current benchmark runs on the host CPU. The next tests will measure GPU transfer and inference costs, then evaluate timing and carrier correction on the X310 FPGA.

![CPU replay and planned GPU and X310 tests](docs/deployment.svg)

## License

AI-RAN Lab is licensed under the [Apache License, Version 2.0](LICENSE) (`Apache-2.0`). See [Sources and licensing](THIRD_PARTY.md) for third-party licenses and notices.
