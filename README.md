# AI-RAN Lab

AI-RAN Lab is a CPU testbed for a single-user 5G NR uplink receiver. When a short packet fails its first decode, should the receiver spend more CPU time on it, request a retransmission, or leave the next grant for new data?

The receiver uses learning in two places. A CNN or Transformer can estimate the channel from pilots. A separate policy uses channel quality, soft bits and decoder feedback to decide whether a second decode is worth its cost. Both experiments keep a conventional receiver available for comparison.

![Uplink receiver architecture](docs/receiver.svg)

## Run the receiver

The native build needs Make, a C11 compiler and a C++17 compiler. Run `make demo` for three small component examples or `make test` for the native receiver and policy checks. Neither command needs Python or radio hardware.

Use Python 3.11 and uv for the receiver experiments. The dependency lock targets macOS on Apple Silicon.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --require-hashes --only-binary :all: -r locks/macos-arm64-cp311.txt
make replay
make cross-layer
make test-replay
```

Each run generates its own synthetic IQ and trains small models in memory. It needs no downloaded dataset, pretrained checkpoint, GPU or USRP.

## Reproduce the delivery benchmark

Which failed packets are worth a second decode? This experiment compares a learned lookup table, a quadratic logistic model and a 26 → 24 → 1 MLP. Each policy sees the same candidate correction, the same 26 features and the same budget. The C++ receiver runs from synthetic IQ through synchronization, channel estimation, LDPC, CRC and the optional retry.

After installing the dependencies above, run the full study on an idle host with at least 40 GB of free disk space.

```sh
make test-replication
make reproduce
cat build/reproduction/report/report.md
```

The command generates the waveforms, trains the shared networks and all three selectors, calibrates their cutoffs, then seals them before the test. It runs 108 paced CPU replays and 54 fixed-cost replays. The paced section alone takes at least 21 minutes. The [reproduction guide](docs/reproduction.md) explains the data split, the reference checks and how to interpret a failed comparison.

For a shorter integration check, run `make reproduce-smoke`. For the full fixed-cost comparison alone, run `make reproduce-fixed REPRO_ROOT=build/fixed`. Only the full paced study can test local deadline gains.

## What to look for

**Receiver replay.** `make replay` sends 324 known payloads through a clean channel and verifies every bit. It then runs six paths on the same noisy IQ. The first three compare channel estimators without local retries. The last three keep the conventional front end fixed and compare a lookup table, a quadratic model and an MLP under one retry budget.

Read the `exact` column first. It counts payloads that pass CRC and match the transmitted bits. The `rescued` column counts the subset recovered by a local retry. A retry spends CPU time without taking another radio slot.

**Cross-layer replay.** `make cross-layer` simulates one user over 324 slots. It compares traffic with occasional gaps to a full arrival stream. The scheduler estimates the chances of local recovery and HARQ recovery, then weighs them against the cost of delaying new packets. A request only consumes a grant if feedback arrives before the scheduling cutoff.

See the [reference output](examples/replay.expected) and [implementation guide](docs/implementation.md) for the seeds, model shapes, budgets and source files. Run `make policies` for the nine standalone decision examples, including asynchronous timeout and fallback handling.

## Results and deployment

In the [original CPU simulation and the rebuild](docs/results.md), the MLP delivered 212 and 205 more packets on time than the lookup table across 419,904 arrivals per policy. The margins over the quadratic model were 98 and 72. The second run failed the stability criterion against the quadratic model. With fixed service costs, both runs gave exactly 35 additional deliveries over the quadratic model and 96 over the table in 209,952 arrivals.

The CPU owns the current receive loop. The diagram shows where selected work could move after profiling transfer costs and validating numerical agreement. GPU kernels and X310 FPGA images are outside this preview.

![Proposed CPU, GPU and USRP X310 deployment](docs/deployment.svg)

[Sources and licensing](THIRD_PARTY.md)
