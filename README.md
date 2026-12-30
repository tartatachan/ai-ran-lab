# AI-RAN Lab

AI-RAN Lab is a CPU testbed for a single-user 5G NR uplink receiver. When a short packet fails its first decode, should the receiver spend more CPU time on it, request a retransmission, or leave the next grant for new data?

The receiver uses learning in two places. A CNN or Transformer can estimate the channel from pilots. A separate policy uses channel quality, soft bits and decoder feedback to decide whether a second decode is worth its cost. Both experiments keep a conventional receiver available for comparison.

![Uplink receiver architecture](docs/receiver.svg)

## Run the receiver

The native build needs Make, a C11 compiler and a C++17 compiler. Run `make demo` for three small component examples or `make test` for the native receiver and policy checks. Neither command needs Python or radio hardware.

For the complete replay, use Python 3.11 and uv. The dependency lock was tested on Apple Silicon.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --require-hashes --only-binary :all: -r locks/macos-arm64-cp311.txt
make replay
make cross-layer
make test-replay
```

Each run generates its own synthetic IQ and trains small models in memory. It needs no downloaded dataset, pretrained checkpoint, GPU or USRP.

## What to look for

**Receiver replay.** `make replay` sends 324 known payloads through a clean channel and verifies every bit. It then runs six paths on the same noisy IQ. The first three compare channel estimators without local retries. The last three keep the conventional front end fixed and compare a lookup table, a quadratic model and an MLP under one retry budget.

Read the `exact` column first. It counts payloads that pass CRC and match the transmitted bits. The `rescued` column counts the subset recovered by a local retry. A retry spends CPU time without taking another radio slot.

**Cross-layer replay.** `make cross-layer` simulates one user over 324 slots. It compares traffic with occasional gaps to a full arrival stream. The scheduler estimates the chances of local recovery and HARQ recovery, then weighs them against the cost of delaying new packets. A request only consumes a grant if feedback arrives before the scheduling cutoff.

See the [reference output](examples/replay.expected) and [implementation guide](docs/implementation.md) for the seeds, model shapes, budgets and source files. Run `make policies` for the nine standalone decision examples, including asynchronous timeout and fallback handling.

## Results and deployment

In an [earlier CPU simulation](docs/results.md), the MLP delivered 98 more packets on time than the quadratic model across 419,904 replayed arrivals. The result varied by condition. The compact examples here check decoding and scheduling with fresh models and modeled costs. They do not reproduce that timed benchmark.

The CPU owns the current receive loop. The diagram shows where selected work could move after profiling transfer costs and validating numerical agreement. GPU kernels and X310 FPGA images are outside this preview.

![Proposed CPU, GPU and USRP X310 deployment](docs/deployment.svg)

[Sources and licensing](THIRD_PARTY.md)
