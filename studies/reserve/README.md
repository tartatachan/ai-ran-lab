# Should this packet get another decode?

A failed first pass can trigger one local correction. Spending the last available credit now can prevent the receiver from repairing a later packet. We estimate that opportunity cost before replay and test whether an MLP uses it better than a quadratic model or a lookup table.

![Admission comparison](../../docs/admission.svg)

## Run

The C++ example needs a C++17 compiler and Make. It checks a score of 0.5, a deadline veto, rejection after the quota is spent, stream reset and independent thread state.

```sh
sh studies/reserve/local.sh example
```

For the measured experiment, install the [locked environment](../../docs/reproduction.md). Start with an unused output directory. Run the first command once if the base bank does not exist. It builds training data and the original comparison. The second command creates its own waveforms, trains new selectors and audits all six arms.

```sh
sh studies/reproduce.sh base
sh studies/reproduce.sh reserve
cat build/reserve-study/models/fit.json
cat build/reserve-study/tables/evidence.json
```

Allow an additional 35 GB for this study. On an existing base bank, run `sh studies/reserve/local.sh build` and `sh studies/reserve/local.sh test` for the native and Python tests. Commands other than the example use the pinned Mac environment.

## What changes

All six arms use the [same front end and correction](../../src/runtime/receiver.cpp). No selector knows the test SNR, future arrivals or the transmitted payload. The training set combines the original 19 training seed/SNR pairs with 18 new pairs. Six separate pairs calibrate the models. The original test cohorts stay excluded. The three new test cohorts use seeds 971001, 972001 and 973001. See the [plan](plan.json).

Each failed packet exposes 26 float32 values. These describe the channel, soft bits, LDPC feedback, proposed action and its effect on the soft bits. The target is a CRC pass with an exact payload match after a single retry. Each model uses the same split, labels and causal credit ledger.

| Scorer | Fit | Work per score |
|---|---|---|
| Lookup table | Three training folds select two features for an 8 × 8 grid, shared or per action. | Two bin searches and one read |
| Quadratic | Logistic regression uses ridge strengths 2, 20, 80 and 250. | 26 linear terms and 351 pair products |
| MLP ensemble | Three seeded 26 → 24 → 12 → 1 ReLU networks train for 32 epochs each. The scorer averages their logits. | 2,772 multiply-accumulates across three members |

The [trainer](fit.py) fits a positive slope and an intercept for each logit on the calibration split. It converts table probabilities to clipped logits first. For each family, the original cutoff search maximizes successful repairs at both fixed loads combined, with fewer retries breaking ties. Both controllers then use the same selected model. Each per-arm record holds 1,024 float32 values. The MLP also reads three sets of 961 parameters, or 11,532 bytes. The reported MLP result applies to this ensemble.

## One price for all three scorers

The static control uses the selected cutoff. The reserve control compares the predicted chance of success to a shared threshold. A [backward sweep](price.py) computes that threshold from the pooled distribution of the three calibrated scores. Each contributes one prediction per calibration failure.

Let `V(t,f,k)` be the expected future number of repairs before zero-based slot `t`, given `f` prior failures and `k` prior retries. At a failure, the expected cost of spending one opportunity is

```text
price = V(t+1,f+1,k) - V(t+1,f+1,k+1)
```

The terminal value is zero after 324 slots or 12 retries. The failure estimate before the slot is `(f+5)/(t+24)`. On a failure, the skip value increases by the average positive part of `score − price` when credit allows. The sweep mixes this result with the no-failure value. It assumes that calibration scores represent future opportunities and ignores future deadline stalls. Either assumption can fail during a burst. The host uses the actual remaining time at execution.

The shared price table has 52,650 rows and 12 columns, totaling 2,527,200 bytes. For M calibration scores the offline cost is proportional to `M log M + 324² × 12 × log M`. The [C++ controller](reserve.hpp) makes one indexed read per eligible failure. A new stream resets the ledger. The replay wrapper rejects a truncated buffer or invalid weights and releases its thread-local binding on return.

Each stream starts with 350 µs and earns 4 µs per slot. A failed pass costs 2 µs and a retry costs 110 µs. The receiver leaves 155 µs in reserve, requires at least 160 µs of remaining time and permits up to 12 retries. The limits are identical. Actual spending and measured CPU times can differ.

## Read the evidence

The primary comparison is reserve MLP minus reserve quadratic. The static comparison and the change within each scorer separate model effects from budget policy effects. The two host rounds run in reverse order, followed by one modeled-cost round. The [audit](../online_budget/review.py) reconstructs all decisions against an independent dense replay. It reports all 419,904 host arrivals per arm, including failures and late packets. The 34,992 distinct payloads recur across SNR, load and repetition.

The original host criterion requires a positive net change for every batch, both loads and both rounds, with a strictly positive lower endpoint of the paired 95% interval. The interval resamples whole trajectories 20,000 times. Inspect the retry contribution, first-pass timing and fixed-cost comparison before attributing a host difference to the scorer. The equal-count prefix is an offline diagnostic that uses the final retry counts.

Use `summary.csv` for BLER, goodput, timeout rate and latency. Use `pairs.csv` for gains, losses and intervals. The other tables record CPU costs, the shared prefix, the interaction between scorer and policy, and sensitivity to replay order. BLER is the fraction of valid blocks that fail CRC. The separate `undetected` column counts CRC passes with an incorrect payload. The evaluator compares these bytes with both the transmitted block and the dense replay. They earn no delivery credit. A failed comparison is a valid result.
