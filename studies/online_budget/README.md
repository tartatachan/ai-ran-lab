# Online retry control

A failed packet has one candidate correction and a deadline. A frozen MLP or quadratic model scores the correction. A shared controller chooses how selective to be as processing credit and recent demand change.

```mermaid
flowchart TD
    A[First decode fails] --> B[Shared candidate and 26 features]
    B --> C[MLP or quadratic score]
    C --> D[Compare with calibration percentile]
    F[Failures so far] --> G[Estimate remaining demand]
    G --> H[Set admission fraction]
    I[Credit and retry limit] --> H
    H --> D
    D --> J{Eligible with time and credit left?}
    J -->|Yes| K[Retry and debit]
    J -->|No| L[Skip retry]
    K --> M[Next scheduled packet]
    L --> M
```

## Decision rule

The controller tracks the number of arrivals t, observed failures f and committed retries k in the current 324-packet stream. The current failure counts toward f. Each packet earns 4 µs, each failure costs 2 µs, a retry costs 110 µs and 155 µs must remain from an initial 350 µs. The ledger permits at most 12 retries per stream.

1. Estimate the failure rate as (f + 5) / (t + 24). Round the estimated count over the remaining 324 − t arrivals to the nearest integer u, with half ties rounded up.
2. Estimate the total affordable retries as the smaller of 12 and floor((350 + 4 × 324 − 155 − 2 × (f + u)) / 110). Subtract k, then clip to zero to obtain q.
3. Target the highest q / (1 + u) share of scores in the calibration distribution. Round the share to the nearest 1/512 and cap at one. Zero accepts none. One accepts all candidates for the next check.
4. Check the actual ledger and require at least 160 µs before the deadline. Only an executed retry debits 110 µs. No packet waits for a future candidate.

The calibration split provides a separate empirical score distribution for each model in three prefix failure-rate ranges with boundaries at 1/8 and 1/4. Equal scores at the quantile boundary pass. Training weights stay frozen. Only the original baseline uses the stored static cutoff. The new controller sees elapsed slots, observed failure count, the current score and its own ledger. It has no SNR, payload label, future queue or other model's action.

The receiver uses constant work per admission beyond scoring. Two 3 × 513 float32 lookup tables occupy 12,312 bytes. The model-specific tables make the numerical scales comparable. The controller uses the same formula in both arms. A burst or distribution shift can make its estimate inaccurate. The credit and deadline checks remain in force. Both models have equal budget limits and can spend different amounts.

## Read the comparison

Each model processes 419,904 scheduled arrivals on the paced clock, with repetitions and different conditions sharing 34,992 unique synthetic payloads. A valid delivery requires the correct bytes and CRC strictly before 1 ms. BLER covers valid decode decisions. Latency includes all scheduled arrivals. The fixed-cost diagnostic uses 209,952 arrivals per model.

The primary contrast compares the two models under online control. The same-model comparisons isolate the effect of changing the controller. The interaction is the MLP change minus the quadratic change. Compare by trajectory across both rounds and both loads. The confidence interval uses 20,000 stratified paired resamples and reports packets per 11,664 arrivals. The mean gain needs a positive lower bound and a positive total in each batch, load and round.

The prefix diagnostic keeps only the earlier retries up to the smaller observed count on each trajectory. It uses future totals during analysis and cannot establish an online delivery improvement. Host scheduling can also move correct first decodes across the deadline. Host timings and the pass/fail outcome can change between runs.

## Run locally

The C++ example requires a C++17 compiler and Make. For the aggregate checks use Python 3.11. Both work without a radio, a GPU or trained weights.

```sh
s=studies/online_budget
sh "$s/local.sh" example
python3 "$s/aggregate.py" "$s/results"
```

For full reproduction, install the locked environment in the [receiver guide](../../docs/reproduction.md). Reserve about 55 GB for both studies. Reuse an existing full bank or build it once from a fresh checkout using the first command. All paths below start in the repository root.

```sh
make reproduce-fixed
s=studies/online_budget
sh "$s/local.sh" test
sh "$s/local.sh" build
sh "$s/local.sh" smoke
t=build/online-study-01
sh "$s/local.sh" run "$t" --workers 3
sh "$s/local.sh" score "$t" "$t/report"
.venv/bin/python "$s/aggregate.py" "$t/tables" --from-report "$t/report"
.venv/bin/python "$s/decisions.py" "$t/report" "$t/tables/decisions.csv"
```

Set BUDGET_BANK to a full original reproduction directory if it differs from build/reproduction. Choose an unused output directory each time. The full study generates three new cohorts, runs 144 serial paced and 72 fixed-cost replays, then audits every packet. The paced trials alone take at least 28 minutes. Avoid concurrent work during timing. A 324-packet smoke test checks causality and credit without testing statistical stability.

The [reference results](RESULTS.md) include both the original and online controller on the same fresh waveforms. The [aggregate tables](results/summary.csv) contain no individual payloads, captured IQ or trained models.
