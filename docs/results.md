# Earlier full-receiver CPU simulation

This timed experiment replayed 34,992 distinct synthetic payloads from one user across three batches and 108 trajectories. Each policy processed 419,904 arrivals including repeated replays. The [compact examples](../examples/replay.expected) use freshly fitted models and a different workload.

| Replay settings | Value |
| --- | --- |
| SNR | 3, 5, 7 dB |
| Doppler × interference × CPU load | 4 × 3 × 2 |
| Arrivals per policy | 36 runs × 11,664 packets |
| On-time delivery | CRC pass, exact payload, latency < 1 ms |
| BLER | CRC failures / 419,608 valid decisions |
| Latency | Scheduled arrival to completion, all 419,904 arrivals |

## Local retry policies

| Policy | On time | Retries | Recovered on time | BLER (%) | Mean (µs) | P95 (µs) | P99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lookup table | 331,019 | 10,933 | 1,628 | 20.567 | 445.699 | 710.750 | 894.916 |
| Quadratic | 331,133 | 9,016 | 1,750 | 20.538 | 445.343 | 710.625 | 890.875 |
| MLP | 331,231 | 8,628 | 1,820 | 20.521 | 445.083 | 710.583 | 893.791 |

## MLP delivery gain

Against the quadratic model, the MLP gained 70 on-time deliveries from retries and 28 from changes in first-pass timing. Its P99 latency was 2.92 µs higher. All three batches showed a positive net count, with losses in 16 of the 72 individual conditions.

| Baseline | Net packets | Retry gain | First-pass timing | Per 10k | Per run | Paired 95% CI per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadratic | +98 | +70 | +28 | +2.33 | +2.72 | [+0.92, +4.50] |
| Lookup table | +212 | +192 | +20 | +5.05 | +5.89 | [+3.47, +8.31] |

| MLP vs. quadratic | Result |
| --- | --- |
| Net packets by batch | +42, +21, +35 |
| Wins / ties / losses across 72 conditions | 38 / 18 / 16 |
| Interval method | 20,000 stratified trajectory bootstrap samples |

## Rebuild from seeds

The [reproduction workflow](reproduction.md) regenerated the IQ and trained the phase gate, correction network and three selectors on an Apple Silicon CPU. All nine held-out IQ files, their labels, the grant parameters and the five model files matched the reference hashes. This repeats the same synthetic trajectories. It measures timing variation on those inputs.

| Policy | On time | Retries | Recovered on time | BLER (%) | Mean (µs) | P95 (µs) | P99 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lookup table | 330,946 | 10,928 | 1,629 | 20.566 | 448.978 | 711.500 | 910.708 |
| Quadratic | 331,079 | 8,998 | 1,747 | 20.538 | 447.865 | 711.417 | 910.833 |
| MLP | 331,151 | 8,617 | 1,817 | 20.522 | 448.315 | 711.333 | 908.208 |

| MLP comparison | Net | Retry gain | First-pass timing | By batch | Paired 95% CI per run | Host criterion |
| --- | ---: | ---: | ---: | --- | --- | --- |
| Quadratic | +72 | +70 | +2 | +10, −5, +67 | [−0.83, +5.03] | Failed |
| Lookup table | +205 | +188 | +17 | +44, +63, +98 | [+2.36, +8.97] | Passed |

The MLP recovered 70 additional packets on time relative to the quadratic model in both paced measurements. The first-pass contribution fell from 28 to 2. One batch lost five deliveries and the confidence interval for the total included zero. The paced advantage over the quadratic model remains uncertain.

## Fixed-cost replay

All 54 jobs and the paired trajectory differences matched the original fixed-cost replay. Each policy saw 209,952 arrivals in one round. First-pass deliveries were identical across policies.

| Policy | On time | Retries | Recovered on time | MLP gain | Paired 95% CI per run |
| --- | ---: | ---: | ---: | ---: | --- |
| Lookup table | 165,556 | 5,468 | 814 | +96 | [+3.11, +7.56] |
| Quadratic | 165,617 | 4,508 | 875 | +35 | [+0.44, +3.50] |
| MLP | 165,652 | 4,314 | 910 | — | — |

These gains measure the choice of retries under a common cost model. The independently calibrated cutoffs are part of each policy. The benchmark cannot isolate network architecture from calibration or predict timing on a different host.
