# Full receiver · CPU simulation

Single user · Synthetic IQ · 3 batches · 108 trajectories · 34,992 distinct payloads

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

| Baseline | Net packets | Retry gain | First-pass timing | Per 10k | Per run | Paired 95% CI per run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quadratic | +98 | +70 | +28 | +2.33 | +2.72 | [+0.92, +4.50] |
| Lookup table | +212 | +192 | +20 | +5.05 | +5.89 | [+3.47, +8.31] |

| MLP vs. quadratic | Result |
| --- | --- |
| Net packets by batch | +42, +21, +35 |
| Wins / ties / losses across 72 conditions | 38 / 18 / 16 |
| Interval method | 20,000 stratified trajectory bootstrap samples |
