# Paired receiver comparison

All results use synthetic IQ from one simulated transmitter. The CPU runs the complete receiver. Each study uses its own test cohort. Compare methods within a study. Each policy handles 419,904 scheduled arrivals on the host and 209,952 with modeled costs. The 34,992 payloads recur across SNRs, loads and rounds.

## What the model contributes

| Paced comparison | Net on time | From retries | First-pass timing | 95% interval per run | Criterion |
|---|---:|---:|---:|---:|---|
| Base MLP vs. quadratic | +336 | +70 | +266 | +3.11 to +16.69 | Passed |
| Online MLP vs. quadratic | −321 | −59 | −262 | −12.67 to −5.50 | Failed |
| Expanded MLP vs. quadratic, static | −22 | −62 | +40 | −2.44 to +1.20 | Failed |
| Expanded MLP vs. quadratic, reserve | +1 | +20 | −19 | −1.36 to +1.39 | Failed |
| Expanded MLP vs. table, reserve | +380 | +349 | +31 | +7.67 to +13.56 | Passed |
| Reserve vs. static, expanded MLP | +259 | +268 | −9 | +4.81 to +9.61 | Passed |
| Reserve vs. static, quadratic | +236 | +186 | +50 | +4.42 to +8.75 | Passed |

The reserve MLP beat the lookup table. Its differences from the quadratic model were +15, −33 and +19 packets across batches. Normal load gave +8 and blocked load gave −7. The two rounds gave +9 and −8. The experiment provides no stable MLP advantage over the quadratic model.

The reserve policy raised delivery for both models. Its MLP used 12,183 retries against 9,222 with a static threshold. The quadratic model used 12,314 against 8,352. The same budget limits allowed different spending. The MLP's additional improvement over the quadratic improvement was 23 packets, with a paired interval of −1.56 to +2.86 packets per run.

The base comparison included a 69.33 ms latency peak in a quadratic replay. First-pass timing accounts for 266 of the 336 additional on-time deliveries. In the fixed-cost comparison the original MLP gained 35 packets over the quadratic model. The reserve MLP gained 10, with an interval of −0.61 to +1.72 per run.

## Reserve experiment

| Scorer | On time | CRC BLER | Mean µs | P95 µs | P99 µs | Late correct |
|---|---:|---:|---:|---:|---:|---:|
| MLP ensemble | 329,753 | 20.8551% | 446.63 | 711.17 | 912.50 | 2,293 |
| Quadratic | 329,752 | 20.8599% | 446.18 | 711.00 | 911.42 | 2,274 |
| Lookup table | 329,373 | 20.9383% | 447.76 | 711.17 | 913.38 | 2,324 |

Each scorer trained on 90,707 failed first passes, including 2,727 successful repairs. A separate split had 14,777 failures and 422 repairs. The MLP averaged three ReLU networks. The strongest calibration settings used ridge 2 and a shared table. The 2 µs accounting charge is a scheduling convention. Mean measured scoring times were 1.02, 0.65 and 0.48 µs respectively.

Two distinct 3 dB payloads passed CRC with wrong bytes on the first attempt. They appeared eight times per host arm and four times per fixed-cost arm. The first audit stopped on these errors. The corrected audit checked the bytes against the dense reference, recorded the misses and excluded them from delivery. It used the same sealed jobs. BLER counts CRC failures among 419,552 valid host decisions per arm. Delivery also requires matching payloads and completion strictly before 1 ms.

## Evidence

The [metrics](evidence/metrics.csv), [paired differences](evidence/contrasts.csv) and [fingerprints](evidence/evidence.json) contain aggregate results and hashes. Intervals use 20,000 stratified resamples of complete trajectories. One run has 11,664 arrivals. Repeated measurements share payloads. The [gate](reproduction.md) also requires positive totals for every batch, load and round. See [earlier measurements](results.md) and the [online controller](../studies/online_budget/RESULTS.md).
