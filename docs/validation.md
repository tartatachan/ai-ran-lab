# Paired delivery results

The MLP ensemble beat the lookup table in both CPU measurements. It finished one packet ahead of the quadratic model in the first measurement and 16 ahead in the second. The quadratic comparison failed the stability criterion both times.

## What changed delivery

Each number is the first method's on-time deliveries minus the second method's. Each host measurement covers 419,904 arrivals per policy. Fixed service covers 209,952. Two independent builds regenerated the same 73 IQ files, training outputs and fixed-cost results. Both builds ran on the same Mac CPU with synthetic IQ and no radio hardware. Their repeated measurements share payloads.

| Comparison | Build A | Build B | Fixed service | Host criterion passed |
|---|---:|---:|---:|---|
| Base MLP vs. quadratic | +336 | +131 | +35 | Both |
| Base MLP vs. table | +184 | +185 | +96 | Both |
| Online MLP vs. quadratic | −321 | −137 | −28 | Neither |
| Expanded MLP vs. quadratic, static | −22 | +98 | −31 | Neither |
| Expanded MLP vs. quadratic, reserve | +1 | +16 | +10 | Neither |
| Expanded MLP vs. table, reserve | +380 | +346 | +174 | Both |
| Reserve vs. static, same MLP | +259 | +267 | +134 | Both |
| Reserve vs. static, same quadratic | +236 | +349 | +93 | Both |

Each study has a different test cohort. The base and online studies use a single MLP. The reserve study expands the training split and uses three MLPs with averaged logits. Its static and reserve arms use the same fitted models. Comparisons across different cohorts cannot isolate the effect of changing a model.

## MLP versus quadratic with reserve control

| Measurement | Only MLP delivered | Only quadratic delivered | Net | From retries | First-pass timing | Net by batch | 95% interval per run |
|---|---:|---:|---:|---:|---:|---|---|
| Build A | 131 | 130 | +1 | +20 | −19 | +15, −33, +19 | −1.36 to +1.39 |
| Build B | 136 | 120 | +16 | +19 | −3 | +15, −21, +22 | −0.75 to +1.67 |
| Fixed service | 59 | 49 | +10 | +10 | 0 | +6, −8, +12 | −0.61 to +1.72 |

A run has 11,664 arrivals. The [criterion](reproduction.md) requires positive totals in every batch, both loads and both rounds, with a positive lower endpoint from 20,000 paired whole-trajectory resamples. These intervals condition on the measured host runs. In both measurements the MLP lost ground at 5 dB and gained at 7 dB. Those slices are exploratory.

The reserve policy improved delivery for both scorers relative to their static cutoffs. In the second measurement the MLP used 12,184 retries against 9,222 with a static threshold. The quadratic model used 12,314 against 8,341. The two models shared all credit rules. Changes in retry count and first-pass timing both affect delivery.

## Complete receiver on the second build

| Reserve scorer | On time | Retries | CRC BLER | Mean µs | P95 µs | P99 µs | Late correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP ensemble | 329,777 | 12,184 | 20.8553% | 446.82 | 711.38 | 917.71 | 2,268 |
| Quadratic | 329,761 | 12,314 | 20.8599% | 446.62 | 711.21 | 917.83 | 2,265 |
| Lookup table | 329,431 | 13,062 | 20.9380% | 446.97 | 711.33 | 918.12 | 2,267 |

All six arms share the same first pass, candidate correction and 26 inputs. Training used 90,707 failures with 2,727 successful repairs. A separate calibration split contained 14,777 failures and 422 repairs. Calibration selected ridge 2 and a shared table. The 2 µs scoring charge is an accounting rule. Mean measured scoring times were 1.24 µs for the MLP, 0.87 µs for the quadratic model and 0.73 µs for the table. MLP scoring reached 2.83 µs at P99.

Two distinct 3 dB payloads passed CRC with incorrect bytes on the first attempt. Repeated conditions produced eight such events per host arm and four per fixed-cost arm. Build A initially stopped at the payload audit. A corrected audit checked each payload against an independent dense replay, recorded the misses and excluded them from delivery. Build B ran the corrected audit end to end from commit `0f64739`. BLER counts CRC failures among 419,552 valid host decisions per arm. Delivery also requires matching bytes and completion before 1 ms from scheduled arrival.

## Timing and reproducibility

The base MLP's retry contributions were +70 and +71 against the quadratic model. First-pass timing contributed +266 and +60. A quadratic run in the first measurement reached 69.33 ms. All peaks and timeouts count toward the reported metrics.

| Build | Measurements | Paired gains and losses | Fingerprints |
|---|---|---|---|
| A | [Metrics](evidence/metrics.csv) | [Contrasts](evidence/contrasts.csv) | [Evidence](evidence/evidence.json) |
| B | [Metrics](repeat/metrics.csv) | [Contrasts](repeat/contrasts.csv) | [Evidence](repeat/evidence.json) |

Use `python3 tools/results.py docs/repeat --compare docs/evidence` to verify both sets. See the [reserve algorithm](../studies/reserve/README.md), [earlier measurements](results.md) and [online control study](../studies/online_budget/RESULTS.md).
