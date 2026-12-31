# Online retry control on three held-out batches

The MLP delivered 96 fewer packets on time than the quadratic model with online control. All three batches favored the quadratic model. Keep the original selectors as the reference for this workload.

## Paced CPU replay

Each row covers 419,904 arrivals, including 419,740 valid decode decisions. The four treatments share synthetic IQ, candidate corrections, 26 features and budget limits. Host latency includes all arrivals from their scheduled times.

| Control | Scorer | On time | Retries | Rescued on time | BLER | Mean µs | P95 µs | P99 µs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original | Quadratic | 332,875 | 9,340 | 1,874 | 20.1663% | 445.24 | 710.63 | 906.08 |
| Original | MLP | 332,786 | 8,896 | 1,875 | 20.1661% | 446.00 | 710.75 | 909.21 |
| Online | Quadratic | 332,793 | 13,888 | 1,774 | 20.1901% | 445.89 | 710.33 | 905.13 |
| Online | MLP | 332,697 | 13,862 | 1,718 | 20.2035% | 446.16 | 710.79 | 908.00 |

The online difference was −36, −20 and −40 packets by batch, −39 and −57 by load and −53 and −43 by round. The mean difference was −2.67 packets per 11,664 arrivals with a paired 95% interval of [−4.33, −1.06]. These intervals condition on the measured host runs. They do not cover new hardware or training runs.

## Where the difference arose

Of the 96 fewer deliveries, 40 came from initially correct packets missing the deadline and 56 from fewer successful retries. The models chose 12,178 retries in common. The MLP recovered 85 packets in 1,684 exclusive attempts. The quadratic model recovered 141 in 1,710. The total retry-count gap narrowed from 444 to 26, with equal realized counts on 1,170 of 1,296 paired trajectory replays.

Changing the controller also reduced delivery within both models. With the MLP, online control added 6,546 attempts that recovered 163 packets. It omitted 1,580 original attempts that had recovered 320 packets. In 312 of those 320 cases, the online controller had spent more earlier and had insufficient credit or reached the stream limit. Additional attempts can displace more valuable later opportunities.

## Fixed service costs

On 209,952 arrivals per arm, the online MLP delivered 166,422 packets versus 166,450 for the online quadratic model. With the original cutoffs the counts were 166,501 and 166,500. The controller therefore affected retry outcomes even with modeled timing. The observed ordering applies to this controller and workload.

[Paired differences](results/pairs.csv) · [Costs](results/costs.csv) · [Decision audit](results/decisions.csv) · [Reproduction](README.md)
