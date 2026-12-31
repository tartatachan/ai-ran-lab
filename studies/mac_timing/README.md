# Host pacing diagnostics

These experiments keep the decoder and IQ fixed while varying the thread and its waiting policy. They require an Apple Silicon Mac and the completed base run in `build/reproduction`. The optional pacing profiles stay outside the delivery comparison.

```sh
sh studies/mac_timing/reproduce.sh smoke
```

The smoke check compiles both variants, runs the tests and verifies 324 scheduled arrivals per profile. For the full diagnostic, run `sh studies/mac_timing/reproduce.sh full` once in a fresh working tree after the base run. It uses six existing conditions for selection, three dedicated cohorts for evaluation and a separate short-sleep control. Results go to `build/mac-timing/tables`. Allow 15 GB for this diagnostic. The selection depends on the host.

The [adaptive wait](protocol.md) changes its wake-up margin after an overshoot. The [bounded wait](bounded/protocol.md) also limits the requested sleep and suspends sleeping after a near-deadline packet. The build adapts a copy of the reference receiver under `build/`. It preserves all scheduled arrivals and validates the same code and IQ hashes.

The historical main-thread control used 991.00 µs of process CPU per packet. A dedicated worker used 990.65 µs. A long sleep on the worker reduced that to 588.89 µs, while unforced timeouts increased from 46 on the main thread to 916. A separate short-sleep comparison recorded 300 unforced timeouts against 220 with no sleep. The main delivery experiments retain the original clock and wait policy.
