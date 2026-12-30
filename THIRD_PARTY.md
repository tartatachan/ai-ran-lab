# Sources and licensing

AI-RAN Lab produced the source, diagrams, synthetic fixtures and simulation summaries in this 0.3 review candidate. A project license has not been selected. The dependency licenses below apply to their respective packages.

| Component | AI-RAN Lab source | Adaptation for this package |
| --- | --- | --- |
| Interpolation, resampling, synchronization | M1 and S8-A through S8-C | Memory input and fixed-grant stream framing |
| Conventional PHY and LDPC | S4 through S6-B | Standalone CPU build with a scalar path and optional Arm NEON |
| CNN and Transformer | Joint channel estimation and S7 transfer | Seeded training, parameter export and native parity checks |
| Local retries | Loop 1–5 and retry admission study | Shared correction rule, regenerated training labels and a fixed budget |
| MAC and HARQ | 3A–3E | Decision kernels, merged slot fields and a paired-observation 3C driver |
| Asynchronous decisions | A1–A4 | Standalone examples with synthetic parameters for timing, forecasts and fallback |
| Diagrams and results | 0.1 preview and earlier CPU window simulation | English SVGs and aggregate counts |
| Integration and tests | 0.2 preview | C++ bridge, Python drivers, seeded examples and regression checks |
| Waveforms and training | S5-D, S8-B, Loop 3 and the local retry study | Seeded synthesis, channel prior, phase gate, proposal and admission calibration |
| Timed receiver | S6-B and grant-window receiver | Host pacing, windowed FIR, dense probes and CPU timing |
| Paired replication | Three-batch window study | Frozen schedule, replay audit, bootstrap, aggregate fingerprints and acceptance tests |

The native targets use the host C and C++ standard libraries, thread and clock APIs, Make and diff. Python replay uses NumPy 2.4.6, SciPy 1.17.1, PyTorch 2.14.1 and Sionna no-RT 2.2.1. The [dependency lock](locks/macos-arm64-cp311.txt) pins versions and distribution hashes. The [notice inventory](locks/m1-licenses.json) records upstream package URLs, license metadata and notice hashes for the tested environment.

Sionna generates the transmitter, channel prior, parity-check graph and bit mapping at runtime. The replication target uses Apple's Accelerate and CommonCrypto on macOS. The alternate build uses a portable FFT and the system OpenSSL libcrypto for SHA-256. The system libraries remain under their platform terms. This package ships no third-party library binaries, raw IQ, trained weights, radio configuration or FPGA IP.
