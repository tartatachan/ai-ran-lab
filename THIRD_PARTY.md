# Sources and licensing

AI-RAN Lab maintains this local 0.4 review candidate. The project license and public release are pending approval. The notices for dependencies apply to those components.

## Project code

| Component | Source | Integration |
|---|---|---|
| Pilot interpolation, resampling and timing | M1 and S8, starting at `551132e` | In-memory samples and grant windows |
| Conventional receiver and LDPC | S4 through S6-B, `9668ae4` | Portable CPU code with an optional Arm NEON path |
| CNN and Transformer | Joint estimation and S7, `9668ae4` | Seeded training, export and C++ parity tests |
| Correction, local retry, MAC and HARQ | Loop 1–5 and 3A–3E, `9668ae4` | Receiver bridge, decision kernels and single-user scheduling examples |
| Asynchronous policy examples | A1–A4, `9668ae4` | Test parameters, fallback and deadline checks |
| Paired CPU comparison | Short-grant study, `04d7f79` | Waveform generator, shared model training, both clocks, replay audit and bootstrap |
| Host pacing | Lab timing study, 0.4 | Isolated Mac build, reference source hashes and locally generated IQ |
| Online control | Lab online budget study, `dd7cf6a` | Calibrated admission fractions and aggregate CPU results |
| Reserve control | Lab 0.4 | Additional training split, ReLU ensemble, calibration, common price table and six paired arms |
| Figures, tests and results | Lab 0.4 and the historical studies linked above | Editable SVGs, synthetic fixtures and aggregate simulation results |

Each study records hashes for the measured implementation, inputs and fitted parameters. The C++ study builds create isolated copies of the reference receiver under `build/`. The locally generated payloads, model weights and raw measurements stay outside version control. No vendor radio project, radio configuration, FPGA IP or third-party library binary is bundled.

## Dependencies

The host provides Make, a C11 and C++17 toolchain, the standard libraries and thread and clock APIs. The main reproduction uses Apple Accelerate and CommonCrypto on macOS. The pacing diagnostics additionally use Mach timers and pthread QoS. The alternate native build uses a portable FFT and system OpenSSL libcrypto for SHA-256.

The [wheel lock](locks/macos-arm64-cp311.txt) pins versions and distribution hashes for CPython 3.11 on macOS arm64. NumPy, SciPy and PyTorch provide numerical operations and training. Sionna no-RT generates the transmitter, prior, parity graph and bit mapping at runtime. The [inventory](locks/m1-licenses.json) records project URLs, declared or primary license names, primary notices and file counts. The [notice hashes](locks/notices.sha256) also cover nested distribution metadata and recognized license, notice and author files elsewhere in the wheels.

After the locked install, run `.venv/bin/python tools/check_notices.py`. The check matches package names, versions, metadata expressions when present and SHA-256 digests of notice files. A dependency update needs a fresh inventory review.
