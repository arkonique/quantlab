## Install or upgrade

Download **QuantLab1-1.2.0-setup.zip**, extract it and run `.\install.cmd` on Windows or `sh install.sh` on macOS and Linux. An internet connection is required for initial setup. No preinstalled Python or compiler is required. To keep your existing provider configuration, append `--no-setup` when upgrading.

Open a new terminal and type `quantlab`. Use `paths` to check the calculation engine. For the SDK, install the attached wheel with Python 3.11+ and call `quantlab1.engine()`.

## Changes

- The installer and SDK wheel include C++ acceleration for standard EMA, Wilder RSI and compatible permutation simulations on x86-64 and ARM64 Windows, macOS and glibc Linux.
- The engine checks how the installed pandas build rounds exponential smoothing. Unsupported inputs and missing or incompatible libraries fall back to Python. Set `QUANTLAB1_ENGINE=python` to run entirely on the portable backend.
- Faster walk-forward testing, strategy replay, permutation batches and indicators including McGinley Dynamic, weighted averages and pivot levels. The shell and SDK continue to share one strategy interpreter.

## Performance and verification

On one Windows x64 machine, the median time for a complete EMA/RSI permutation report fell from 731.10 ms in v1.1.1 to 3.60 ms in v1.2.0 (250 demo bars, 200 shuffles, seed 42, nine timed runs). That includes the Python optimizations. With the v1.2.0 code alone, switching from Python to C++ reduced the same workload from 12.07 ms to 3.85 ms over 40 alternating pairs. A 10,000-bar backtest improved from 5.50 ms to 4.16 ms versus v1.1.1. Timings vary by workload and hardware.

The [six-platform installer checks](https://github.com/arkonique/quantlab/actions/runs/50449859169) exercised the packaged wheel with both backends, including exact comparisons of complete permutation reports. To reproduce the paired timing in a source checkout, run `python native/build.py` followed by `python tools/benchmark_engine.py`.
