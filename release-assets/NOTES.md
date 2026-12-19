## Install or upgrade

Download **QuantLab1-1.3.0-setup.zip** and extract it. In the extracted folder, run `.\install.cmd` on Windows or `sh install.sh` on macOS and Linux. Setup needs internet access and can install its own Python runtime. To keep your existing data provider settings, add `--no-setup` when upgrading.

Open a new terminal and type `quantlab`. For an offline example, run `quantlab examples/indicators.ql1` from the extracted folder.

## What's new

- **216 built-in indicators across 10 categories.** Type `il` for the full table, `il groups` for categories or `il momentum` to browse momentum studies. Use `h i fitp` for the Frog in the Pan parameters.
- **Volume profiles and point of control.** Add a left or right profile with `panel=vl` or `panel=vr`. Use `add poc` to mark the busiest price row. Profiles can use recorded trades or estimates from price bars. Resting order book depth is available separately.
- **Shell and scripts.** The `quantlab>>` prompt supports short commands, colored tables and diagnostics that identify the failing line and suggest corrections.
- **Performance.** QuantLab batches compatible permutation tests, calculates rolling indicators in bounded blocks and uses C++ for simulation paths and drawdowns when available. The portable Python backend remains available.
- **Manual.** The guide comes first. Appendix A lists the indicators by category and Appendix B covers 87 command forms and their shortcuts. Type `manual` in the shell to open the PDF.

## Try it offline

```text
demo 320 42
add ema20
add profile 90 115 25 panel=vl
add poc
chart unicode
```

## Python SDK and verification

Install the attached wheel with `python -m pip install quantlab1-1.3.0-py3-none-any.whl` in Python 3.11 or later. Use `quantlab1.engine()` to check the active backend.

The [installer checks](https://github.com/arkonique/quantlab/actions/runs/50459671825) cover x86-64 and ARM64 on Windows, macOS and glibc Linux. The setup ZIP, SDK wheel and PDF have SHA-256 checksums in **SHA256SUMS.txt**.
