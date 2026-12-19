## Install or update

Download **[QuantLab1-1.1.1-setup.zip](https://github.com/arkonique/quantlab/releases/download/v1.1.1/QuantLab1-1.1.1-setup.zip)** and extract it. Close any running QuantLab shells, then run the command for your platform in the extracted folder.

- Windows PowerShell or CMD — `.\install.cmd`
- macOS or Linux — `sh install.sh`

Fresh installs download a private Python runtime. Internet access is required. Existing installations can append `--no-setup` to keep their provider settings. Open a new terminal and run `quantlab`. For the standalone Python SDK, install the wheel with `python -m pip install quantlab1-1.1.1-py3-none-any.whl`.

## Yahoo Finance fixes

- `tAAPL` now requests two years of daily history for the default 250 bars. Older rows outside the requested count no longer block a valid recent sample.
- QuantLab reports more specific errors for failed lookups, timeouts, rate limits, empty responses and invalid bars.
- Yahoo requires no API key. Try `tAAPL; add ema20; req` to see the source and latest bar. Use `demo` for offline work.

The setup ZIP includes the wheel, manual and examples. SHA256SUMS.txt covers the ZIP, wheel and standalone manual.
