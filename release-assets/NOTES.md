## Install QuantLab 1

Download **[QuantLab1-1.1.0-setup.zip](https://github.com/arkonique/quantlab/releases/download/v1.1.0/QuantLab1-1.1.0-setup.zip)** and extract it. **No preinstalled Python required.** Fresh installs download a checksum-verified, private Python 3.13.18 build and dependencies. Internet access is required.

- **Windows** — Open PowerShell or CMD in the extracted folder and run `.\install.cmd`.
- **macOS and Linux** — Run `sh install.sh` in the extracted folder.
- **Python SDK** — Install the wheel in an existing environment with `python -m pip install quantlab1-1.1.0-py3-none-any.whl`.

Use the setup ZIP for modern Windows, macOS or glibc Linux on x86-64 or ARM64. On Unix, have tar and curl or wget available. The original installer ZIP and standalone wheel still require Python 3.11+. The setup ZIP has its own .sha256 file and includes updated installation instructions.

**No account required.** Choose 1 for Yahoo and Coinbase, or 4 for offline files and examples. Open a new terminal and run `quantlab`. Try `quantlab --example` or, from the extracted folder, `quantlab examples/liquidity.ql1` for an offline book and trade tape.

## What's new

- Type `sources` to see provider order and available data types. QuantLab searches compatible feeds for bars, quotes, market depth and trades. It keeps each response on one feed and labels the source.
- Use `setup` to add optional IBKR (5) or Databento (6) access. Enter several choices in priority order, for example `5,6,1`. The installer adds the selected SDKs. Users of standalone Python environments can install the wheel with the `[ibkr,databento]` extras.
- Request `book`, `quote` and `tape` for a loaded ticker. Try `tBTC-USD` then `book 5` for public crypto depth. `refresh` and `watch` can refresh live snapshots alongside charts. Files and historical snapshots stay pinned.
- Inspect historical Nasdaq depth with `book at 2025-01-06T15:00:00Z 10`. The manual and in-shell help cover the shell commands and data settings.

IBKR requires a local TWS or Gateway session and appropriate permissions. Databento live data requires a subscription and explicit opt-in. The historical estimate limit defaults to $0 per request. Raising it can incur repeated costs, including on automatic fallback and chart refresh. Stock quotes alone do not provide Level 2 depth. CSV depth and trade imports remain available. All paper orders are local.
