# QuantLab 1

A command shell and Python SDK for plotting market data, writing indicator rules, testing them and recording simulated orders. The original QuantLab indicator classes live in `core/indicators`. The shell and library share one `quantlab1.Lab` session model. No mode switch is required.

## Install

Extract the installer ZIP. From the extracted directory, run `.\install.cmd` in PowerShell or CMD, or `sh install.sh` on macOS or Linux. The same commands work in a source checkout. Python 3.11 or newer and an internet connection for package installation are required. Linux distributions sometimes package venv separately.

The installer creates an isolated Python environment, places `quantlab`, `quantlab1` and `ql1` launchers on your user PATH, then asks for your preferred data feed. Open a new terminal after installation and type `quantlab`. `python install.py --no-path` leaves PATH unchanged. Use `--no-setup` to skip the menu. Reinstalling preserves the separate state directory.

To use the SDK in an existing Python environment, run `python -m pip install .` from source or `python -m pip install quantlab1-1.0.1-py3-none-any.whl` from the installer folder. Then run `python -m quantlab1 --setup`. The installer also prints the path to its own SDK interpreter.

## Run a lesson

```text
quantlab --example
ql1 examples/liquidity.ql1
ql1 --batch -c "demo; add ema20; chart demo.html"
```

Paste a whole command block, including an indented strategy, and press Enter. Each line runs in sequence. The first error stops the block and gives its line number. Commands already run stay in effect.

In the shell, `help` lists commands, `help risk` filters them and `manual` opens the [PDF reference](quantlab1/QuantLab1-Manual.pdf). Try the [offline strategy script](quantlab1/lesson.ql1) and [Python example](examples/sdk.py). A .ql1 file runs on startup and leaves the session interactive unless you supply --batch or use exit. Commands that take paths resolve them relative to the current script.

```text
demo
define fast = 5
define threshold = 70
define weights = [0.25, 0.75]
add ema $fast
i ema:20
add rsi14
add stoploss 95
add profile 24
define spread = ema5 - ema20
strategy trend
  buy if crossup(spread, 0) and rsi14 < threshold
  sell if spread < 0 or close < stoploss
end
costs 1 2 4
risk 3000 30 56 52 64
bt trend 10000
report trend.html
report trend.pdf
report trend.png
perm trend 200
bboot 5 1000 252 42
mc log 0.00025 0.012
chart unicode
```

## Block bootstrap

`bboot 5 1000 252 42` samples five consecutive simple returns at a time, with replacement, for 1,000 paths of 252 steps using seed 42. The default moving blocks stay within the original sample. The last block is trimmed to the requested path length. Append `circular` to permit wrapping from the end of the sample to its beginning. `boot block 5` and `blockboot 5` use the same moving-block defaults. The existing `boot 1000 252 5 42` form still uses circular blocks. Plain `boot` samples individual returns.

In the SDK, call `lab.block_bootstrap(block=5, paths=1000, steps=252, seed=42)` or `quantlab1.block_bootstrap(bars, block=5)`. Use `method="circular"` for wrapping. The report records the method, block length and seed.

## Market data

Run `setup` to change providers. Credentials are entered privately using the setup menu. Environment variables take precedence over the OS keyring. Configuration JSON stores provider and feed choices. Use `req` to inspect the active source.

| Provider | Access | Available inputs |
|---|---|---|
| [Yahoo via yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.html) | No key | Adjusted price bars and volume |
| [Twelve Data](https://twelvedata.com/account/api-keys) | TWELVE_DATA_API_KEY | Time series, up to 5,000 bars per request |
| [Alpaca](https://docs.alpaca.markets/us/docs/getting-started-with-alpaca-market-data) | APCA_API_KEY_ID and APCA_API_SECRET_KEY | US stock bars and top quotes, iex or sip by entitlement |
| Offline | No network | demo, load, book FILE and tape FILE |

Use `tAAPL:5m:250`, `chart`, then `watch 30` to redraw every 30 seconds. Ctrl+C stops polling. A successful refresh updates indicators and the browser through a local revision file. Keep that file alongside the live page. Use `chart FILE.html` to save an independent snapshot. No streaming connection or exchange latency guarantee is implied. Timestamps with a zone convert to UTC. Prices, available history, corporate action adjustments, intervals and delays depend on your provider and plan. Inspect the latest bar and set `periods` for the correct annualization.

For full depth use `book FILE` with side,price,size columns or select a matching crypto ticker such as BTC-USD and request `book coinbase BTC-USD` from [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-book). These are snapshots. Reissue the book command to update depth. Stock depth requires an imported book. Use `quote` for Alpaca top-of-book. Trade tape needs price,size,side with buy or sell aggressors. Profiles without trade tape allocate each bar's volume to its typical price bin. Volume delta requires classified trades. The two CSV examples are synthetic.

## Local files and indicators

Run `paths`. By default the state directory is `%LOCALAPPDATA%\QuantLab1\state` on Windows, `~/Library/Application Support/QuantLab1/state` on macOS and `$XDG_DATA_HOME/quantlab1` or `~/.local/share/quantlab1` on Linux. Override it with QUANTLAB1_HOME or --home.

Copy custom_indicators/_example.py to medianline.py, save your function and type `add medianline 15`. Set PANEL = 1 for a separate plot. Edit a script and remove/re-add it to reload the definition. Scripts execute as trusted Python. Use only current and previous bars in indicators for historical testing. Rules use a limited expression grammar with no Python eval. Only run trusted .ql1 files, which can write reports and change your simulated account. Keep API keys out of shell history.

## Interpreting tests

- Backtests observe close signals and fill on the next open with whole shares, no shorts, no borrowing and a final mark to market. Stop and target levels are condition inputs. An explicit rule is required for exits. The buy-and-hold comparison enters on the same first eligible open with the same starting cash. Gross uses the actual fill quantities before expenses. Costs include a flat fee, one-sided slippage, half the spread and proportional commission.
- The persistent paper ledger shares holdings across rules. Use one session per account. Manual orders use the latest close or an explicit price. Paper step uses the prior signal at the newest open once per symbol and strategy. A watch can miss intervening bars if polling is slow.
- Permutation shuffles close returns without replacement, carries the corresponding relative OHLC and volume and recomputes studies and rules. Literal vectors stay positional. Use computed formulas for values derived from market history. Walk-forward ranks rules on each training window and starts each test window flat.
- Monte Carlo accepts annual drift and volatility as decimals. The log variant takes per-bar mean and SD of log returns. Bootstrap samples underlying simple returns individually or in moving or circular blocks. All use explicit reproducible seeds. Simulations and synthetic examples are classroom exercises.
- Each test writes a standalone interactive HTML dashboard. Export the latest result with report FILE before running another test. PDF and image outputs contain the metrics and charts. Detail CSV preserves all observations or fills.

## Development

Run `python -m unittest discover -s tests -v` for the offline suite. Rebuild the PDF with `python tools/manual.py` using ReportLab. Run `python tools/package.py` to build the wheel and distribution ZIP in dist. The original chart.py and core/cli source remain for reference outside the installed package.
