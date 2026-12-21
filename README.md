# QuantLab 1

QuantLab is a terminal and Python SDK for charting, backtesting and paper trading.

## Install

Extract the [latest setup ZIP](https://github.com/arkonique/quantlab/releases/latest) and run the installer from that folder.

| Platform | Command |
| --- | --- |
| Windows (PowerShell or CMD) | `.\install.cmd` |
| macOS or Linux | `sh install.sh` |

Choose a data provider, then run `quantlab` in a new terminal. The installer downloads and verifies a private [Python runtime](https://github.com/astral-sh/python-build-standalone/releases/tag/20261215). It supports x86-64 and ARM64 on Windows, macOS and glibc Linux. No administrator access, Git or system Python required.

## Updates and removal

Run `quantlab update` in a terminal or `update` (`up`) at the QuantLab prompt. QuantLab checks the latest stable GitHub release, verifies the wheel's SHA-256 digest and installs it in the current environment. The next session uses the new version.

The installer asks how to handle updates at interactive startup. Run `updates` (`ua`) to see your current setting.

| Command | On startup |
| --- | --- |
| `updates off` | No request to GitHub. This is the default. |
| `updates notify` | Check in the background and show a notice at the prompt when a release is available. |
| `updates auto` | Check for a stable release, verify and install the wheel, then open the new version. |

The automatic check waits up to two seconds before opening the shell. A slower check can still display a notice. Use `quantlab --no-update` to skip one check. Batch jobs, scripts, piped input, startup commands and SDK imports skip checks. Update preferences are independent of the market data provider and stored in `updates.json` under the active data directory.

For unattended installs, use `--updates auto`, `--updates notify` or `--updates off`. An unattended upgrade keeps your preference unless you supply this flag. From version 1.5 or 1.6, run `quantlab update` once, then choose a mode in the new session.

**Coming from 1.4.1 or earlier?** Run the new installer once and choose **1 Update**. The installer also offers **2 Remove** and **3 Cancel**. Removal asks for confirmation and keeps your settings, credentials, custom indicators, reports and paper account.

Installer flags include `--no-path`, `--no-setup`, `--update` and `--remove`. The last two require an existing installation and skip the menu. **`--remove` skips confirmation.**

## Python installations

With Python 3.11+, `python install.py` creates the same managed environment. For the SDK in your own virtual environment, run `python -m pip install quantlab1-1.7.0-py3-none-any.whl` from the extracted folder or `python -m pip install .` from source. Configure feeds with `python -m quantlab1 --setup`. Source checkouts and system Python installations use their own update process.

## Calculation engine

The release ZIP and SDK wheel include optional C++ libraries for x86-64 and ARM64 on Windows, macOS and Linux. No compiler is needed to use the release. Type `paths` in the shell or use `quantlab1.engine()` in Python to see the active backend.

The native engine handles standard EMA and Wilder RSI on finite prices, next-open trade simulation for compatible permutation batches, and path values and drawdowns for Monte Carlo and bootstrap runs. The shell and Python use the same strategy interpreter. Adjusted EMAs, custom RSI warmups, missing prices and unsupported operations retain their Python implementations. The McGinley Dynamic improvement works on either backend. A missing or incompatible library selects Python automatically. Set `QUANTLAB1_ENGINE=python` to force the portable backend.

For a source checkout, run `python native/build.py` before starting QuantLab or building the wheel to include a local accelerator. This requires a C++11 compiler (MSVC Build Tools on Windows, Apple Clang on macOS, or GCC/Clang on Linux). A source checkout without this step uses Python. Run `python -m unittest discover -s tests -q` to test and `python tools/benchmark_engine.py` for a local timing comparison.

## Run a lesson

```text
quantlab --example
ql1 examples/liquidity.ql1
ql1 --batch -c "demo; add ema20; chart demo.html"
```

Use `il` for indicators, `il trend` for a category and `h i ema` for parameters. The [manual](quantlab1/QuantLab1-Manual.pdf) includes the indicator directory and command reference.

```text
m 320 42
d fast = 5
a ema $fast
a ema20
a rsi14
sl 95
s trend
  b ema5 > ema20 and rsi14 < 70
  x ema5 < ema20 or close < stoploss
e
co 1 0.02% 0.04%
bt trend 10000
rp trend.html
```

`b` and `x` are short for `buy if` and `sell if`. For paper orders, use `pb` or `px` followed by the quantity.

`help` lists command syntax. `help risk` and `h sl` show details for a command or shortcut. `help all` prints the full reference. Set `NO_COLOR=1` to disable terminal colors.

[Strategy script](quantlab1/lesson.ql1) | [Python example](examples/sdk.py)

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
costs 1 0.02% 0.04%
risk 3000 30 56 52 64
bt trend 10000
report trend.html
report trend.pdf
report trend.png
perm trend 200
bboot 5 1000 252 42
mc log 0.025% 1.2%
chart unicode
```

## Statistics

```text
demo 320 42
add rsi14
describe returns
mean close 20
std returns 20
quantile rsi14 90% 60
corr close volume 60
rolling std returns 20
report volatility.csv
```

Use `h stats` for the directory. A trailing number selects the latest N complete observations. Scalars skip non-finite values. Rolling calculations require N consecutive rows. Sample variance, covariance and standard deviation use n - 1. Returns are fractions per bar.

With AAPL, MSFT and SPY loaded, `matrix corr AAPL MSFT SPY 60` compares returns over 60 common intervals. QuantLab aligns prices before taking returns. Use `corr AAPL.close MSFT.close 60` for price levels. In `regress AAPL SPY`, AAPL is the response and SPY the predictor.

The statistics commands also accept numeric vectors. In a strategy, `define slow = mean(close,20)` gives a trailing series. The original vector expression `std([1,2,3])` retains its population convention. The `std` command and SDK statistics module use sample standard deviation.

```python
from quantlab1 import Lab, demo, stats

lab = Lab()
lab.load("A", demo(320, 42))
lab.load("B", demo(320, 7))
print(lab.stat("corr", "A", "B", window=60))
print(lab.matrix("A", "B", method="cov"))
print(lab.regress("A", "B"))
print(lab.rolling("std", "returns", window=20).tail())
print(stats.describe([2, 4, 6, 8]))
print(stats.calculate("quantile", [2, 4, 6, 8], q=.9))
```

Standalone functions include `stats.mean`, `stats.median`, `stats.quantile`, `stats.std`, `stats.variance`, `stats.corr`, `stats.cov`, `stats.spearman`, `stats.autocorr`, `stats.beta`, `stats.regress`, `stats.matrix` and `stats.rolling`. Pass pandas Series for index alignment or equal-length vectors for positional comparisons.

## Short sales, leverage and costs

`quantlab examples/margin.ql1` runs the full example offline.

```text
demo 320 42
add rsi14
leverage 3
margin maintenance 25%
interest 6%
borrow 2%
strategy reversal
    long if rsi14 < 30
    short if rsi14 > 70
    exit long if rsi14 > 50
    cover if rsi14 < 50
end
bt reversal 10000
```

Each setting has a command. Use `costs` to inspect the whole session or `costs reset` to restore defaults. Settings last for the session. Reapply them after restarting before you process existing paper positions.

| Command | Shortcut | Meaning |
|---|---|---|
| `fee 1.50` | `fe` | Fixed cash charge per fill |
| `slippage 0.02%` | `si` | One-way execution cost |
| `spread 0.04%` | `sd` | Full bid-ask spread, half per fill |
| `commission 0.01%` | `cm` | Commission on each fill |
| `interest 6%` | `ir` | Annual rate on borrowed cash |
| `borrow 2%` | `bo` | Annual fee on the marked value of short positions |
| `leverage 3` | `le` | Maximum gross exposure multiple, default 1 |
| `margin maintenance 25%` | `mg` | Minimum equity as a share of gross exposure, default 25% |

Set several together with `costs fee=1 slippage=0.02% spread=0.04% commission=0.01% interest=6% borrow=2% leverage=3 maintenance=25%`. Rates accept `%` or `bps`. Bare rates print a warning with the interpreted value. For example, `interest 6` means 6%. Positional `costs 1 2 4` retains the old 2 and 4 basis points. Legacy bare inputs to volatility, gap, portfolio weight and Monte Carlo calculations remain fractions. `risk short 3000 1% 56 60 48` risks $30 before carrying costs.

The SDK uses basis points for slippage, spread and commission, and decimal fractions for interest, borrow and maintenance.

```python
from quantlab1 import Costs, Lab, demo

lab = Lab()
lab.load("DEMO", demo(320, 42))
lab.add("rsi14")
lab.costs = Costs(fee=1, slippage=2, spread=4, commission=1,
                  interest=.06, borrow=.02, leverage=3, maintenance=.25)
lab.strategy("reversal", long="rsi14 < 30", exit_long="rsi14 > 50",
             short="rsi14 > 70", cover="rsi14 < 50")
report = lab.backtest("reversal", cash=10000)
print(report.metrics)
```

A short-only rule needs just `short` and `cover`. In the shell use `paper short 5`, `paper cover 2` and `paper mark`. Their SDK equivalents are `lab.trade("short", 5)`, `lab.trade("cover", 2)` and `lab.mark()`. Paper status shows the last marks. An order, step or mark processes new bars for the active symbol. Other holdings use their last marks. A portfolio margin call closes all holdings.

## Block bootstrap

`bboot 5 1000 252 42` samples five consecutive simple returns at a time, with replacement, for 1,000 paths of 252 steps using seed 42. The default moving blocks stay within the original sample. The last block is trimmed to the requested path length. Append `circular` to permit wrapping from the end of the sample to its beginning. `boot block 5` and `blockboot 5` use the same moving-block defaults. The existing `boot 1000 252 5 42` form still uses circular blocks. Plain `boot` samples individual returns.

In the SDK, call `lab.block_bootstrap(block=5, paths=1000, steps=252, seed=42)` or `quantlab1.block_bootstrap(bars, block=5)`. Use `method="circular"` for wrapping. The report records the method, block length and seed.

## Market data

**No account required.** Press Enter on a fresh installation or select `1` for Yahoo with automatic public Coinbase support. Select `4` to keep network data requests off. The installer adds the IBKR and Databento SDKs only when selected. You can add them later with `setup`. For an independent Python environment use `python -m pip install ".[ibkr,databento]"` from source, or specify just the extra you need.

Run `setup` to change providers. Enter one or several numbers in priority order, for example `5,6,1` for IBKR, Databento, then Yahoo. QuantLab also searches configured IBKR connections, available API keys and compatible public sources. Run `sources` to inspect the order and capabilities. Each request takes the first valid matching result. For short counts or ladders it tries for the requested size, keeping the longest single response. No cross-provider merging. Explicit dates use the first usable response within the interval. Provider coverage, price adjustment and delays can change on fallback.

 Credentials are entered privately using the setup menu. Environment variables take precedence over the OS keyring. Configuration JSON stores provider and feed choices. Use `req` to inspect the active source.

| Provider | Access | Available inputs |
|---|---|---|
| [Yahoo via yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.Ticker.html) | No key | Adjusted price bars, volume and reported bid/ask when available (may be delayed) |
| [Twelve Data](https://twelvedata.com/account/api-keys) | TWELVE_DATA_API_KEY | Time series, up to 5,000 bars per request |
| [Alpaca](https://docs.alpaca.markets/us/docs/getting-started-with-alpaca-market-data) | APCA_API_KEY_ID and APCA_API_SECRET_KEY | US stock bars and top quotes, iex or sip by entitlement |
| [Interactive Brokers](https://www.interactivebrokers.com/docs/market-data/requirements) | Local TWS or IB Gateway with socket API enabled, read-only | SMART US and .TO stocks, bars, quotes, up to five live depth levels with permissions |
| [Databento](https://databento.com/portal/keys) | DATABENTO_API_KEY | XNAS.ITCH 1m, 1h and 1d history, quotes, up to ten levels and trade tape. Live depth, quotes and trades require a subscription |
| [Coinbase Exchange](https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-book) | No key | Public crypto bars, quotes, book and trades, e.g. BTC-USD |
| Offline | No network | demo, load, book FILE and tape FILE |

Use `tAAPL:5m:250`, `chart`, then `watch 30` to redraw every 30 seconds. Ctrl+C stops polling. A successful refresh updates indicators and the browser through a local revision file. Keep that file alongside the live page. Use `chart FILE.html` to save an independent snapshot. No streaming connection or exchange latency guarantee is implied. Timestamps with a zone convert to UTC. Prices, available history, corporate action adjustments, intervals and delays depend on your provider and plan. Inspect the latest bar and set `periods` for the correct annualization.

### Quotes, depth and trades

```text
tBTC-USD
quote
book 5
tape
add profile
sweep buy 0.01
```

For stocks, try `tAAPL` then `quote` or `book`. A quote is only the bid and ask. Without stock depth permissions, use `book FILE.csv` with side,price,size or run `quantlab examples/liquidity.ql1` for synthetic data. Use `tape FILE.csv` with price,size,side and buy or sell aggressors. Profiles use the loaded tape or estimate volume from each bar's overlap with the price rows. A tape may cover only a small part of the chart. Use `tape clear` to detach it.

IBKR uses localhost only. Sign in to TWS or Gateway yourself and enable the socket API and Read-Only API. Match the port (TWS paper 7497 or live 7496, Gateway paper 4002 or live 4001) and choose an unused positive client ID. The adapter requests data only. Check exchange permissions for your session. Paper trading remains local.

Databento historical downloads require an estimated cost at or below the per-request USD limit, initially $0. A positive limit can incur repeated charges on fallback or refresh, including credit usage. It is not a cumulative spending limit. Live access is opt-in. Try `book at 2025-01-06T15:00:00Z 10`, `quote at 2025-01-06T15:00:00Z` or `tape at 2025-01-06T15:00:00Z`. The lookup uses the first book or quote event, or up to 1,000 trades, in the following minute. Timestamps without a zone use UTC. These are Nasdaq venue snapshots.

`r` and `watch` renew active live depth and trade snapshots. Files and dated snapshots stay pinned. Use `book auto` to resume live depth. Python equivalents include `lab.sources()`, `lab.quote()`, `lab.book(5)`, `lab.tape(at="2025-01-06T15:00:00Z")` and `lab.refresh()`.

## Indicator directory

Run `il groups` for categories, `il` for the full table, `il frog` for a name search and `h i fitp` for parameters. The 216 built-in studies use QuantLab, NumPy and pandas. View the same directory from Python with `quantlab1.catalog()`. Pass `lab.custom` to include scripts.

```text
demo 320 42
a formation 63 skip=0
a fitp 63 skip=0
a profile 90 115 25 panel=vl
a poc
cu
```

`fitp` implements the [Frog in the Pan information discreteness measure](https://academicweb.nd.edu/~zda/Frog.pdf#page=7). Multiply the fraction of down bars minus the fraction of up bars by the sign of the cumulative return. A steady rise and a steady decline both score -1. Use `formation` for direction. Defaults approximate eleven months of daily returns, skipping the most recent month (231 returns plus 21 skipped bars, requiring 253 closes). For an offline strategy, run `quantlab examples/indicators.ql1`.

### Volume by price and point of control

- `vp 90 115 25 vr` draws 25 horizontal rows from 90 to 115 on the right. Use `panel=vl` on the left. A single number sets the row count. Named options include `low=`, `high=`, `bins=` and `window=` for the last N bars or trades.
- `pc` copies the current profile settings. `pc 95 105 20` draws an independent line through the midpoint of the busiest row. Refresh recalculates each layer. The final POC is a chart annotation and stays out of historical rules. Remove layers separately with `rm profile` or `rm poc`.
- `source=auto` uses a loaded tape, otherwise bars. Use `source=bars` or `source=tape` to pin the input. One print goes into one row. Bar estimates allocate volume uniformly over the high-low range. For resting orders, load a book and run `vp 24 source=book`. Resting size is separate from executed volume and cannot determine POC.
- SDK equivalents are `lab.profile(25, low=90, high=115, panel="vl")` and `lab.poc()`. In Python, `lab.add("profile", 90, 115, 25, panel="vl")` and `lab.add("poc")` also work.

## Local files and indicators

Run `paths`. By default the state directory is `%LOCALAPPDATA%\QuantLab1\state` on Windows, `~/Library/Application Support/QuantLab1/state` on macOS and `$XDG_DATA_HOME/quantlab1` or `~/.local/share/quantlab1` on Linux. Override it with QUANTLAB1_HOME or --home.

Every custom study must define `compute(df, ...)`. Calculate it from the supplied time-indexed OHLCV frame inside that function. Columns are lowercase (`open`, `high`, `low`, `close`, `volume`) and earlier studies are also available. Return a numeric Series or DataFrame on the exact input index, leaving NaNs during warm-up.

Copy custom_indicators/_example.py to medianline.py, save your function and type `add medianline 15`. Set PANEL = 1 for a separate plot. Edit a script and remove/re-add it to reload the definition. Scripts execute as trusted Python. Use only current and previous bars in indicators for historical testing. Rules use a limited expression grammar with no Python eval. Only run trusted .ql1 files, which can write reports and change your simulated account. Keep API keys out of shell history.

## Interpreting tests

- Backtests observe close signals and fill on the next open with whole shares and a final mark to market. A direction requires its own exit rule. Exits close the position without reversing on the same bar. Conflicting entries leave the account flat. Stop and target levels are condition inputs. An explicit rule is required for exits. The buy-and-hold comparison enters on the same first eligible open with the same starting cash. Gross uses the actual fill quantities before expenses. Costs include a flat fee, one-sided slippage, half the spread and proportional commission.
- Initial margin is the greater of 1/leverage and maintenance. Equity below maintenance times gross exposure triggers a full liquidation at the checked open or close, including fees. Gaps may produce negative equity. There are no intrabar checks. Held closes incur annual interest on cash loans and annual borrow fees on short value, each divided by `periods`. Short proceeds are restricted when calculating cash loans. The buy-and-hold comparison stays unlevered.
- The persistent paper ledger shares holdings across rules. Use one session per account. Manual orders use the latest close or an explicit price. Paper step uses the prior signal at the newest open once per symbol and strategy. A watch can miss intervening bars if polling is slow.
- Permutation shuffles close returns without replacement, carries the corresponding relative OHLC and volume and recomputes studies and rules. Literal vectors stay positional. Use computed formulas for values derived from market history. Walk-forward ranks rules on each training window and starts each test window flat.
- Monte Carlo accepts annual drift and volatility as decimals. The log variant takes per-bar mean and SD of log returns. Bootstrap samples underlying simple returns individually or in moving or circular blocks. All use explicit reproducible seeds. Simulations and synthetic examples are classroom exercises.
- Each test writes a standalone interactive HTML dashboard. Export the latest result with report FILE before running another test. PDF and image outputs contain the metrics and charts. Detail CSV preserves all observations or fills.

## Development

Run `python -m unittest discover -s tests -v` for the offline suite. Rebuild the PDF with `python tools/manual.py` using ReportLab. Run `python tools/package.py` to build the wheel and distribution ZIP in dist. The original chart.py and core/cli source remain for reference outside the installed package.
