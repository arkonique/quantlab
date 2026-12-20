# Installation and first session

## Installation

From the extracted setup folder, run the installer for your system.

    Windows         .\install.cmd
    macOS or Linux  sh install.sh

The installer includes a private Python environment. Choose 4 (Offline) for the examples in this chapter. The `setup` command changes providers later.

Start QuantLab with `quantlab` in a new terminal. For future releases, run `quantlab update` or use `up` at the QuantLab prompt. The next session uses the new version.

On versions before 1.5, run the new installer and choose 1 (Update). Option 2 (Remove) keeps your settings, indicators, reports and paper account. Option 3 cancels.

## A chart from simulated prices

    demo 320 42
    add ema20
    print 1
    chart unicode

With seed 42, the last of the 320 simulated daily bars closes at 113.81. Its 20-day exponential moving average is 110.05. The column name `ema20` also works in strategy rules.

## Command shortcuts

The same example in short form

    m 320 42
    a ema20
    p1
    cu

`h` lists commands. For a single entry, use `h ticker` or `h t`. The full reference is available with `h all`.

Provider settings and the paper account persist after `q`. Save chart and strategy commands in a .ql1 file to reuse them.

# The shell and script files

Scripts use shell syntax. A semicolon separates commands on one line. Outside quotes, # starts a comment.

## Running a file

Save the following commands in a UTF-8 text file named `trend.ql1`. The strategy and test examples in this guide use this file.

    # trend.ql1
    demo 320 42
    define fast = 5
    add ema $fast
    add ema20
    add rsi14
    add stoploss 95

    strategy trend
        buy if ema5 > ema20 and rsi14 < 70
        sell if ema5 < ema20 or close < stoploss
    end

    costs 1 0.02% 0.04%
    backtest trend 10000
    report trend.html

Run the script from its directory.

    quantlab trend.ql1

The report appears beside `trend.ql1`. The session stays open for queries such as `signals trend 3`.

## Batch execution

    quantlab -b trend.ql1 -c "report fills.csv"

QuantLab runs the file, executes the command following -c and exits. The exit status is nonzero if execution fails. A path inside a script is relative to the script's directory. A path in -c is relative to the current working directory. Quote paths that contain spaces.

## Running a file in an existing session

`run trend.ql1` uses the current session. If a rule fails, earlier changes remain in effect. Use `cancel` to discard an unfinished strategy.

# Market data providers

In `setup`, the order 5,6,1 tries Interactive Brokers first, then Databento and Yahoo Finance. Offline works alone.

1  Yahoo Finance | Price bars and, where available, the best bid and ask. No key required.
2  Twelve Data | Price bars. Enter the API key at the setup prompt.
3  Alpaca | US bars and quotes. Supply the key ID and secret and select a feed available to the account.
4  Offline | Simulated data and local files only.
5  Interactive Brokers | Stock bars, quotes and live depth through Trader Workstation (TWS) or IB Gateway.
6  Databento | Nasdaq bars, quotes, depth and trades. Historical and live access depend on the dataset and account.
7  Coinbase | Public cryptocurrency bars, quotes, depth and trades. Product codes include BTC-USD.

## Identifying the source of a result

    sources
    ticker AAPL:1d:250
    request

The `sources` command lists the search order and data available from each provider. In addition to the providers selected during setup, the list may include public feeds and providers with saved credentials.

For a request by count, QuantLab continues the search if a source returns too few bars. If no source supplies the requested count, it retains the longest single response. Prices, quotes and depth are separate requests and may come from different sources. The `request` command shows the source of the active bars and the last timestamp.

## Connection settings

For IBKR, enable socket clients and read-only access in TWS or IB Gateway. Match the port in setup and choose an unused client ID. Market depth requires the appropriate data permissions.

For Databento, the historical cost limit applies to each request. The initial limit is USD 0. Raising it can incur charges on successive refreshes. Check the displayed limit and live data setting with `sources` before starting `watch`.

# Price histories and returns

## Symbols and intervals

    ticker AAPL:5m:300
    ticker MSFT:2025-01-02:2025-02-01:1d
    list
    use AAPL

The first request asks for 300 five-minute bars. The second requests daily bars for a date range. The provider determines the available history and whether the end date is inclusive. Check the timestamps with print.

Each symbol has its own bars, studies and levels. A new request for the same symbol replaces its history and recalculates the studies. The command `use AAPL` selects the stored bars without making a request.

## Importing a file

The `load` command reads CSV and XLSX files. Save this sample as `prices.csv` or use `examples/market.csv` from the setup archive.

    date,open,high,low,close,volume
    2025-01-02,55,56,54,55.5,12000
    2025-01-03,55.6,56.5,55,56,11000
    2025-01-06,56.1,57,55.9,56.45,16000
    2025-01-07,56.5,56.8,55.2,56,14000

Supply at least two distinct timestamps. Each bar's high and low must include the open and close. QuantLab sorts the rows by time and converts time zone information to UTC. An omitted volume column defaults to zero.

    load LAB prices.csv
    returns 3
    stats

The first simple return is 56 / 55.5 - 1, or about 0.90%. The log return is ln(56 / 55.5). Statistics use fractional returns and sample standard deviation.

## Comparing two histories

With AAPL and MSFT loaded at the same interval, select AAPL and run `stats MSFT 0.60 1`. QuantLab matches timestamps before computing returns. The portfolio volatility uses 60% AAPL and 40% MSFT. The final argument sets the lag for autocorrelation to one bar.

`periods` sets the number of bars per year for annualized figures. The default is 252.

# Working with statistics

## Price, volume and returns

    demo 320 42
    add rsi14
    describe returns
    mean close 20
    std returns 20
    quantile rsi14 90% 60

The mean uses 20 closing prices. The standard deviation uses 20 simple returns, which require 21 prices. The last command gives the 90th percentile of the last 60 RSI readings.

A single value of 0.01 in `returns` represents a 1% gain. Use `logreturns` for log changes. Statistics omit missing values and use the latest N complete observations. Variance, covariance and standard deviation use n - 1.

## Comparing two symbols

    corr AAPL MSFT 60
    cov AAPL MSFT 60
    regress AAPL MSFT 60
    matrix corr AAPL MSFT SPY 60

These commands assume the symbols are loaded. A bare symbol means simple returns. QuantLab matches price timestamps before computing returns, so both changes span the same dates. A matrix uses dates common to all symbols. For price levels, use `corr AAPL.close MSFT.close 60`.

In `regress AAPL MSFT 60`, AAPL is the response and MSFT the predictor. The slope equals `beta AAPL MSFT 60`. The intercept is per observation.

## Rolling windows

    rolling std returns 20
    report volatility.csv
    define baseline = mean(close,20)

Each rolling value requires a complete window ending at that bar. The shell shows the last five rows. The CSV contains the entire series, including blank warm-up rows. A rule can use `baseline` without reading future prices.

## Numeric vectors

    define sample = [2, 4, 6, 8]
    mean sample
    variance sample

The mean is 5. The squared deviations total 20, so the sample variance is 20 / 3. Vectors pair by position and must have equal lengths. Use `h stats` for the full command list.

# Charts and indicators

## Adding a study

Use `il groups` for the categories in Appendix A, `il volume` for one category or `il moving average` to search by name.

    demo
    help i bol
    add bol 20 mult=2.5
    show
    print 3

The name `bol20` identifies the study. A rule uses one of its three columns, `bol20_mid`, `bol20_upper` or `bol20_lower`. The command `remove bol20` removes all three.

Short forms include `i bol:20,mult=2.5` and `a ema20`. To name an average slow, use `add ema 20 as slow`. Initial rows with insufficient history contain `NaN`.

## Horizontal lines

    add support 98 floor
    add resistance 116
    add stoploss 95
    add level prior_close 101.25
    chart

The first level is named `floor`. The second takes the default name `resistance`. Reusing a name moves the line. A strategy can test a level, but the line itself triggers no orders.

## Refresh and export

    load LAB prices.csv
    chart
    watch 30

QuantLab rereads `prices.csv` from the preceding chapter every 30 seconds and updates the browser chart. For a provider symbol, it requests new bars. Ctrl+C stops polling. Use `refresh` for one update.

Use `chart unicode` or `chart ascii` for a single text chart. The commands `unicode` and `ascii` retain the format for subsequent updates. Use `browser` followed by `chart` to return to the linked view.

The command `chart prices.html` saves a snapshot. Use `output --dataframe prices.xlsx` to export the bars and indicator columns.

# Variables and expressions

## Substitution and evaluation

    demo
    define fast = 5
    add ema $fast
    add ema 20 as slow
    define spread = ema5 - slow
    vars spread

QuantLab substitutes the current value of fast when it reads `add ema $fast`. The resulting study is `ema5`. A later assignment to fast has no effect on that study.

The expression `ema5 - slow` produces one value per bar. QuantLab stores the expression and evaluates it against the current data each time spread is read. The same formula therefore works on refreshed or resampled prices. Both columns must exist on the active symbol.

## Scalars and vectors

    define label = "Morning run"
    define enabled = true
    define weights = [0.3, 0.7]
    define twice = weights * 2
    define average = mean(weights)
    define limits = {"low": 95, "high": 115}
    vars

A list of numbers or Boolean values becomes a one-dimensional vector. Arithmetic applies element by element. The value of twice is [0.6, 1.4] and average is 0.5. The functions sum, mean, std, min and max reduce a vector to a scalar.

In a rule, a vector compared with a price column must contain one value per bar. The order is positional. Resampling a history leaves a literal vector in its original order.

Other supported values include integers, decimals, quoted strings, true, false, null, tuples, mixed lists and dictionaries. Names must be identifiers distinct from existing fields and levels. Use `undef label` to remove a definition.

## Missing fields

After switching symbols, use `show` to check that the new symbol has the fields a formula needs. For example, `add ema 20 as slow` creates `slow`. A formula that refers to `ema20` still needs a column of that name.

# Strategy definitions

A strategy consists of one or more entry conditions and one or more exit conditions. The command `end` validates the expressions against the active symbol. QuantLab saves the definition for the current session.

Start with `quantlab trend.ql1`. The first four lines below repeat the definition in the file. The last command prints its signals.

    strategy trend
        buy if ema5 > ema20 and rsi14 < 70
        sell if ema5 < ema20 or close < stoploss
    end
    signals trend 3

The final three rows are shown below.

    datetime       buy   sell
    2025-03-20    True  False
    2025-03-21   False  False
    2025-03-24    True  False

At the last close, `ema5` was 114.30, `ema20` was 110.05 and `rsi14` was 63.56. Both tests passed. A buy signal can occur while the strategy already owns shares or on a bar with no subsequent opening price.

## Crossings and comparisons

The condition `ema5 > ema20` can remain true for many bars. To restrict the signal to the bar on which the two averages cross, use `crossup`.

    strategy crossing
        buy if crossup(ema5, ema20) and rsi14 < 70
        sell if crossdown(ema5, ema20)
        sell if c < stoploss
    end
    signals crossing 3

`crossup(a,b)` requires a > b on the current bar and a <= b on the preceding bar. crossdown reverses both comparisons. The expression `c > lag(c,1)` compares the latest close with the previous close.

The aliases `o`, `h`, `l`, `c` and `v` denote open, high, low, close and volume. Use `=` or `==` for equality and `!=` for inequality. Parentheses determine the grouping of conditions.

Multiple conditions on the same side are alternatives. Either sell line above can close the position. If both buy and sell are true, the sell signal has priority.

# Trading costs and position size

## Cost per fill

    costs 1 0.02% 0.04%

The first argument is a $1 fee. The next two set slippage and the full spread. The optional fourth rate sets commission. For older scripts, bare execution rates in this form still mean basis points. One basis point is 0.01%.

QuantLab charges half the spread on each side of a trade. With these settings each fill costs $1 plus 0.0004 times the value traded. Use `costs` to display the current settings.

## Sizing a long position

For an entry at $56, a stop at $52 and a target of $64, the loss at the stop is $4 per share before costs. The following calculations use $3,000 in cash and a planned loss limit of $30.

    costs reset
    risk 3000 30 56 52 64
    costs 1 0.02% 0.04%
    risk 3000 30 56 52 64

Shares before costs | Seven shares cost $392. A sale at $52 loses $28. Eight shares would lose $32.
Seven shares with costs | 7 x 4 + 2 + 0.0004 x 7 x (56 + 52) = $30.30.
Six shares with costs | 6 x 4 + 2 + 0.0004 x 6 x (56 + 52) = $26.26.
Profit at the target | 6 x 8 - 2 - 0.0004 x 6 x (56 + 64) = $45.71.
Net reward to risk | $45.71 / $26.26 = 1.74, rounded to two decimals.

Six shares satisfy both limits, assuming an exit at $52. A strategy that tests the closing price may receive a lower price at the next open.

## Price gaps and volatility

    risk stress 10 56 -12%
    risk vol 300 20%

A 12% drop from $56 produces an exit at $49.28. Ten shares lose $69.62 including both fills. The second command calculates position value from a dollar standard deviation. At 20% annual volatility, $1,500 of exposure corresponds to a standard deviation of $300 per year.

# Backtests and reports

## Execution assumptions

Start with `quantlab trend.ql1`. The following commands reproduce its backtest and export the fill history.

    costs 1 0.02% 0.04%
    backtest trend 10000
    report trend.html
    report fills.csv

A signal at the close of bar i can first trade at the open of bar i + 1. The strategy buys the largest whole number of shares it can afford after costs. An optional third argument caps that quantity. For example, `backtest trend 10000 10` limits each purchase to ten shares.

A sell closes the entire holding. The last close values any remaining position. In this run the fill history ends with a purchase of 80 shares. Those shares contribute to final equity and are excluded from the count of completed trades.

## Results for the sample strategy

Final equity | $9,106.61 on $10,000 of initial cash. The net return was -8.93%.
Gross return | -7.75%. Adding back $118.08 of costs holds the executed quantities and prices fixed.
Buy and hold | +13.14% over the same dates with the same initial cash. The comparison buys at the second bar's open, pays entry costs and holds to the last close.
Worst drawdown | -25.42%. This is the largest decline in closing equity from a previous peak.
Round trips | Three of twelve completed trades were profitable. The mean net result per completed trade was -$115.93.
Exposure | The account held shares at the close of 52.5% of the bars.
Sharpe ratio | Mean bar return divided by its sample standard deviation, multiplied by the square root of periods per year. The cash rate is zero.

## Report files

The command `report` opens the last result. Each test also writes an HTML file in the reports directory. Repeating a test replaces its default file. Use a distinct filename to retain a run.

HTML displays the first 200 detail rows. CSV contains the full table. PDF, PNG and JPG contain the metrics and charts.

# Long and short positions

Start a new session with `quantlab examples/margin.ql1` from the extracted setup directory. The script trades a simulated series in both directions. These are the rules and the final command in the file.

    strategy reversal
        long if rsi14 < 30
        short if rsi14 > 70
        exit long if rsi14 > 50
        cover if rsi14 < 50
    end
    backtest reversal 10000

When RSI exceeds 70 and the account is flat, the strategy sells borrowed shares at the next open. A subsequent close with RSI below 50 triggers a purchase to return those shares. The difference between the sale and purchase prices, less trading and borrowing costs, is the realized result.

## How the rules interact

`long` and `exit long` are synonyms for `buy` and `sell`. A short-only strategy needs just `short` and `cover`. Each direction needs its own exit. A sell rule cannot open a short.

With a position open, only its exit can trade. A reversal therefore needs another entry signal after the exit. When flat, the exit condition for each direction cancels its entry. If both entries remain true, the account stays flat.

## Reading the report

For the 320 simulated bars in the script, the initial $10,000 becomes $11,845.21. The comparison invests the same cash without leverage. Its return is 13.13% over the same dates.

Long positions | Two completed trades earned $344.90 after costs.
Short positions | Three completed trades earned $2,105.85 after costs.
Open shares | -332 denotes a short still open at the final close. Its marked value affects equity and return. It has no realized result yet.
Total costs | $182.32 in trading costs, $165.52 in margin interest and $147.86 in stock loan fees.

## Sizing a short

    risk short 3000 1% 56 60 48

The loss budget is $30. A short entered at $56 loses $4 per share at the $60 stop before costs. The target is $48. Sizing includes both fills and excludes financing because the holding period is unknown.

# Margin and financing

A new session starts with 1x leverage, 25% maintenance and zero costs. The following commands set the terms used in `examples/margin.ql1`.

    periods 252
    leverage 3
    margin maintenance 25%
    interest 6%
    borrow 2%
    fee 1
    slippage 0.02%
    spread 0.04%
    commission 0.01%

`costs` displays all settings. Change any one term or set several together, for example `costs interest=6% borrow=2% leverage=3`. Use `costs reset` to restore the defaults. The settings apply to subsequent tests and paper orders in this session.

## Entry and maintenance

At 3x leverage, $1 of equity supports up to $3 of gross exposure before costs. QuantLab reserves the entry fee and the greater of one third of the position value or the maintenance requirement. Quantities are whole shares. Short sale proceeds increase cash, while the shares owed reduce equity.

At the open and close, QuantLab compares equity with the maintenance rate times the absolute market value of the positions. A shortfall closes the account's positions at the checked prices, including exit costs. The fill history records the reason. The model does not check intrabar highs or lows. A gap can leave negative equity.

With $1,000 and no fees, a 30-share purchase at $100 borrows $2,000. At $80 the position is worth $2,400. Equity is $400 before interest, below the $600 requirement at 25%, so QuantLab sells all 30 shares.

## Financing per bar

Interest | Multiply the outstanding cash loan by the annual interest rate and divide by periods per year. At 6% over 252 bars, a $2,000 loan costs about $0.48 for the first bar.
Borrow | Multiply the short position's value at the close by the annual borrow rate and divide by periods per year. At 2%, 100 shares closing at $50 cost about $0.40 for that bar.

Charges apply at each held close, including the entry bar. No charge accrues for a position closed at the open. Set `periods` to match the bar interval. The model uses one period per bar, regardless of calendar gaps.

# Simulation and resampling

## Monte Carlo simulation

    demo 320 42
    periods 252
    montecarlo 8% 20% 1000 252 100 42

The first two arguments are annual drift and annual volatility. The remaining arguments specify 1,000 paths, 252 steps per path, an initial price of 100 and a random seed of 42. These four values are also the defaults.

For each step the model draws a normally distributed log return. With annual drift m, annual volatility s and n observations per year, its mean is (m - s² / 2) / n and its standard deviation is s divided by the square root of n. The next price is the previous price multiplied by the exponential of the draw.

Median final price | 105.98 across the 1,000 paths.
5th and 95th percentiles | 76.29 and 148.16. The interval contains the middle 90% of simulated ending prices.
Loss frequency | 389 of the 1,000 paths ended below the starting price of 100.

To supply a mean and standard deviation for one bar's log return directly, use the `log` form. The example below uses 0.00025 and 0.012 per bar.

    montecarlo log 0.025% 1.2% 1000 252 100 42

## Bootstrap samples

    bootstrap 1000 252 1 42
    blockboot 5 1000 252 42 moving

Both simulations start at the latest DEMO close, 113.81. Each path uses 252 observed returns drawn with replacement. The first command samples individual returns. The second samples blocks of five consecutive returns, preserving their order within each block.

With moving blocks, each block must lie entirely inside the loaded history. With circular blocks, a block that reaches the end continues at the beginning. When the step count is omitted, the path contains as many returns as the source history.

The bootstrap uses the active symbol. The Monte Carlo commands above use only their supplied model parameters and the annualization setting.

# Permutation and walk-forward tests

## Permutation test

Start QuantLab with `trend.ql1`. A permutation test compares the strategy's net return with the returns obtained by changing the order of the observed price changes.

    permutation trend 200 42
    report shuffled.csv

QuantLab shuffles close-to-close returns without replacement. Each bar retains its relative open, high and low and its volume. QuantLab reconstructs the prices, recalculates the indicators and runs the strategy on each history.

Observed net return | -8.93% on the original history.
Mean under permutation | 1.13% across the 200 shuffled histories.
95th percentile | 24.095% across the shuffled histories.
One-sided p-value | 156 permutations produced a return at least as large as the observed return. The adjusted count gives (156 + 1) / (200 + 1) = 0.781.

The comparison assumes that the order of the returns can be exchanged under the null hypothesis. Shuffling destroys some time dependence, including runs of unusually volatile returns. The reported p-value applies to the specified rule and does not account for selecting it from many candidates.

## Walk-forward selection

    strategy slow
        buy if c > ema20
        sell if c < ema20
    end
    walk 120 40 trend slow
    report folds.csv

QuantLab ranks trend and slow by net return over the first 120 bars. It tests the winner on the next 40 bars, advances both windows by 40 bars and repeats. Each test starts in cash. The indicators can use prices from before the start of the test window.

The 320-bar history yields five complete test windows. The mean return was -1.69% and the lowest was -7.97%. This arithmetic mean gives each window equal weight. It measures the average return per test window.

Each row in `folds.csv` identifies the test dates, the selected rule, its training return and its subsequent test return.

# Paper trading

## Account location

All strategies share the local account in `paper.json`. Holdings persist across sessions. Reapply your cost settings when you restart. To practice with a separate account, run this in a terminal.

    quantlab --home "paper-practice"

## Manual fills

A new account holds $10,000 in cash. Omit the price on a manual order to use the latest close.

    demo
    costs 1 0.02% 0.04%
    paper buy 10 56
    paper sell 4 58
    paper history
    paper

Purchase | The cost of ten shares at $56 is $560 plus $1.224 in charges.
Sale | Four shares at $58 bring in $232 less $1.0928 in charges.
Cash balance | $10,000 - $561.224 + $230.9072 = $9,669.68 after rounding.
Realized result | The sale releases four tenths of the original cost. Net proceeds less $224.4896 give a profit of $6.42.
Open position | Six shares remain with a total cost basis of $336.73. Use `paper mark` after loading new prices.

## Strategy fills

With `trend.ql1` loaded, process one decision and review the last five fills.

    paper step trend 5
    paper history 5

At the latest open the previous signal can buy five shares or sell the holding. Repeating the step has no effect.

Use `paper short 5` to open a short and `paper cover 2` to buy back two shares. Close the holding before changing direction.

`paper mark` processes new bars for the active symbol. A step also processes financing and maintenance, but acts on signals only at the latest open. Other symbols retain their last marks. Use `watch 30 trend 5` for automatic steps. Press Ctrl+C to stop.

# Quotes, books and trades

A quote reports the best bid and ask. An order book gives the quantity available at each quoted price. A trade tape records completed transactions. These sources can cover different venues and time intervals.

## Estimating a fill from a snapshot

Start QuantLab in the directory extracted from the setup ZIP. The supplied files describe a small market with a best bid of $55.99 and a best ask of $56.01.

    load LAB examples/market.csv
    book examples/depth.csv
    sweep buy 300

The best ask contains only 100 shares. A market purchase of 300 shares would require three price levels if the book remained unchanged during execution.

First 100 shares | 100 x $56.01 = $5,601.00
Next 150 shares | 150 x $56.02 = $8,403.00
Last 50 shares | 50 x $56.05 = $2,802.50
Average fill | $16,806.50 / 300 = $56.0217 per share.

The book contains 500 shares on the ask side. A request for 600 leaves 100 unfilled. A sweep changes neither the snapshot nor the paper account.

## Trade direction

    tape examples/tape.csv
    add profile 8

The tape contains 130 shares classified as buyer-initiated and 50 as seller-initiated. The signed volume is 130 - 50 = 80 shares. The volume profile counts all 180 shares.

A book CSV requires side, price and size. Side is bid or ask. A tape CSV uses the same headings with buy or sell for the aggressor.

## Historical requests

    ticker AAPL
    book at 2025-01-06T15:00:00Z 10

With Databento access, this requests up to ten levels from the first update in the minute beginning at 15:00 UTC. The corresponding `tape at` request retrieves up to 1,000 trades in that minute. Files and dated snapshots stay fixed on refresh. Use `book auto` or `tape auto` to resume live requests.

# Volume profiles

A volume profile groups observations by price. Its horizontal bars share the price axis of the candles. The point of control (POC) is the midpoint of the row with the greatest traded volume.

    demo 320 42
    add profile 90 115 25 panel=vl
    add poc
    chart profile.html

The range from 90 to 115 is divided into 25 rows of width 1. The longest row spans 100 to 101 in this example. The line at 100.50 marks its midpoint.

## Range and placement

vp 24 | Use the full price range and 24 rows. The default placement is on the right.
vp 90 115 25 vr | Draw the same range on the right. Named arguments are low=90 high=115 bins=25 panel=vr.
pc | Copy the current profile settings to a line on the price chart. Run pc again to adopt changes to the profile settings.
pc 95 105 20 | Calculate a separate POC over 20 rows. The line can be used without a visible profile.
rm poc | Remove the line. Use rm profile to remove the histogram.

## Volume sources

With `source=auto`, QuantLab uses the loaded trade tape if present and the active bars otherwise. A short tape may cover only a fraction of the chart. The observation count identifies the sample size. Use `tape clear` to detach the tape.

source=tape | Each print contributes its full size to one row. Add window=50 to use the last 50 prints.
source=bars | Allocate each bar's volume in proportion to the overlap of its range with each row. A flat bar contributes to one row. Add window=50 to use the last 50 bars.
source=book | Sum resting bid and ask size in the loaded snapshot. Unfilled orders can be canceled and do not count toward a traded POC.

If two rows tie, QuantLab chooses the row nearest the midpoint of the range and then the lower price. The line summarizes the entire selected sample. Earlier bars cannot use that final value in a strategy.

# Python interface

The `quantlab1` package exposes the same session model as the shell. Run the script with the Python interpreter printed by the installer, or install the wheel into an existing Python environment with `python -m pip install` followed by the wheel path.

## Running a backtest

    from quantlab1 import Costs, Lab, demo

    lab = Lab()
    lab.load("DEMO", demo(320, 42))
    for study in ("ema5", "ema20", "rsi14"):
        lab.add(study)
    lab.level("stoploss", 95)
    lab.strategy("trend", "ema5 > ema20 and rsi14 < 70",
                 "ema5 < ema20 or close < stoploss")
    lab.costs = Costs(1, 2, 4)
    result = lab.backtest("trend", cash=10000)
    print(result.metrics)
    result.export("trend.html")

`Lab.load` selects a symbol and accepts a pandas DataFrame. The active frame, `lab.frame`, contains the original bars and the columns added by `lab.add`. The example produces the same final equity as `trend.ql1`.

The result is a Report. Its metrics attribute is a dictionary. For a backtest, `result.table` contains one row per fill. The result object remains available after another test runs.

## Data access

    lab.file("LAB", "examples/market.csv")
    lab.add("ema", 3, alias="fast")
    print(lab.frame[["close", "fast"]])
    lab.use("DEMO")

Use `lab.ticker("AAPL")` to request a provider history or `lab.refresh()` to reload the active source. The methods `lab.quote()`, `lab.book(5)` and `lab.tape()` make separate requests.

## Directory and settings

`quantlab1.catalog()` returns a mapping from study code to category and implementation. Pass `lab.custom` to include scripts in the current user's directory. Pass a directory to `Lab(home=...)` to select another location.

# Custom indicators

## Module interface

Run `paths` to locate `custom_indicators`. Each module's filename supplies its code. Choose a lowercase Python identifier distinct from built-in names, aliases and fields. QuantLab skips names beginning with an underscore.

Define `compute(df, ...)` in the module. This function must calculate the indicator from the supplied OHLC data. QuantLab forwards additional arguments from `add`.

Input | A copy of the active pandas DataFrame in ascending timestamp order. Columns include open, high, low, close, volume and the outputs of earlier studies.
Return value | A numeric pandas Series or DataFrame with the same index as df. Retain warm-up rows as NaN. For multiple outputs, use distinct column names.
Placement | The module constant PANEL defaults to 0 for a price overlay. Set PANEL = 1 for a separate plot.

## Example module

Save this module as `ohlcmean.py`. It averages the four prices on each bar, then takes the rolling mean.

    PANEL = 0

    def compute(df, window=15):
        price = (df.open + df.high + df.low + df.close) / 4
        return price.rolling(window).mean()

At the QuantLab prompt, load the module with add.

    demo
    add ohlcmean 15
    print 3
    chart unicode

The output column is `ohlcmean15`. A DataFrame with columns upper and lower would instead produce `ohlcmean15_upper` and `ohlcmean15_lower`. To load an edit, run `remove ohlcmean15` and add the study again.

## Historical calculations

QuantLab calls `compute` again when the data changes and during permutation tests. Each result at time t must depend only on observations through t. Centered windows, backfilling and negative shifts can expose later prices. The module executes with your account's permissions.

# Configuration and diagnostics

## State directory

`paths` lists the state directory, indicator and report folders, manual and active calculation engine.

Windows | %LOCALAPPDATA%\QuantLab1\state
macOS | ~/Library/Application Support/QuantLab1/state
Linux | $XDG_DATA_HOME/quantlab1 or ~/.local/share/quantlab1

The `--home DIR` option selects a directory for one invocation. Set `QUANTLAB1_HOME` to change the default. For unattended updates, append `--update` to the installer command. The `--remove` option uninstalls without a confirmation prompt. Both options preserve the state directory.

## Credentials

Enter keys at the setup prompts to keep them out of scripts and shell history. An environment variable takes precedence over the operating system keyring.

Twelve Data | TWELVE_DATA_API_KEY
Alpaca | APCA_API_KEY_ID and APCA_API_SECRET_KEY
Databento | DATABENTO_API_KEY
IBKR | TWS or Gateway socket port, client ID and data permissions

## No bars returned

Use `sources` to check that a provider supports the requested data. Run `setup` to leave Offline mode. For an intraday request, reduce the count or select a shorter date range. After a successful request, check the timestamp and provider with `request`.

## Duplicate name or unknown field

Use `show` to distinguish a study name from its output columns. For example, `remove bol20` removes a study, while a rule reads `bol20_upper`. To keep two instances of the same study, assign a different name to the second with `as`.

## Calculation engine

The native library speeds up EMA, RSI and some permutation tests. It also calculates paths and drawdowns for Monte Carlo and bootstrap runs. If the library is unavailable, QuantLab uses Python. Set `QUANTLAB1_ENGINE=python` before launch to select the portable engine. The SDK reports the active engine through `quantlab1.engine()`.
