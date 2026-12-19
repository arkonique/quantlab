## Install or upgrade

Download **QuantLab1-1.4.0-setup.zip** and extract it. From the extracted folder, run `.\install.cmd` on Windows or `sh install.sh` on macOS and Linux. Setup needs internet access and can install a private Python runtime. To skip provider setup on an upgrade, append `--no-setup`.

Open a new terminal and type `quantlab`. For a complete offline backtest, run `quantlab examples/margin.ql1` from the extracted folder.

## Short selling and margin

- Write long, short or two-sided strategies with `long if`, `exit long if`, `short if` and `cover if`. Existing `buy if` and `sell if` rules still work.
- Use `paper short 5`, `paper cover 2` and `paper mark` to manage simulated shorts. Use `risk short 3000 1% 56 60 48` to size a short with a $30 loss budget before financing.
- Backtests, walk-forward tests and permutation tests apply the same margin and financing rules. Backtest reports for these strategies include long and short results, interest, stock borrow fees and forced exits.

## Cost settings

```text
fee 1
slippage 0.02%
spread 0.04%
commission 0.01%
leverage 3
margin maintenance 25%
interest 6%
borrow 2%
```

Type `costs` to inspect the settings or `costs reset` for zero costs, 1x leverage and 25% maintenance. You can also set several values together, for example `costs fee=1 interest=6% borrow=2%`.

A rate without a suffix triggers a warning showing the interpreted value. The old positional form `costs 1 2 4` keeps its basis-point units for slippage and spread. In Python, `Costs` takes execution rates in basis points and annual financing rates and maintenance as decimal fractions.

## Simulation assumptions

QuantLab checks maintenance at each open and close. It does not simulate intrabar margin calls. Interest and borrow fees accrue at held closes using `periods` per year. Paper holdings persist across sessions. Reapply cost settings after a restart before processing new bars.

## SDK and verification

Install the attached wheel with `python -m pip install quantlab1-1.4.0-py3-none-any.whl` in Python 3.11 or later. The [installer checks](https://github.com/arkonique/quantlab/actions/runs/50465340827) cover Windows, macOS and glibc Linux on x86-64 and ARM64. **SHA256SUMS.txt** covers the installer, SDK wheel and 51-page manual.
