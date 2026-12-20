## Statistics in the shell and Python SDK

Run `quantlab update` from version 1.5.0, or download **QuantLab1-1.6.0-setup.zip** and run `.\install.cmd` on Windows or `sh install.sh` on macOS or Linux.

```text
demo
add rsi14
describe returns
mean close 20
std returns 20
quantile rsi14 90% 60
corr close volume 60
rolling std returns 20
report volatility.csv
```

- **26 new commands** cover descriptive statistics, sample covariance, Pearson and Spearman correlation, regression, beta, matrices and rolling windows. Each has a two-letter shortcut. Use `h stats` for the directory.
- With symbols loaded, `corr AAPL MSFT 60` compares returns over 60 common intervals. Use `AAPL.close` and `MSFT.close` for price levels. QuantLab matches price timestamps before calculating returns.
- Rolling expressions such as `define baseline = mean(close,20)` work in strategies. The existing `stats` command and `Lab.stats()` remain available.
- In Python, import `stats` from `quantlab1` or use `Lab.stat`, `Lab.describe`, `Lab.regress`, `Lab.matrix` and `Lab.rolling`.
- The installer includes `examples/statistics.ql1`. See chapter 5 and appendices B.4 and B.5 of the [manual](https://github.com/arkonique/quantlab/releases/download/v1.6.0/QuantLab1-Manual.pdf).

[Windows, macOS and Linux verification](https://github.com/arkonique/quantlab/actions/runs/50674098122)