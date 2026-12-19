from quantlab1 import Lab, Costs, demo, monte_carlo

lab = Lab()
lab.load("DEMO", demo(), source="Synthetic")
lab.add("ema", 20)
lab.add("rsi", window=14)
lab.level("stoploss", 90)
lab.strategy("trend", buy="close > ema20 and rsi14 < 70",
             sell=["close < ema20", "close < stoploss"])
lab.costs = Costs(fee=1, slippage=2, spread=4)
result = lab.backtest("trend", cash=10_000)
print(result.metrics)
result.export("trend.html")
lab.permutation("trend", runs=50).export("randomization.pdf")
lab.block_bootstrap(block=5).export("bootstrap.png")
monte_carlo(.08, .20).export("paths.html")
