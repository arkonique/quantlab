"""Run with reportlab and pandas installed to regenerate the packaged manual."""
from pathlib import Path
import runpy
import sys
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from core.indicators import discover_all
from core.indicators.base import Indicator

discover_all()
groups = runpy.run_path(str(ROOT/"quantlab1/commands.py"))["GROUPS"]
out = ROOT/"quantlab1/QuantLab1-Manual.pdf"
pdf = Canvas(str(out),pagesize=(612,792),invariant=1)
pdf.setTitle("QuantLab 1 | Terminal and Python manual")
pdf.setAuthor("QuantLab 1")
ink,gray,teal,pale = "#122F44","#466076","#007D72","#EDF5F5"
page = 0


def line(x,y,text,size=11,font="Helvetica",color=ink):
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font,size)
    assert pdf.stringWidth(text,font,size)+x<=581,(text,x)
    pdf.drawString(x,792-y,text)


def start(title,section):
    global page,y
    if page:
        assert y<=755,(page,y)
        pdf.showPage()
    page += 1
    pdf.bookmarkPage(str(page))
    pdf.addOutlineEntry(title,str(page))
    line(44,44,"QUANTLAB   /   01",11,"Helvetica-Bold",teal)
    line(391,44,section.upper(),9,"Helvetica-Bold",gray)
    line(44,95,title,26,"Helvetica-Bold")
    pdf.setStrokeColor(HexColor("#CCDCDF"))
    pdf.line(44,674,568,674)
    pdf.line(44,49,568,49)
    line(44,765,"TERMINAL   +   PYTHON     /     1.2",9,"Helvetica-Bold",gray)
    line(545,765,f"{page:02}",10,"Helvetica-Bold",teal)
    y = 142


def heading(title):
    global y
    line(44,y,title,14,"Helvetica-Bold",teal)
    y += 21


def para(text):
    global y
    for row in simpleSplit(text,"Helvetica",11,518):
        line(44,y,row)
        y += 15
    y += 11


def code(text):
    global y
    rows = text.strip().splitlines()
    pdf.setFillColor(HexColor(pale))
    pdf.roundRect(44,792-y-15*len(rows)-1,524,15*len(rows)+15,6,stroke=0,fill=1)
    for row in rows:
        line(56,y+3,row,10.4,"Courier-Bold")
        y += 15
    y += 26


def link(title,url):
    global y
    line(44,y,title,11,"Helvetica-Bold",teal)
    pdf.linkURL(url,(44,792-y-3,550,792-y+11),relative=0)
    y += 25


start("From the first command to a report","Quick start")
heading("Install for your account")
para("Extract the setup ZIP and run one of these commands from its folder. Setup downloads and verifies private Python if needed, installs packages from PyPI, updates your user PATH and opens the provider menu. Internet access is required.")
code("Windows PowerShell or CMD     .\\install.cmd\nmacOS or Linux                sh install.sh")
para("Open a new terminal. Type quantlab to open the shell. Paste the commands below and press Enter, or run quantlab --example for an offline lesson. The ql1 and quantlab1 launchers also work.")
heading("Run a first experiment")
code("""demo
i ema:5
add ema20
add stoploss 95
strategy trend
  buy if crossup(ema5, ema20)
  sell if crossdown(ema5, ema20) or close < stoploss
end
costs 1 2 4
bt trend 10000
report
chart""")
para("Use Tab to complete commands and the up arrow for history. Enter help for the full reference, help risk for a topic, and help ema for parameter names. The following pages also appear in the PDF bookmarks.")
heading("Save a lesson")
para("Save commands in a UTF-8 file such as class.ql1. Run ql1 class.ql1 to keep working after it finishes. Use ql1 --batch class.ql1 for unattended runs. Separate commands with newlines or semicolons. A # starts a comment outside quotes. Quote paths containing spaces.")
start("Choose a feed","Data and privacy")
heading("Provider setup")
para("Run setup again to change the default. The installer shows links and hides your input. Credentials go into the operating system keyring. An environment variable takes priority. Leave the key prompt blank to use an existing secret.")
para("Yahoo supplies historical bars through yfinance with automatic price adjustment. Offline uses your files or demo. Neither needs a key. Twelve Data uses TWELVE_DATA_API_KEY and the time_series endpoint. Its response can contain fewer bars than requested.")
link("Open the Twelve Data key dashboard","https://twelvedata.com/account/api-keys")
para("Alpaca uses APCA_API_KEY_ID and APCA_API_SECRET_KEY. Pick iex or sip to match your US equity subscription. Use quote for the latest top bid and ask. A top quote represents one level per side. The book command accepts depth snapshots separately.")
link("Read Alpaca's key and market data guide","https://docs.alpaca.markets/us/docs/getting-started-with-alpaca-market-data")
link("Read Coinbase's public product book reference","https://docs.cdp.coinbase.com/api-reference/exchange-api/rest-api/products/get-product-book")
heading("Refresh a chart")
code("""tAAPL:5m:250
add vwap
chart
watch 30""")
para("The linked browser chart checks a small local revision file. Each successful refresh updates the existing chart. Ctrl+C ends polling. Saved chart files are snapshots. Use ascii or unicode for a terminal chart. Watch consumes requests under your subscription.")
para("Check the last timestamp and source with req. A provider may return delayed or partial bars. Timestamps with time zones convert to UTC. Set periods for your trading calendar before annualizing. Price adjustments, history, volume and date boundaries vary by provider.")
heading("Engine and files")
para("Check paths or quantlab1.engine(). Native builds accelerate standard EMA, Wilder RSI and compatible permutation tests. Set QUANTLAB1_ENGINE=python to force the portable backend.")
para("Use paths to locate reports and custom_indicators. State lives under LocalAppData on Windows, Application Support on macOS or XDG data on Linux. Set QUANTLAB1_HOME for a separate classroom profile. Keep secrets out of history and scripts.")
start("Find market depth","Market data")
heading("Start without an account")
para("Press Enter on a fresh installation for Yahoo and public Coinbase data. Choose 4 for offline use. Without stock depth permissions, use quote for the reported bid and ask, book FILE.csv for your own depth, or run examples/liquidity.ql1 for a synthetic example.")
code("""sources
tBTC-USD
book 5
tape
add profile""")
heading("Choose the search order")
para("Enter 5,6,1 in setup to try IBKR, Databento and Yahoo in order. The installer adds only selected optional SDKs. Other saved credentials and public feeds are fallbacks. The first usable source wins. Short counts or shallow depth trigger a search for a longer sample. Each result comes from one feed.")
para("Use r or watch to renew live snapshots. Files and historical depth stay pinned until replaced. Use book auto to switch back. The tape replaces bars as the sample for the volume profile. Use tape clear to detach it.")
heading("IBKR stock data")
para("Sign in to TWS or Gateway, enable socket access and Read-Only API, then match your port and choose an unused positive client ID. TWS defaults to 7497 for paper and 7496 for live. Gateway uses 4002 and 4001. Stock depth requires the relevant permissions. Paper orders stay in QuantLab.")
link("Check IBKR market data requirements","https://www.interactivebrokers.com/docs/market-data/requirements")
heading("Databento Nasdaq history and live access")
para("Use DATABENTO_API_KEY. Nasdaq history includes 1m, 1h and 1d bars. Setup starts with a $0 estimated limit per historical request. A higher limit can incur costs on every refresh and fallback. Enable live access only with a subscription. Historical lookups use the first quote or depth event, or up to 1,000 trades, in the next minute.")
link("Get a Databento key","https://databento.com/portal/keys")
code("""tAAPL
book at 2025-01-06T15:00:00Z 10""")
for title,rows in groups.items():
    start(title,"Command reference")
    for syntax,description in rows:
        line(44,y,syntax,10.8,"Courier-Bold",teal)
        y += 16
        for chunk in simpleSplit(description,"Helvetica",10.4,504):
            line(53,y,chunk,10.4)
            y += 14
        y += 13
    if title=="Variables":
        heading("Reuse a value")
        code("""define var1 = 3.2
define enabled = true
define ticker_name = "AAPL"
define lengths = [5, 10, 15]
define doubled = lengths * 2
define avg = mean(lengths)
define label = "Lesson 1"
define settings = {"entry": 56, "stop": 52}
vars""")
        para("Numbers, quoted text, true, false and null are scalars. Numeric lists and vec(1,2,3) create vectors with elementwise arithmetic. Vector reductions include mean, sum, std, min and max. Other lists, tuples and dictionaries can hold mixed values.")
        heading("Calculate a series")
        code("""demo
define fast = 5
add ema $fast
add ema20
define spread = ema5 - ema20
vars spread""")
        para("Use $name to substitute a command argument at entry time. In conditions use the bare variable name. Series formulas recompute against the current bars. A literal vector is positional and must match the bar count for comparisons. Store definitions in a script to reuse them.")
    if title=="Getting around":
        heading("From the operating system terminal")
        code("""quantlab [FILE.ql1] [-c "commands"] [--batch]
ql1 --example
ql1 --setup
ql1 --home "classroom" --batch -c "demo; i sma:10; p"
ql1 --help""")
        heading("Paste several commands")
        para("Paste a block at the prompt and press Enter. Blank lines and comments are allowed. If a line fails, the shell shows its number and stops the remaining commands. Use cancel to discard an unfinished strategy.")
        para("A failed script stops at the first error with the file and line number. Earlier commands remain in the session. Batch mode returns a nonzero exit code on failure. The --home option isolates settings, scripts and paper transactions.")
    if title=="Research and reports":
        heading("Read the exports")
        para("Each test updates its own HTML file under reports. Use report FILE before running another test to preserve a named copy. HTML contains interactive plots and up to 200 detail rows. PDF and image exports show charts and metrics. Use CSV for the full detail table.")
start("Indicator catalog","Built-in studies")
extra = {"atr":"Average True Range","rv":"Annualized rolling volatility","zscore":"Rolling price z-score",
         "momentum":"Simple lookback return","priorhigh":"Previous window high"}
rows = sorted([(k,v.name) for k,v in Indicator._registry.items()]+list(extra.items()))
for i,(key,name) in enumerate(rows):
    x = 44+266*(i//18)
    top = 142+(i%18)*20
    line(x,top,key,10,"Courier-Bold",teal)
    line(x+64,top,name,10)
y = 516
heading("Parameter and field names")
para("Use il to discover scripts, help bol to inspect arguments and show to see actual output names. Aliases include vwap for vwa, bb and bollinger for bol, and mom for momentum. VWAP uses cumulative typical-price volume over loaded bars.")
code("""i bol:20,mult=2.5
add ema 10 as fast
add macd
show
define upper_gap = close - bol20_upper""")
para("A pivot high or low appears after its right-hand confirmation bars. The priorhigh study excludes the current high. Warm-up values may be missing.")
start("Read the test results","Methods")
heading("Signals and timing")
para("Use open, high, low, close, volume or o, h, l, c, v. Operators include + - * /, < <= > >= = == !=, parentheses, and, or. lag(close, 1) accesses the previous close. crossup(a,b) requires a > b now and a <= b previously. crossdown reverses that test.")
para("A backtest reads completed bars and fills at the next open. A stoploss line is a reference for your conditions. A close-based exit can fill well past the level. Positions are long only. Open holdings are marked at the last close. Costs apply on executed orders.")
heading("Risk example from the class")
code("""costs 0 0 0
risk 3000 30 56 52 64
costs 1 2 4
risk 3000 30 56 52 64""")
para("Before expenses, the $4 stop distance allows seven shares on a $30 budget, risking $28 for a planned $56 gain. The second run adds a $1 order fee, 2 basis points of slippage per side and half of the 4 basis point spread per fill. The share limit also checks available cash.")
heading("Backtest and walk-forward")
para("Buy and hold uses the same dates, starting capital, whole shares and entry expenses. Gross equity adds fees and friction back on identical fills. Net equity includes these costs. Sharpe uses zero risk-free return. Expectancy averages completed trade P&L. Walk compares rules in training windows, then starts each test flat and reports the mean across folds.")
heading("Three ways to simulate")
para("Monte Carlo uses geometric Brownian motion with annual drift and volatility in decimals. Bootstrap samples observed returns with replacement. Moving blocks stay within the sample. Circular blocks may wrap across its ends. P05 and P95 are path percentiles. Results depend on the model, history and seed.")
para("Permutation shuffles close returns without replacement, keeping relative OHLC and volume together. It reruns the same rules and compares net return. The one-sided p-value is (1 + scores at least as high) / (1 + shuffles). This assumes exchangeability. Selecting rules after viewing outcomes can bias results.")
start("Extend QuantLab","Python SDK")
heading("Write a custom study")
para("Run paths. Copy _example.py to medianline.py in custom_indicators. Edit the copy, save it and enter add medianline 15. Use remove medianline15 before re-adding an edited script. An underscore prefix keeps templates out of discovery.")
code("""PANEL = 0

def compute(df, window=15):
    return df.close.rolling(window).median()""")
para("Return a Series or a DataFrame with the original datetime index. Set PANEL = 1 for a separate subplot. The shell runs these scripts as Python with your account permissions. Use trusted code and ensure the calculation never looks ahead.")
heading("Use the same session from Python")
para("Use the interpreter printed by the installer or install the wheel into your existing environment with python -m pip install followed by the wheel path.")
code("""from quantlab1 import Lab, Costs, demo, monte_carlo

lab = Lab()
lab.load("DEMO", demo(), source="Synthetic")
lab.add("ema", 20)
lab.define("limit", "0.98 * ema20")
lab.strategy("trend", "close > ema20", "close < limit")
lab.costs = Costs(fee=1, slippage=2, spread=4)
result = lab.backtest("trend", cash=10000)
print(result.metrics)
result.export("trend.html")
lab.block_bootstrap(block=5).export("paths.pdf")
lab.permutation("trend", runs=50).export("null.png")
monte_carlo(.08, .20).export("mc.html")""")
para("Use lab.ticker('AAPL') to request configured bars, lab.refresh() to reload, or lab.file('LAB', 'market.csv') for a local file. Use lab.frame to read OHLCV and study columns. Paper orders share the local account with the shell.")
assert y<=755,y
pdf.save()
print(out,page,"pages")
