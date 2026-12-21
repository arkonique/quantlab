"""Build the command appendix, user's guide and indicator reference.

Requires reportlab, numpy and pandas. Run python tools/manual.py from a checkout.
The guide uses one H1 per topic, H2 subheads, indented samples and key | value rows.
"""
from collections import defaultdict
from io import BytesIO
import inspect
import math
from pathlib import Path
import re
import runpy
import sys
from textwrap import dedent

import numpy as np
import pandas as pd
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT/"tools"
sys.path.insert(0, str(ROOT))
commands = runpy.run_path(str(ROOT/"quantlab1/commands.py"))
studies = runpy.run_path(str(ROOT/"quantlab1/studies.py"))
catalog = studies["catalog"]()
groups = commands["GROUPS"]
guide = (TOOLS/"guide.md").read_text(encoding="utf8").strip()
chapters = [chunk.split("\n", 1) for chunk in re.split("^# ", guide, flags=re.M)[1:]]
notes = (TOOLS/"indicator_notes.txt").read_text(encoding="utf8").splitlines()
definitions = dict(row.split(" ", 1) for row in notes)
assert len(notes) == len(catalog) and definitions.keys() == catalog.keys(), definitions.keys() ^ catalog.keys()

# Each item in this table describes a category, never an individual study.
categories = {
    "candles": ("Candlestick patterns", "Candle bodies, wicks, gaps and reversals",
        "A pattern is recorded on its last bar. Zero means no match. A match is 1 for a bullish or unsigned pattern and -1 for a bearish pattern. These are geometric tests. Only patterns that specify a preceding trend test for one."),
    "intraday": ("Intraday", "Session levels, opening ranges and daily VWAP",
        "A day begins at the first bar of a new date in the normalized timestamps. Zoned timestamps convert to UTC. A three-bar opening range needs three observations on the same date."),
    "liquidity": ("Liquidity", "Trading activity and estimated spreads",
        "These estimates use bar data. A quote or order book supplies observed bid and ask prices. The units differ across measures, particularly between absolute and fractional spreads."),
    "momentum": ("Momentum", "Price changes, persistence and oscillators",
        "A rise from 100 to 110 gives a change of 10, a return of 0.10 and a rate of change of 10%."),
    "price": ("Price", "Price transforms, ranges and support levels",
        "The current bar is included in a trailing range unless the definition specifies a previous window or period. Levels that require later confirmation first appear on the confirmation bar."),
    "risk": ("Risk", "Drawdowns, downside risk and return ratios",
        "Drawdowns and one-bar losses are fractions unless the indicator specifies a percentage. Annualized ratios use the periods argument of the indicator. Use 252 for daily bars on a 252-session calendar."),
    "statistics": ("Statistics", "Rolling distributions, dependence and regression",
        "Regression studies fit price against equally spaced bar numbers. A slope is measured in price units per bar, regardless of the elapsed clock time between observations."),
    "trend": ("Trend", "Moving averages, trend strength and direction",
        "Use the price-scale averages as chart overlays. Directional studies distinguish the direction of a move from its strength. For example, ADX can rise in a falling market."),
    "volatility": ("Volatility", "True range, volatility estimates and channels",
        "Range measures are in price units unless marked as percentages. Annualized estimates use their own periods argument. For comparable results use the same bar interval, lookback and annualization factor."),
    "volume": ("Volume", "Volume averages, money flow and accumulation",
        "These studies use the volume field supplied with each bar. If volume is missing, the loader inserts zeros. A ratio with a zero denominator may have no value. For volume grouped by price, see the Volume profiles chapter."),
}
by_group = defaultdict(list)
for key, (group, factory) in sorted(catalog.items()):
    by_group[group].append(key)
assert set(categories)==set(by_group)
pages = {}
for group, keys in by_group.items():
    count = math.ceil(len(keys)/14)
    pages[group] = [keys[round(i*len(keys)/count):round((i+1)*len(keys)/count)] for i in range(count)]

# Destinations and page numbers come from the same plan as the body and bookmarks.
appendix = [*groups,"Startup options and aliases"]
titles = [title for title,_ in chapters]
plan = ["Contents",*titles,"Indicator directory"]
for key, (title,_,_) in categories.items():
    plan += [title]*len(pages[key])
plan.extend(appendix)
assert not set(titles).intersection(appendix), "Guide and command headings must have distinct link targets"
dest = {title:plan.index(title)+1 for title in set(plan)}
out = ROOT/"quantlab1/QuantLab1-Manual.pdf"
buffer = BytesIO()
pdf = Canvas(buffer, pagesize=(612,792), invariant=1)
pdf.setTitle("QuantLab 1 | User's guide and reference")
pdf.setAuthor("QuantLab")
ink, muted, teal, pale, rule = "#142E40","#445F70","#00685E","#EFF6F5","#C8D8DC"
regular, bold, mono, heavy = "Helvetica","Helvetica-Bold","Courier","Courier-Bold"
page = 0
y = 0


def line(x, top, text, size=11, font=regular, color=ink, right=564):
    assert x + pdf.stringWidth(text,font,size) <= right+.5, (page, text, x, right)
    pdf.setFillColor(HexColor(color))
    pdf.setFont(font,size)
    pdf.drawString(x,792-top,text)


def bar(top, color=rule, x=48, end=564):
    pdf.setStrokeColor(HexColor(color))
    pdf.setLineWidth(.6)
    pdf.line(x,792-top,end,792-top)


def link(x, top, text, title, size=10, font=bold, right=564):
    line(x,top,text,size,font,teal,right)
    pdf.linkRect("",str(dest[title]),(x,789-top,x+pdf.stringWidth(text,font,size),795-top+size),
                 relative=0,thickness=0)


def start(title, label, section, *, root=None, subtitle=""):
    global page,y
    if page:
        assert y <= 750,(page,y)
        pdf.showPage()
    page += 1
    assert plan[page-1]==title, (page,title)
    pdf.bookmarkPage(str(page))
    if root:
        pdf.bookmarkPage(root)
        pdf.addOutlineEntry(root,root,level=0)
    if title not in ("Contents","Indicator directory") and dest[title]==page:
        pdf.addOutlineEntry(f"{label}   {title}",str(page),level=1)
    line(48,36,"QuantLab 1",13,bold)
    line(138,36,"User's guide and reference",10,regular,muted)
    line(564-pdf.stringWidth(section,bold,10),36,section,10,bold,teal)
    bar(48,teal)
    if title==appendix[0]:
        label,title = "B","Command reference"
    if label:
        line(48,87,label,17,bold,teal,111)
    line(114 if label else 48,87,title,25,"Times-Bold")
    if subtitle:
        line(564-pdf.stringWidth(subtitle,mono,9.5),86,subtitle,9.5,mono,muted)
    bar(747)
    link(48,768,"Commands",appendix[0])
    link(140,768,"Guide contents","Contents")
    link(253,768,"Indicator directory","Indicator directory")
    line(535,768,str(page),11,bold)
    y = 117


body = ParagraphStyle("Body",fontName=regular,fontSize=10.9,leading=14.8,
                      textColor=HexColor(ink),splitLongWords=False)


def para(text):
    global y
    assert text.count("`")%2==0
    parts = escape(text).split("`")
    rich = "".join(f'<font name="Courier-Bold" size="9.8" color="{teal}">{s}</font>'
                   if i%2 else s for i,s in enumerate(parts))
    p = Paragraph(rich,body)
    _,height = p.wrap(516,792)
    p.drawOn(pdf,48,792-y-height+11)
    y += height+9


def heading(text):
    global y
    line(48,y+2,text,13,bold,teal)
    y += 23


def code(text):
    global y
    rows = text.splitlines()
    pdf.setFillColor(HexColor(pale))
    pdf.rect(48,792-y-14*len(rows)+1,516,14*len(rows)+13,stroke=0,fill=1)
    pdf.setFillColor(HexColor(teal))
    pdf.rect(48,792-y-14*len(rows)+1,2,14*len(rows)+13,stroke=0,fill=1)
    for row in rows:
        line(61,y+3,row,10.4,mono)
        y += 14
    y += 18


urls = {"Twelve Data":"https://twelvedata.com/account/api-keys",
        "Alpaca":"https://docs.alpaca.markets/us/docs/getting-started-with-alpaca-market-data",
        "Databento":"https://databento.com/portal/keys",
        "IBKR":"https://www.interactivebrokers.com/docs/market-data/requirements"}


def table(rows):
    global y
    width = max(106, max(pdf.stringWidth(k,bold,10.4) for k,_ in rows)+18)
    for key, detail in rows:
        bar(y-12)
        line(48,y,key,10.4,bold,teal)
        if key in urls:
            pdf.linkURL(urls[key],(48,789-y,48+width,804-y),relative=0)
        for row in simpleSplit(detail,regular,10.5,515-width):
            line(48+width,y,row,10.5)
            y += 14
        y += 10
    y += 4


def guide_page(content):
    # Keep blank lines inside samples. A new paragraph outside a sample ends it.
    content = re.sub(r"^(    .*)\n\n(?=    )", r"\1\n    \n", content.strip("\n"), flags=re.M)
    blocks = content.split("\n\n")
    for block in blocks:
        if block.startswith("## "):
            heading(block[3:])
        elif block.startswith("    "):
            code(dedent(block))
        elif " | " in block:
            table([row.split(" | ",1) for row in block.splitlines()])
        else:
            para(block)


start("Contents","","User's guide",root="User's guide")
for number,title in [*[(str(i),t) for i,t in enumerate(titles,1)], ("A","Indicator directory"), ("B",appendix[0])]:
    bar(y-11)
    line(48,y+5,number,11,bold,muted)
    link(89,y+5,"Command reference" if number=="B" else title,title,11.4)
    line(535,y+5,str(dest[title]),11,bold)
    y += min(28,530//(len(titles)+2))
y += 10
para("Chapters 1 and 2 use simulated prices and require no data subscription. The script in chapter 2 supplies the strategy used in the backtest and resampling examples. The examples directory in the setup archive contains the market, order book and trade files.")
for index,(title,content) in enumerate(chapters,1):
    start(title,str(index),"User's guide")
    guide_page(content)


start("Indicator directory","A","Indicator reference",root="Appendix A. Indicator reference")
para(f"The {len(catalog)} built-in studies are listed by code within each category. Entries include default parameters and field names for multi-column results.")
line(48,y,"Category",10,bold,muted)
line(180,y,"Coverage",10,bold,muted)
line(461,y,"Studies",10,bold,muted)
line(524,y,"Pages",10,bold,muted)
y += 21
for key,(title,summary,_) in categories.items():
    bar(y-11)
    link(48,y+4,title,title,10.4,bold,176)
    line(180,y+4,summary,10.25,regular,ink,455)
    line(472,y+4,str(len(by_group[key])),10.5)
    first, last = dest[title], dest[title]+len(pages[key])-1
    link(524,y+4,str(first) if first==last else f"{first}-{last}",title,10.5)
    y += 28
y += 8
heading("Reading an entry")
code("il trend\nhelp i di\nadd di 14\nshow")
para("The study code `di` denotes the directional indicators. Both `add di window=14` and `add di 14` create `di14_plus` and `di14_minus`. The entry lists the field suffixes plus and minus.")
para("With `add di`, the fields are `di_plus` and `di_minus`. A single-output study uses its own name as the field. Use `help i CODE` for all optional arguments and `show` for the current column names.")
heading("Other entries in the shell")
para("The shell also lists custom scripts and two chart layers. The `profile` and `poc` commands draw volume by price and its point of control. They have no per-bar output column.")
link(48,y,"Volume profiles","Volume profiles")
link(180,y,"Custom indicators","Custom indicators")


def details(key, bars):
    _, factory = catalog[key]
    params = []
    for name,p in inspect.signature(factory).parameters.items():
        if name in ("df","column","adjust","min_periods","ddof") or name.endswith("_col"):
            continue
        if p.default is not None:
            params.append(f"{name}={p.default}")
    columns = studies["Study"](None,key).apply(bars).columns
    suffixes = ", ".join(c[len(key)+1:] for c in columns) if len(columns)>1 else ""
    return factory.name,"  ".join(params),suffixes


# Determine names from the actual outputs, including legacy class-based studies.
rng = np.random.default_rng(42)
close = 100 + np.cumsum(rng.normal(0,.3,320))
bars = pd.DataFrame(dict(open=close-.1, high=close+.5, low=close-.5, close=close,
                         volume=rng.integers(100,5000,len(close))),
                    index=pd.date_range("2023-01-01",periods=len(close)))
for index,(group,(title,_,intro)) in enumerate(categories.items(),1):
    for part,keys in enumerate(pages[group]):
        span = f"{keys[0]} - {keys[-1]}"
        start(title,f"A.{index}","Indicator reference",subtitle=span)
        if not part:
            para(intro)
        entries = [(k,*details(k,bars)) for k in keys]
        heights = [33+12*bool(params or fields)+12*bool(params and fields and
                   pdf.stringWidth(params+"    Fields  "+fields,mono,9.2)>493) for _,_,params,fields in entries]
        bottom = 710 if "fitp" in keys else 731
        padding = min(11,(bottom-y-sum(heights))/len(keys))
        assert padding>=0,(page,padding)
        for (key,name,params,fields),height in zip(entries,heights):
            bar(y-7)
            line(48,y+7,key,10.9,heavy,teal,148)
            line(149,y+7,name,10.9,bold)
            line(48,y+21,definitions[key],10.35)
            if params:
                line(48,y+34,params,9.2,mono,muted)
            if fields:
                offset = pdf.stringWidth(params+"    ",mono,9.2) if params and height==45 else 0
                line(48+offset,y+(46 if height==57 else 34),"Fields  "+fields,9.2,mono,muted)
            y += height+padding
        if group=="liquidity":
            y += 15
            heading("Spread units")
            para("A Roll spread of 0.05 represents five cents on a dollar-denominated stock. A Corwin-Schultz value of 0.05 represents 5% of price. The Roll estimate is undefined when successive price changes have positive covariance.")
            code("demo\nadd rollspread 20\nadd csspread 20\nprint 3")
        if "fitp" in keys:
            y += 13
            line(48,y,"Da, Gurun and Warachka, Frog in the Pan: Continuous Information and Momentum, equation 1.",9.6,regular,teal)
            pdf.linkURL("https://academicweb.nd.edu/~zda/Frog.pdf#page=7",(48,789-y,505,804-y))

for i,(title,entries) in enumerate(groups.items(),1):
    start(title,f"B.{i}","Command reference",root="Appendix B. Command reference" if i==1 else None)
    if i==1:
        para("`sl 95` and `add stoploss 95` are equivalent. Uppercase words are arguments, brackets mark optional values and | separates alternatives.")
        count = math.ceil(len(appendix)/2)
        for j,category in enumerate(appendix):
            x = 48+261*(j//count)
            link(x,y+17*(j%count),f"B.{j+1}   {category}",category,10.3,bold,x+255)
        y += 17*count+10
        heading("B.1   "+title)
    line(48,y,"Short",10,bold,muted)
    line(108,y,"Syntax",10,bold,muted)
    y += 7
    # Related forms of the same command stay together.
    rows = sorted(entries,key=lambda row:row.command.split()[0])
    descriptions = [simpleSplit(row.description,regular,10.3,455) for row in rows]
    extra = sum(len(d)-1 for d in descriptions)*12
    step = min(46,(733-y-extra)/len(rows))
    assert step >= 33,(page, step)
    for row,description in zip(rows,descriptions):
        bar(y)
        line(48,y+14,row.short,11,heavy,teal)
        line(108,y+14,row.usage,10.6,heavy)
        for j,text in enumerate(description):
            line(108,y+27+j*12,text,10.3)
        y += step+(len(description)-1)*12
    bar(y)
    if i==3:
        y += 17
        para("After `add resistance 116 ceiling`, refer to the level as `ceiling`. Reusing the name moves the line.")
    if title=="Dependence and rolling statistics":
        y += 20
        para("Rolling functions include mean, median, min, max, sum, std, variance, skew, kurtosis, zscore, corr, cov and beta. For example, `rolling corr close volume 20` uses 20 bars per window.")
        para("Use `report` for HTML or `report FILE` for CSV, PDF or an image. Matrix and rolling CSV files include row labels. A scalar calculation exports a single row.")
    if title=="Costs and margin":
        y += 22
        para("Write rates with a % sign or a bps suffix. A bare rate triggers a warning. For example, `interest 6` means 6%. In positional `costs` commands only, bare slippage, spread and commission are basis points. Older Monte Carlo and risk inputs retain their fractional units.")
    if title=="Risk and testing":
        y += 24
        para("Block length comes third in `bootstrap` and first in `blockboot`.")
    if title=="Charts and files":
        y += 24
        heading("File formats")
        table([("Chart","HTML, PDF, PNG or JPG. The HTML snapshot contains the interactive chart."),
               ("Report","HTML, PDF, PNG, JPG or CSV. CSV requires a nonempty detail table."),
               ("Data","CSV, XLSX, HTML, JSON, JSONL, Markdown or pickle. Parquet and Feather require pyarrow.")])

start(appendix[-1],f"B.{len(appendix)}","Command reference")
para("Aliases for `quantlab` include `quantlab1` and `ql1`. Run `quantlab update` to install the latest stable release.")
code('quantlab [FILE.ql1] [OPTIONS]\nquantlab -b -c "demo; add ema20; print 3"')
table([
    ("-b, --batch","Run without viewers and exit. Errors return a nonzero status."),
    ("-c, --command","Execute a quoted string of commands after the script, if supplied."),
    ("-e, --example","Run the bundled demonstration before any script or command."),
    ("-H, --home DIR","Use DIR for settings, scripts, history, reports and the paper account."),
    ("-h, --help","Print the startup options and exit."),
    ("--no-update","Skip the startup check for this session."),
    ("--updates MODE","Set off, notify or auto and exit. Use ask for the menu."),
    ("-s, --setup","Configure providers and exit. Inside the shell, setup returns to the prompt."),
])
heading("Alternative command forms")
table([
    ("?  /  quit  /  let", "help  /  exit  /  define"),
    ("ls  /  req  /  ch", "list  /  request  /  chart"),
    ("boot  /  perm", "bootstrap  /  permutation"),
    ("bboot  /  boot block", "blockboot"),
    ("dashboard", "report"),
    ("add t SYMBOL", "ticker SYMBOL. The form add ticker SYMBOL is also accepted."),
    ("tFAKE:FILE", "load FAKE FILE"),
    ("add indicator SPEC", "indicator SPEC or add i SPEC"),
    ("i list  /  i current", "indicators  /  show. The forms i active, i show and i added also list active studies."),
    ("i rm  /  i clear", "remove  /  clear. Aliases include i remove, i del, i delete and i reset."),
    ("add sl  /  add tp", "add stoploss  /  add target. Other spellings include add stop and add takeprofit."),
    ("add vp  /  add book", "profile  /  book. The forms add volume profile and add order book are equivalent."),
])

assert page==len(plan) and y<=750
pdf.save()
out.write_bytes(buffer.getvalue())
print(out,page,"pages")
