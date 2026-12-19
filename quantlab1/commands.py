"""Shell dispatch, completion, help and the printed command appendix share these rows."""
from itertools import takewhile
from textwrap import fill, indent
from typing import NamedTuple


class Entry(NamedTuple):
    short: str
    usage: str
    description: str

    @property
    def command(self):
        # Arguments are uppercase. A shortcut replaces all the leading literal words.
        return " ".join(takewhile(str.islower, self.usage.split()))


GROUPS = {
    "Shell and variables": [
        Entry("h", "help [TOPIC]", "List commands. Use help TOPIC for a command or shortcut and help i CODE for a study."),
        Entry("n", "manual", "Open the PDF manual. In batch mode, print its location."),
        Entry("su", "setup", "Select providers, set their priority and enter credentials."),
        Entry("pa", "paths", "List the data directories, manual location and active calculation engine."),
        Entry("j", "run FILE.ql1", "Execute a file in the current session. Resolve relative paths from the file's directory."),
        Entry("q", "exit", "End the session. Unsaved definitions and loaded data are discarded."),
        Entry("d", "define NAME = VALUE", "Bind a name to a value or a formula evaluated against the active symbol."),
        Entry("v", "vars [NAME]", "Display one variable or all variables. Series display the last five values."),
        Entry("ud", "undef NAME", "Delete a variable."),
    ],
    "Prices and returns": [
        Entry("m", "demo [BARS] [SEED]", "Generate BARS simulated daily observations for DEMO. Defaults to 320 bars and seed 42."),
        Entry("f", "load SYMBOL FILE", "Read a CSV or XLSX file and make SYMBOL active."),
        Entry("t", "ticker SYMBOL[:INTERVAL[:COUNT]]", "Fetch a symbol and make it active. Defaults to 250 daily bars."),
        Entry("t", "ticker SYMBOL:START:END[:INTERVAL]", "Fetch bars between ISO dates, e.g. t AAPL:2025-01-02:2025-02-01:1d."),
        Entry("l", "list", "List loaded symbols, bar counts and sources. An asterisk marks the active symbol."),
        Entry("u", "use SYMBOL", "Select a loaded symbol and restore its chart."),
        Entry("so", "sources", "List providers in search order and the data each can supply."),
        Entry("rq", "request", "Show source settings and the source and timestamp of the latest bar."),
        Entry("r", "refresh", "Reload the active symbol, recalculate studies and redraw linked charts."),
        Entry("w", "watch [SECONDS] [RULE] [QTY]", "Refresh every SECONDS (default 30). With RULE, run a paper step after each refresh. Ctrl+C stops polling."),
        Entry("p", "print [N]", "Print the last N bars and their indicator values. The default is 5."),
        Entry("rt", "returns [N]", "Print simple and log returns for the last N intervals. The default is 10."),
        Entry("pe", "periods N", "Set bars per year for statistics, backtests and simulations. The default is 252."),
        Entry("z", "stats [SYMBOL] [WEIGHT] [LAG]", "Compute return statistics. With a second symbol, use matching timestamps. WEIGHT applies to the active symbol (default 0.5). LAG defaults to 1."),
    ],
    "Indicators and price levels": [
        Entry("il", "indicators [SEARCH]", "List studies by category, code or name. Use il groups for counts."),
        Entry("a", "add NAME [ARGS] [as FIELD]", "Calculate a study on the active symbol. FIELD overrides its generated name."),
        Entry("i", "indicator SPEC", "Add a study with comma-separated arguments, e.g. i bol:20,mult=2.5."),
        Entry("sh", "show", "List active studies, output columns, profile settings and price levels."),
        Entry("rm", "remove NAME [--all]", "Remove a study by name or number, a level, a chart layer or the book. Use --all with a study code to remove every instance."),
        Entry("cl", "clear", "Remove all studies, the profile and POC. Retain price levels."),
        Entry("sp", "add support PRICE [NAME]", "Draw support at PRICE. The default name is support."),
        Entry("rs", "add resistance PRICE [NAME]", "Draw resistance at PRICE. The default name is resistance."),
        Entry("en", "add entry PRICE [NAME]", "Mark an entry price. This command places no order."),
        Entry("gt", "add target PRICE [NAME]", "Mark a target price. The default name is target."),
        Entry("sl", "add stoploss PRICE [NAME]", "Mark a stop price. A strategy must refer to the level explicitly to act on it."),
        Entry("lv", "add level NAME PRICE", "Create a horizontal line or change the price of an existing named line."),
    ],
    "Quotes, depth and trades": [
        Entry("qt", "quote", "Request the current best bid and ask."),
        Entry("qa", "quote at TIME", "Return the first quote in the minute beginning at TIME."),
        Entry("k", "book [N]", "Display up to N levels per side (default 5). Reuse a pinned snapshot if present."),
        Entry("k", "book FILE [N]", "Load a CSV with side, price and size columns. SIDE values are bid and ask."),
        Entry("ka", "book auto [N]", "Replace the current book with a fresh snapshot from the configured sources."),
        Entry("kh", "book at TIME [N]", "Load the first available Nasdaq depth update in the minute beginning at TIME."),
        Entry("kc", "book coinbase PRODUCT [N]", "Request Coinbase depth for the active product, e.g. BTC-USD."),
        Entry("y", "tape [FILE]", "Load a trade CSV or request recent trades. Report buy volume less sell volume."),
        Entry("ya", "tape auto", "Replace the loaded tape with a fresh trade sample."),
        Entry("yh", "tape at TIME", "Load up to one minute of trades beginning at TIME."),
        Entry("yc", "tape clear", "Detach the tape. Automatic volume profiles revert to bars."),
        Entry("sw", "sweep SIDE QTY", "Estimate fills and unfilled quantity against the book. SIDE is buy or sell."),
        Entry("sb", "sweep buy QTY", "Estimate a purchase, starting at the lowest ask."),
        Entry("se", "sweep sell QTY", "Estimate a sale, starting at the highest bid."),
        Entry("vp", "profile [LOW HIGH] [BINS] [panel=vl|vr]", "Plot volume at price. Defaults to 24 rows on the right. Use vl for the left."),
        Entry("pc", "poc [LOW HIGH] [BINS]", "Draw the point of control. With no arguments, copy the current profile settings."),
    ],
    "Strategies and paper trading": [
        Entry("s", "strategy NAME", "Begin a long-only strategy definition."),
        Entry("ss", "start strategy NAME", "Equivalent to strategy NAME."),
        Entry("b", "buy if EXPR", "Add an entry condition. Any true entry condition produces a buy signal."),
        Entry("x", "sell if EXPR", "Add an exit condition. A sell signal takes precedence when both sides are true."),
        Entry("e", "end [NAME]", "Validate the rules and save the strategy in this session."),
        Entry("cx", "cancel", "Discard the unfinished strategy definition."),
        Entry("sr", "strategies", "List saved strategies and their conditions."),
        Entry("g", "signals NAME [N]", "Display buy and sell signals for the last N bars (default 5)."),
        Entry("pp", "paper", "Show simulated cash, positions, cost basis and unrealized profit or loss."),
        Entry("ps", "paper status", "Equivalent to paper."),
        Entry("pb", "paper buy QTY [PRICE]", "Buy whole shares at PRICE or the latest close, including configured costs."),
        Entry("px", "paper sell QTY [PRICE]", "Sell held shares at PRICE or the latest close, deducting configured costs."),
        Entry("pn", "paper step NAME [QTY]", "Apply the preceding signal once at the latest open. Buy QTY shares (default 1) or sell the position."),
        Entry("ph", "paper history [N]", "List the last N simulated fills (default 10), including costs and realized results."),
        Entry("pr", "paper reset CASH confirm", "Delete positions and trade history and set the account balance to CASH."),
    ],
    "Costs, risk and testing": [
        Entry("co", "costs [FEE SLIP SPREAD [COMMISSION]]", "Show or set the fixed fee per order, slippage, full spread and optional commission. Rates are in basis points."),
        Entry("ri", "risk CASH BUDGET ENTRY STOP TARGET", "Calculate the largest whole-share purchase within CASH and the planned loss BUDGET."),
        Entry("vo", "risk vol DOLLAR_SD ANNUAL_VOL", "Divide a dollar volatility target by annual volatility expressed as a fraction."),
        Entry("st", "risk stress QTY PRICE GAP", "Estimate the result of a price gap including both fills. GAP is a fractional change."),
        Entry("bt", "backtest NAME [CASH] [QTY]", "Simulate next-open fills. CASH defaults to 10,000. QTY limits shares per purchase."),
        Entry("mc", "montecarlo MEAN VOL [PATHS STEPS START SEED]", "Generate price paths from annual drift and volatility, both expressed as fractions."),
        Entry("ml", "montecarlo log MEAN SD [PATHS STEPS START SEED]", "Generate paths from the mean and standard deviation of one bar's log return."),
        Entry("bs", "bootstrap [PATHS STEPS BLOCK SEED]", "Draw returns with replacement. BLOCK defaults to 1. Longer blocks wrap at the end."),
        Entry("bl", "blockboot [BLOCK PATHS STEPS SEED] [METHOD]", "Resample consecutive returns. BLOCK defaults to 5. METHOD is moving (default) or circular."),
        Entry("pm", "permutation NAME [RUNS SEED CASH QTY]", "Shuffle returns and retest the rule. Defaults to 200 runs, seed 42 and 10,000 cash."),
        Entry("wf", "walk TRAIN TEST NAME [NAME ...]", "Rank strategies on each training window and test the winner on the next TEST bars."),
    ],
    "Charts and files": [
        Entry("c", "chart [FILE]", "Open a linked chart or save a snapshot to FILE. In text mode, redraw the chart."),
        Entry("ca", "chart ascii", "Render one chart using ASCII characters."),
        Entry("cu", "chart unicode", "Render one chart using Unicode characters."),
        Entry("as", "ascii", "Select ASCII output for charts and reports. Charts redraw when data changes."),
        Entry("un", "unicode", "Select Unicode output for charts and reports. Charts redraw when data changes."),
        Entry("br", "browser", "Return to browser output. Run chart to open a linked view."),
        Entry("rp", "report [FILE]", "Open the latest report or write HTML, PDF, PNG, JPG or CSV. In batch mode, omit FILE to print the report path."),
        Entry("o", "output OPTION FILE", "Export a chart (--chart) or data table (--dataframe)."),
        Entry("oc", "output --chart FILE", "Write an HTML, PDF, PNG or JPG snapshot. Also accepts chart --out FILE."),
        Entry("od", "output --dataframe FILE", "Export bars and indicator columns. The filename extension selects the format."),
    ],
}

# Keep earlier spellings usable in scripts and help lookups.
LEGACY = {"let":"define", "?":"help", "quit":"exit", "ls":"list", "req":"request",
          "boot":"bootstrap", "bboot":"blockboot", "perm":"permutation", "dashboard":"report",
          "ch":"chart"}
SHORTCUTS = {}
for rows in GROUPS.values():
    for entry in rows:
        if SHORTCUTS.setdefault(entry.short, entry.command) != entry.command:
            raise ValueError(f"Duplicate shortcut {entry.short}")

ALIASES = {**LEGACY, **SHORTCUTS}
COMMANDS = sorted({cmd.split()[0] for cmd in ALIASES.values()} | set(ALIASES))


def expand(word, args):
    """Expand only the command position, leaving names, expressions and paths alone."""
    cmd, *prefix = ALIASES.get(word, word).split()
    if prefix == ["if"] and args and args[0].lower() == "if":
        prefix = []
    return cmd, prefix + args


def reference(topic=""):
    words = topic.lower().split()
    topic = " ".join([ALIASES.get(words[0], words[0]), *words[1:]]) if words else ""
    lines = []
    for group, rows in GROUPS.items():
        matches = [row for row in rows if not topic or row.command == topic
                   or row.command.startswith(topic+" ")]
        if matches:
            lines.append("\n  "+group.upper())
            for short, usage, desc in matches:
                lines.extend([f"  {short:<3} {usage}", indent(fill(desc, width=72), "      ")])
    if not topic:
        lines.insert(0, "  SHORTCUTS   Use the letters on the left in place of command words.\n              For example, sl 95 means add stoploss 95. Use h sl for help.")
        other = ", ".join(f"{alias} = {cmd}" for alias,cmd in LEGACY.items())
        lines.append(indent(fill("Other spellings   "+other, width=76), "  "))
    if not topic or topic=="paste":
        lines.append("\n  Paste multiple lines and press Enter. The first error stops the block.")
    return "\n".join(lines)
