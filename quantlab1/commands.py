"""One reference for shell help, completion and the PDF manual."""
GROUPS = {
"Getting around": [
("help [TOPIC] | h | ?", "Show this reference, a command or an indicator signature."),
("manual", "Open the bundled PDF in your default viewer."),
("setup", "Set provider priority, IBKR socket, Databento limits and keyring credentials."),
("paths", "Show calculation engine, state, custom scripts, reports and manual locations."),
("run FILE.ql1", "Run a file in this session. Paths inside it follow the script directory."),
("exit | quit | q", "Close the shell. Ctrl+C interrupts a running watch or command.")],
"Variables": [
("define NAME = VALUE | let", "Numbers, quoted strings, true, false, null, tuples, dictionaries, lists and numeric vectors."),
("vars [NAME]", "Inspect values and types. Series show their last five observations."),
("undef NAME", "Remove a session variable. Use bare names in rules and $name in arguments.")],
"Market data": [
("ticker SYMBOL[:INTERVAL[:COUNT]] | t", "Fetch and select bars. Examples include tAAPL and t MSFT:5m:300."),
("tSYMBOL:START:END[:INTERVAL]", "ISO dates. Provider date boundaries and limits apply. Default interval 1d."),
("add ticker SYMBOL | add t SYMBOL", "Same as ticker. The session retains previous symbols."),
("load SYMBOL FILE | tFAKE:FILE", "Read CSV or XLSX with date, open, high, low, close and optional volume."),
("demo [BARS] [SEED]", "Generate deterministic synthetic OHLCV. Defaults to 320 bars and seed 42."),
("use SYMBOL | u", "Switch to a loaded series without a data request."),
("list | ls", "List loaded symbols, sources and sample lengths."),
("refresh | r", "Reload bars, studies and active live depth or trades. File and historical depth stay pinned."),
("watch [SECONDS] [RULE] [QTY]", "Poll every 30 seconds by default. Optional paper step per new bar. Ctrl+C stops."),
("sources", "Show search order, data types and settings. For IBKR then Databento enter 5,6 in setup."),
("request | req", "Show provider, feed, source and last bar without credentials."),
("periods N", "Set bars per year for stats, risk, Monte Carlo and backtest. Default 252.")],
"Studies and levels": [
("add NAME [ARGS] [as FIELD] | a", "Examples include add ema20, a sma 10 as fast and add macd 12 26 9."),
("indicator SPEC | i | add indicator SPEC", "Legacy forms include i ema:20 and i bol:20,mult=2.5. Use key=value for named inputs."),
("indicators [CATEGORY] | il | i list", "List built-in and custom indicators. Use help NAME for parameters."),
("show | i current | i active | i show | i added", "Show study names, output fields and named levels."),
("remove NAME | rm | i remove | i rm", "Remove a level, profile, book, study or 1-based number. Use i rm SLUG --all for all matches."),
("clear | i clear | i reset", "Clear the active ticker's indicators. Levels stay in place."),
("add support PRICE [NAME]", "Add a reference line. Name additional supports to keep them separately."),
("add resistance PRICE [NAME]", "Use resistance, or its custom name, in a rule."),
("add entry PRICE | add target PRICE", "Mark entry or profit target. Aliases include takeprofit and tp."),
("add stoploss PRICE | add sl PRICE", "Set a level. Use sell if close < stoploss for a close-based exit."),
("add level NAME PRICE", "Define any distinct identifier as a horizontal line and rule input."),
("print [N] | p", "Last N rows with indicator columns. Default 5. Shortcut p5.")],
"Liquidity and execution": [
("add profile [BINS] | profile | add vp", "Volume by price with POC. Default 24 bins. Uses trade tape if loaded."),
("tape [at TIMESTAMP]", "Get recent classified trades or up to a minute of Nasdaq history. Use UTC ISO dates."),
("tape FILE | tape clear", "Load aggressor trades (price,size,side). Show signed volume delta or detach tape."),
("book [auto] [N] | add book", "Find live depth for this ticker. Use auto to replace a file or historical snapshot."),
("book at TIMESTAMP [N]", "First Nasdaq MBP-10 event within one minute. Example book at 2025-01-06T15:00:00Z."),
("book FILE [N] | add book FILE", "Load bid/ask depth CSV. Show top N per side and imbalance. Default 5."),
("book coinbase PRODUCT [N]", "Fetch a public crypto Level 2 snapshot for the matching symbol, e.g. BTC-USD."),
("quote [at TIMESTAMP]", "Get bid and ask from a compatible provider or a historical Nasdaq top quote."),
("sweep buy|sell QTY", "Walk the loaded snapshot. Show VWAP, levels, impact and unfilled size."),
],
"Costs and risk": [
("costs [FEE SLIP SPREAD [COMMISSION]]", "Flat fee per order, slippage bps per side, full spread bps, commission bps per side."),
("risk CASH BUDGET ENTRY STOP TARGET", "Long sizing, cash limit, reward/risk and round-trip expenses. Budget is in currency."),
("risk vol DOLLAR_SD ANNUAL_VOL", "Position value for a dollar volatility target. Use decimal volatility."),
("risk stress QTY PRICE GAP", "Long gap scenario including costs. Example risk stress 10 56 -0.12."),
("stats [SYMBOL] [WEIGHT] [LAG]", "Return moments, lower tail and autocorrelation. Second ticker adds covariance and portfolio risk."),
("returns [N]", "Display recent simple and log returns. Default 10.")],
"Strategies and paper orders": [
("start strategy NAME | strategy NAME", "Begin defining a named long-only rule set on the current columns."),
("buy if EXPR", "Add an entry condition. Repeated buy lines combine with OR."),
("sell if EXPR", "Add an exit condition. Exits take priority on simultaneous signals."),
("end strategy [NAME] | end", "Validate both sides and store in this session. Put definitions in a .ql1 file to reuse."),
("cancel", "Discard an unfinished rule definition."),
("strategies", "List completed rules."),
("signals NAME [N]", "Last N close decisions, including the latest potentially forming bar."),
("paper | paper status", "Show local cash, holdings, basis and last available marks. Initial cash 10000."),
("paper buy|sell QTY [PRICE]", "Simulated fill on active symbol at supplied price or last close. Uses costs."),
("paper step NAME [QTY]", "Use previous bar's decision at newest open once. Default buy 1. Sell closes holding."),
("paper history [N]", "Most recent simulated transactions, including fees and realized P&L."),
("paper reset CASH confirm", "Replace this local account and its history with an empty one.")],
"Research and reports": [
("backtest NAME [CASH] [QTY] | bt", "Default capital 10000. Buy affordable whole shares up to optional cap. Exit on sell."),
("montecarlo MEAN VOL [PATHS STEPS START SEED] | mc", "Annual decimal drift and volatility. Defaults 1000 paths, 252 steps, start 100, seed 42."),
("mc log MEAN SD [PATHS STEPS START SEED]", "Use per-bar log-return inputs as on slide 91. Example mc log 0.00025 0.012."),
("bootstrap [PATHS STEPS BLOCK SEED] | boot", "Resample simple returns. Defaults 1000 paths, sample length, block 1 and seed 42."),
("blockboot [BLOCK PATHS STEPS SEED] [METHOD] | bboot | boot block", "Resample consecutive returns. Defaults to 5 bars, 1000 paths, sample length, seed 42 and moving blocks. Use circular to wrap."),
("permutation NAME [RUNS SEED CASH QTY] | perm", "Rebuild bars and rerun rules. Defaults 200 shuffles, seed 42 and cash 10000."),
("walk TRAIN TEST NAME [NAME ...]", "Rank rules on trailing training bars, then test the winner on each following window."),
("report [FILE] | dashboard", "Open last dashboard or save as HTML, PDF, PNG, JPG or detail CSV."),
("chart [FILE] | ch | chart --out FILE", "Open a linked chart or save a snapshot. chart ascii and chart unicode draw once."),
("ascii | unicode | browser", "Select text rendering with automatic redraw, or return to browser output."),
("output --chart FILE | o --chart FILE | oc FILE", "Export a chart snapshot. The default interactive format is HTML."),
("output --dataframe FILE | o --dataframe FILE | od FILE", "CSV, XLSX, HTML, JSON, JSONL, Markdown or pickle. Parquet and Feather need pyarrow.")],
}
ALIASES = {"let":"define","h":"help","?":"help","quit":"exit","q":"exit","t":"ticker","u":"use","ls":"list",
           "r":"refresh","req":"request","a":"add","i":"indicator","il":"indicators","rm":"remove",
           "p":"print","bt":"backtest","mc":"montecarlo","boot":"bootstrap","bboot":"blockboot","perm":"permutation",
           "dashboard":"report","ch":"chart","o":"output"}
COMMANDS = sorted({s.split()[0] for rows in GROUPS.values() for s,_ in rows} | set(ALIASES) | {"oc","od"})


def reference(topic=""):
    topic = ALIASES.get(topic,topic)
    lines = []
    for group,rows in GROUPS.items():
        matches = [(s,d) for s,d in rows if not topic or topic in s.split() or any(ALIASES.get(t)==topic for t in s.split())]
        if matches:
            lines.append("\n  "+group.upper())
            for syntax,desc in matches:
                lines.extend(["  "+syntax,"      "+desc])
    if not topic or topic=="paste":
        lines.append("\n  Paste multiple lines and press Enter. The first error stops the block.")
    return "\n".join(lines)
