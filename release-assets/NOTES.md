## One-command updates

From a terminal, run `quantlab update`. Inside QuantLab, use `update` or `up`. The updater checks the latest stable GitHub release and verifies the download against its SHA-256 digest. The new version takes effect in your next session. No Git installation is required.

**Upgrading from 1.4.1 or earlier**  
Extract **QuantLab1-1.5.0-setup.zip** and run `.\install.cmd` on Windows or `sh install.sh` on macOS or Linux. Choose **1 Update**. This one-time step adds the updater and keeps your settings, indicators, reports and paper account.

## Shell and manual

- The startup banner now shows the running version and provider.
- `help` lists syntax by category. Use `h ticker` for a command, `h i ema` for an indicator or `h all` for the full reference.
- Shorter diagnostics, provider prompts and installer menus. The PDF includes all 106 command forms.

[Build, installation and upgrade tests](https://github.com/arkonique/quantlab/actions/runs/50474478346)