## Install or upgrade

Close QuantLab and extract **QuantLab1-1.4.1-setup.zip**. From the extracted folder, run `.\install.cmd` on Windows or `sh install.sh` on macOS or Linux. Use the installer from this release to see the new menu.

If you already have a managed installation, choose one of the following options.

1. **Update** installs this version and keeps your data provider settings. To change providers later, run `setup` in QuantLab.
2. **Remove** asks for confirmation, then removes the launchers, managed Python environment, bundled runtime and installer PATH entry. Settings, credentials, custom indicators, reports and paper trades remain on your computer.
3. **Cancel** leaves the installation unchanged. Pressing Enter also cancels.

A fresh install still prompts for a data provider. Open a new terminal and type `quantlab` after installation or an update.

For unattended maintenance, append `--update` or `--remove` to the installer command. Both require an existing managed installation. **`--remove` skips confirmation.** Separate SDK installations made with pip are unaffected.

[Build and installer checks for Windows, macOS and Linux on x86-64 and ARM64](https://github.com/arkonique/quantlab/actions/runs/50470346063)