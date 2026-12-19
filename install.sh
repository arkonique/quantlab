#!/bin/sh
set -eu
here=$(CDPATH='' cd -P "$(dirname "$0")" && pwd)
case "$(uname -s)" in
    Darwin) root="$HOME/Library/Application Support/QuantLab1"; system=apple-darwin ;;
    Linux) root="$HOME/.local/share/quantlab1"; system=unknown-linux-gnu ;;
    *) echo 'Use python3 install.py with Python 3.11+ on this system.' >&2; exit 1 ;;
esac
if [ "$#" -eq 1 ] && [ ! -d "$root/venv" ]; then
    case "$1" in
        --remove|--update) echo "No managed QuantLab installation in $root" >&2; exit 1 ;;
    esac
fi
if "$root/venv/bin/python" -I -B -c 'import pip,sys; assert sys.version_info >= (3,11)' 2>/dev/null; then
    exec "$root/venv/bin/python" -I -B "$here/install.py" "$@"
fi
case "$(uname -m)" in
    arm64|aarch64) arch=aarch64 ;;
    x86_64|amd64) arch=x86_64 ;;
    *) echo 'Unsupported CPU. Use python3 install.py with Python 3.11+.' >&2; exit 1 ;;
esac
target="$arch-$system"
case "$target" in
    aarch64-apple-darwin) digest=d48c41b0e03bb060c3a87e18b00e4b1947671fb0286fa6c9066e1637f40c82c8 ;;
    aarch64-unknown-linux-gnu) digest=6ba18019c976442543df14609e3c8d32943a85dff417900cea3fc9290a61748d ;;
    x86_64-apple-darwin) digest=f42a1c210e73a27dcbecb5bafc0ef6733b5d9f2606c73fc714ecef3e3428cfc0 ;;
    x86_64-unknown-linux-gnu) digest=ff74eb4cbfedf13968cb04545b4626bbcd1c05bf976f7dbaa625cb5143ef44b7 ;;
esac
dest="$root/runtime/3.13.18"
py="$dest/python/bin/python3"
if [ ! -x "$py" ]; then
    mkdir -p "$root/runtime"
    stage=$(mktemp -d "$root/runtime/quantlab.XXXXXXXX")
    trap 'rm -rf "$stage"' EXIT
    trap 'exit 1' HUP INT TERM
    file="$stage/runtime.tar.gz"
    url="https://github.com/astral-sh/python-build-standalone/releases/download/20261215/cpython-3.13.18%2B20261215-$target-install_only_stripped.tar.gz"
    echo "Downloading private Python 3.13.18 for $target"
    if command -v curl >/dev/null 2>&1; then
        curl -fLsS --proto '=https' --retry 2 "$url" -o "$file"
    elif command -v wget >/dev/null 2>&1; then
        wget --https-only -O "$file" "$url"
    else
        echo 'Install curl or wget to download Python.' >&2
        exit 1
    fi
    if command -v sha256sum >/dev/null 2>&1; then
        hash=$(sha256sum < "$file")
    else
        hash=$(shasum -a 256 < "$file")
    fi
    if [ "${hash%% *}" != "$digest" ]; then
        echo 'Python download failed integrity verification.' >&2
        exit 1
    fi
    mkdir "$stage/checked"
    tar -xzf "$file" -C "$stage/checked"
    "$stage/checked/python/bin/python3" -I -B -c 'import venv,ensurepip,ssl'
    if [ -e "$dest" ]; then echo "Check existing runtime at $dest" >&2; exit 1; fi
    mv "$stage/checked" "$dest"
    rm -f "$file"
    rmdir "$stage"
    trap - EXIT
fi
exec "$py" -I -B "$here/install.py" "$@"
