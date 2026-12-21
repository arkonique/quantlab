"""Install the latest stable wheel from the QuantLab GitHub release."""
import hashlib
import json
import threading
from importlib import metadata
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import requests

from .arguments import Problem
from .data import save

REPO = "arkonique/quantlab"
LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
RELEASES = f"https://github.com/{REPO}/releases"
RECOVERY = f"Download the setup ZIP from {RELEASES}/latest and choose Update."


def installed_version():
    # Don't change a system interpreter or replace an editable source checkout.
    try:
        dist = metadata.distribution("quantlab1")
        file = Path(dist.locate_file("quantlab1/updater.py")).resolve()
        if (sys.prefix != sys.base_prefix and file == Path(__file__).resolve()
                and file.is_relative_to(Path(sys.prefix).resolve())):
            return dist.version
    except metadata.PackageNotFoundError:
        pass
    raise Problem("Self-update requires an installed copy in a virtual environment.",
                  "Use the setup ZIP or update this copy with its package manager.")


def version(text):
    if not isinstance(text,str) or not re.fullmatch(r"[0-9]{1,8}\.[0-9]{1,8}\.[0-9]{1,8}",text):
        raise Problem("Unrecognized QuantLab version.",RECOVERY)
    return tuple(map(int,text.split(".")))


def fetch(url,timeout=(8,60)):
    try:
        response = requests.get(url,timeout=timeout)
        response.raise_for_status()
        return response
    except requests.HTTPError as exc:
        status = getattr(exc.response,"status_code",None) or "error"
        hint = "GitHub rejected the request. Retry later." if status in (403,429) else RECOVERY
        raise Problem(f"GitHub returned HTTP {status} during the update.",hint) from None
    except requests.RequestException:
        raise Problem("Could not reach GitHub.","Check the connection and retry 'update'.") from None


def download(release,tag,folder):
    name = f"quantlab1-{tag[1:]}-py3-none-any.whl"
    url = f"{RELEASES}/download/{tag}/{name}"
    asset = next((a for a in release["assets"] if a["name"]==name),None)
    if not asset or asset.get("browser_download_url")!=url or not asset.get("digest"):
        raise Problem(f"No verified QuantLab wheel for {tag}.",RECOVERY)
    data = fetch(url).content
    if asset["digest"] != "sha256:"+hashlib.sha256(data).hexdigest():
        raise Problem("Update checksum mismatch. Nothing installed.","Retry 'update' later.")
    wheel = folder/name
    wheel.write_bytes(data)
    return wheel


MODES = ("off","notify","auto")


def preference(home):
    try:
        mode = json.loads((home/"updates.json").read_text(encoding="utf-8"))["mode"]
    except (OSError,ValueError,TypeError,KeyError):
        return "off"
    return mode if mode in MODES else "off"


def configure(home, mode):
    """Keep update policy separate from provider credentials and preferences."""
    current = preference(home)
    if mode=="ask":
        print("\nStartup updates\n  1  Off\n  2  Notify only\n  3  Install stable releases automatically")
        while True:
            try:
                raw = input(f"Updates [{MODES.index(current)+1}] > ").strip().lower()
            except (EOFError,KeyboardInterrupt):
                return
            if not raw:
                return
            mode = dict(zip("123",MODES)).get(raw,raw)
            if mode in MODES:
                break
            print("Choose 1, 2 or 3.")
    if mode not in MODES:
        raise Problem(f"Unknown update setting '{mode}'","Use 'updates off', 'updates notify' or 'updates auto'.",mode)
    save(home/"updates.json",{"mode":mode})


def available(current, *, startup=False):
    """Return a newer stable release or None. Never install on the check thread."""
    try:
        release = fetch(LATEST,timeout=(2,3) if startup else (8,60)).json()
        tag = release["tag_name"]
        if release["draft"] or release["prerelease"] or not tag.startswith("v"):
            raise Problem("GitHub did not return a stable release.",RECOVERY)
        return release if version(tag[1:])>version(current) else None
    except Problem:
        raise
    except (ValueError,KeyError,TypeError,AttributeError):
        raise Problem("Incomplete GitHub release information.",RECOVERY) from None


def _install(current,release):
    tag = release["tag_name"]
    latest = tag[1:]
    try:
        print(f"Updating QuantLab {current} to {latest}...",flush=True)
        with TemporaryDirectory(prefix="quantlab-update-") as tmp:
            wheel = download(release,tag,Path(tmp))
            from core.indicators._engine import release_for_update
            if not release_for_update():
                raise Problem("The calculation engine is busy.","Retry after the current calculation finishes.")
            subprocess.run([sys.executable,"-I","-m","pip","install","--upgrade",
                            "--disable-pip-version-check","--no-input","--quiet",str(wheel)],
                           cwd=tmp,check=True)
            if installed_version()!=latest:
                raise Problem("The new version could not be verified.",RECOVERY)
    except Problem:
        raise
    except (ValueError,KeyError,TypeError,AttributeError):
        raise Problem("Incomplete GitHub release information.",RECOVERY) from None
    except (subprocess.CalledProcessError,OSError):
        raise Problem("QuantLab update failed.","Close other QuantLab sessions and retry. "+RECOVERY) from None


def update():
    current = installed_version()
    release = available(current)
    if release is None:
        print(f"QuantLab {current} is up to date.")
        return
    _install(current,release)
    print(f"Installed QuantLab {release['tag_name'][1:]}. The next session will use it.")


class StartupCheck:
    """A background lookup with a bounded wait before an automatic install."""
    def __init__(self,home):
        self.mode = preference(home)
        self.release = None
        self.thread = None
        self.redraw = None
        if self.mode!="off":
            self.thread = threading.Thread(target=self._check,daemon=True)
            self.thread.start()

    def _check(self):
        try:
            current = installed_version()
            self.release = available(current,startup=True)
            if self.release and self.redraw:
                self.redraw()
        except (Problem,OSError,ValueError):
            # Offline, rate limited or running from a source checkout.
            return

    def notice(self):
        if self.release is None:
            return ""
        return f"QuantLab {self.release['tag_name'][1:]} available  |  up"

    def install(self,timeout=2):
        if self.mode!="auto":
            return False
        self.thread.join(timeout)
        if self.thread.is_alive() or self.release is None:
            return False
        try:
            # Another terminal may have updated the environment during the lookup.
            current = installed_version()
            if version(self.release["tag_name"][1:])<=version(current):
                self.release = None
                return False
            _install(current,self.release)
            return True
        except Problem as exc:
            print(f"Startup update skipped. {exc} Use 'up' to retry.",file=sys.stderr)
            self.release = None
            return False
