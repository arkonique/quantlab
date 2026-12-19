"""Install the latest stable wheel from the QuantLab GitHub release."""
import hashlib
from importlib import metadata
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

import requests

from .arguments import Problem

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


def fetch(url):
    try:
        response = requests.get(url,timeout=(8,60))
        response.raise_for_status()
        return response
    except requests.HTTPError as exc:
        status = exc.response.status_code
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


def update():
    current = installed_version()
    try:
        release = fetch(LATEST).json()
        tag = release["tag_name"]
        if release["draft"] or release["prerelease"] or not tag.startswith("v"):
            raise Problem("GitHub did not return a stable release.",RECOVERY)
        latest = tag[1:]
        if version(latest) <= version(current):
            print(f"QuantLab {current} is up to date.")
            return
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
    print(f"Installed QuantLab {latest}. The next session will use it.")
