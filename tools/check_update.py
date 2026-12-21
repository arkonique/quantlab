"""Run only in a disposable CI installation with the test version installed."""
import hashlib
from pathlib import Path
import sys
from unittest.mock import Mock, patch

from quantlab1 import __version__, engine, updater
from quantlab1.shell import main

if __name__=="__main__":
    if __version__!="0.0.0" or not (Path(sys.prefix)/".quantlab1-managed").exists():
        raise SystemExit("Expected the temporary upgrade fixture")
    wheel = Path(sys.argv[1]).resolve()
    data = wheel.read_bytes()
    tag = "v"+wheel.name.split("-")[1]
    asset = dict(name=wheel.name,digest="sha256:"+hashlib.sha256(data).hexdigest(),
                 browser_download_url=f"{updater.RELEASES}/download/{tag}/{wheel.name}")
    response = Mock()
    response.json.return_value = dict(tag_name=tag,draft=False,prerelease=False,assets=[asset])
    # Use the release candidate before it is public. All installation steps are real.
    assert engine()=="native"
    import core.indicators._engine as backend
    folder = Path(backend.__file__).parent.parent
    before = set(folder.iterdir())
    with patch.object(updater.requests,"get",side_effect=[response,Mock(content=data)]), \
         patch("sys.stdin.isatty",return_value=True),patch("sys.stdout.isatty",return_value=True):
        # The restarted process inherits the runner's real, noninteractive stdin.
        status = main([])
    assert not set(folder.iterdir())-before, "pip left a backup in the installation"
    assert engine()=="native"
    if status or updater.installed_version()!=tag[1:]:
        raise SystemExit("Upgrade failed")
