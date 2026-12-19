"""Build an installable wheel plus platform launchers, examples and checksums."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tomllib
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
dist = root/"dist"
dist.mkdir(exist_ok=True)
version = tomllib.loads((root/"pyproject.toml").read_text())["project"]["version"]
subprocess.run([sys.executable,"-m","pip","wheel",".","--no-build-isolation","--no-deps","-w",str(dist)],
               cwd=root,check=True)
wheel = dist/f"quantlab1-{version}-py3-none-any.whl"
archive = dist/f"QuantLab1-{version}-installer.zip"
with ZipFile(archive,"w",compression=ZIP_DEFLATED) as bundle:
    bundle.write(wheel,wheel.name)
    for file in ("install.py","install.cmd","install.sh","README.md","quantlab1/QuantLab1-Manual.pdf",
                 "quantlab1/lesson.ql1","examples/depth.csv","examples/market.csv","examples/tape.csv",
                 "examples/liquidity.ql1","examples/sdk.py"):
        bundle.write(root/file,file)
with ZipFile(archive) as bundle:
    assert bundle.testzip() is None
with ZipFile(wheel) as package:
    assert "quantlab1/QuantLab1-Manual.pdf" in package.namelist()
    assert "quantlab1/lesson.ql1" in package.namelist()
    assert package.testzip() is None
(dist/"SHA256SUMS.txt").write_text("".join(
    hashlib.sha256(f.read_bytes()).hexdigest()+"  "+f.name+"\n" for f in (wheel,archive)),encoding="ascii")
print(archive)
