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
if "--reuse-wheel" not in sys.argv:
    subprocess.run([sys.executable,"-m","pip","wheel",".","--no-build-isolation","--no-deps","-w",str(dist)],
                   cwd=root,check=True)
wheel = dist/f"quantlab1-{version}-py3-none-any.whl"
archive = dist/f"QuantLab1-{version}-setup.zip"
with ZipFile(archive,"w",compression=ZIP_DEFLATED) as bundle:
    bundle.write(wheel,wheel.name)
    for file in ("install.py","install.cmd","runtime.ps1","install.sh","README.md","quantlab1/QuantLab1-Manual.pdf",
                 "quantlab1/lesson.ql1","examples/depth.csv","examples/market.csv","examples/tape.csv",
                 "examples/liquidity.ql1","examples/indicators.ql1","examples/margin.ql1","examples/statistics.ql1","examples/sdk.py"):
        if file=="install.cmd":
            bundle.writestr(file,(root/file).read_text(encoding="utf8").replace("\n","\r\n").encode())
        else:
            bundle.write(root/file,file)
with ZipFile(archive) as bundle:
    assert bundle.testzip() is None
    assert bundle.read(wheel.name) == wheel.read_bytes()
with ZipFile(wheel) as package:
    assert "quantlab1/QuantLab1-Manual.pdf" in package.namelist()
    assert "quantlab1/lesson.ql1" in package.namelist()
    assert package.testzip() is None
    if "--release" in sys.argv:
        for os_name,ext in (("win32","dll"),("darwin","dylib"),("linux","so")):
            for arch in ("x86_64","arm64"):
                name = f"core/indicators/_bin/ql1_{os_name}_{arch}.{ext}"
                assert package.read(name) == (root/name).read_bytes()
manual = dist/"QuantLab1-Manual.pdf"
manual.write_bytes((root/"quantlab1"/manual.name).read_bytes())
if "--reuse-wheel" not in sys.argv:
    (dist/"SHA256SUMS.txt").write_text("".join(
        hashlib.sha256(f.read_bytes()).hexdigest()+"  "+f.name+"\n" for f in (wheel,archive,manual)),encoding="ascii")
archive.with_suffix(".zip.sha256").write_bytes(
    (hashlib.sha256(archive.read_bytes()).hexdigest()+"  "+archive.name+"\n").encode("ascii"))
print(archive)
