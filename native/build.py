"""Build one CPU/OS library with the system C++ compiler. No Python headers needed."""
from pathlib import Path
import os
import runpy
import shutil
import subprocess
import sys
import sysconfig
import tempfile

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent/"core"/"indicators"


def msvc_env():
    if shutil.which("cl") and os.environ.get("VSCMD_ARG_TGT_ARCH","").lower() == (
            "arm64" if sysconfig.get_platform().endswith("arm64") else "x64"):
        return os.environ.copy()
    finder = Path(os.environ["ProgramFiles(x86)"])/"Microsoft Visual Studio/Installer/vswhere.exe"
    root = subprocess.check_output([finder,"-latest","-products","*","-requires",
        "Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"],text=True).strip()
    if not root:
        raise SystemExit("Install Visual Studio C++ Build Tools or use the prebuilt setup ZIP.")
    vcvars = Path(root)/"VC/Auxiliary/Build/vcvarsall.bat"
    target = "amd64_arm64" if sysconfig.get_platform().endswith("arm64") else "amd64"
    output = subprocess.check_output(["cmd.exe","/d","/c",f'call vcvarsall.bat {target} >nul && set'], cwd=vcvars.parent,
                                     text=True,errors="replace")
    return dict(line.split("=",1) for line in output.splitlines() if "=" in line and not line.startswith("="))


def build():
    name = runpy.run_path(str(PACKAGE/"_platform.py"))["library_name"]()
    if not name:
        raise SystemExit("Unsupported native target. Use the portable Python engine.")
    dest = PACKAGE/"_bin"/name
    dest.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        out = Path(temp)/name
        src = HERE/"engine.cpp"
        if sys.platform=="win32":
            env = msvc_env()
            compiler = shutil.which("cl.exe",path=env.get("PATH",env.get("Path")))
            if not compiler:
                raise SystemExit("MSVC cl.exe missing")
            cmd = [compiler,"/nologo","/O2","/EHsc","/fp:strict","/MT","/LD",str(src),
                   "/link","/OUT:"+str(out)]
        else:
            env = os.environ.copy()
            flags = ["-dynamiclib","-mmacosx-version-min=11.0"] if sys.platform=="darwin" else ["-shared"]
            cmd = [env.get("CXX","c++"),"-O3","-std=c++11","-fPIC","-fvisibility=hidden",
                   "-fno-fast-math","-ffp-contract=off",*flags,str(src),"-o",str(out)]
        subprocess.run(cmd,check=True,cwd=temp,env=env)
        out.replace(dest)
    print(dest)


if __name__ == "__main__":
    build()
