"""Cross-platform per-user installation. Also usable with the packaged wheel."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import venv

HERE = Path(__file__).resolve().parent


def add_path(folder):
    if os.name == "nt":
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            try:
                path, kind = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                path,kind = "",winreg.REG_EXPAND_SZ
            if str(folder).casefold() not in [os.path.expandvars(x).casefold() for x in path.split(";")]:
                winreg.SetValueEx(key,"Path",0,kind,str(folder)+(";"+path if path else ""))
                import ctypes
                ctypes.windll.user32.SendMessageTimeoutW(0xffff,0x001A,0,"Environment",2,2000,None)
    elif str(folder) not in os.environ.get("PATH","").split(os.pathsep):
        rc = ".zshrc" if os.environ.get("SHELL","").endswith("zsh") else (
            ".bash_profile" if sys.platform=="darwin" else ".bashrc")
        target = Path.home()/rc
        line = "export PATH="+shlex.quote(str(folder))+':"$PATH"'
        if not target.exists() or line not in target.read_text(errors="ignore").splitlines():
            with target.open("a",encoding="utf8") as out:
                out.write("\n# QuantLab 1\n"+line+"\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,help="Override application directory")
    parser.add_argument("--no-path",action="store_true",help="Leave PATH unchanged")
    parser.add_argument("--no-setup",action="store_true",help="Skip provider menu")
    args = parser.parse_args()
    if sys.version_info < (3,11):
        raise SystemExit("Install Python 3.11 or newer, then rerun the installer.")
    if os.name=="nt":
        root = Path(os.environ["LOCALAPPDATA"])/"QuantLab1"
    elif sys.platform=="darwin":
        root = Path.home()/"Library/Application Support/QuantLab1"
    else:
        root = Path.home()/".local/share/quantlab1"
    root = (args.root or root).expanduser().resolve()
    env = root/"venv"
    bin_dir = root/"bin"
    scripts = env/("Scripts" if os.name=="nt" else "bin")
    py = scripts/("python.exe" if os.name=="nt" else "python")
    print("Installing QuantLab 1 in",root,flush=True)
    if Path(sys.prefix).resolve()!=env:
        venv.create(env,with_pip=True)
    (env/".quantlab1-managed").touch()
    wheels = sorted(HERE.glob("quantlab1-*.whl"))
    src = HERE if (HERE/"pyproject.toml").exists() else wheels[-1]
    subprocess.run([str(py),"-m","pip","install","--upgrade",str(src)],cwd=root,check=True)
    bin_dir.mkdir(exist_ok=True,parents=True)
    for name in ("quantlab","quantlab1","ql1"):
        if os.name=="nt":
            # pip's native launcher keeps embedded line breaks in -c arguments.
            shutil.copy2(scripts/(name+".exe"),bin_dir/(name+".exe"))
        else:
            launch = bin_dir/name
            launch.write_text("#!/bin/sh\nexec "+shlex.quote(str(py))+' -I -m quantlab1 "$@"\n')
            launch.chmod(0o755)
    if not args.no_path:
        add_path(bin_dir)
    print("Open a new terminal and run quantlab, or use",bin_dir/"quantlab")
    print("Python SDK interpreter:",py,flush=True)
    if not args.no_setup:
        return subprocess.call([str(py),"-I","-m","quantlab1","--setup"],cwd=root)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
