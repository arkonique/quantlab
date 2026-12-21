"""Install, update or remove a per-user copy of QuantLab 1."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys
import venv

HERE = Path(__file__).resolve().parent
NAMES = ("quantlab", "quantlab1", "ql1")
MARKER = ".quantlab1-managed"
RUNTIME = "3.13.18"


def default_root():
    if os.name == "nt":
        return Path(os.environ["LOCALAPPDATA"])/"QuantLab1"
    if sys.platform == "darwin":
        return Path.home()/"Library/Application Support/QuantLab1"
    return Path.home()/".local/share/quantlab1"


def path_block(folder):
    return ('# QuantLab 1\nexport PATH='+shlex.quote(str(folder))+':"$PATH"\n').encode()


def change_path(folder, *, remove=False):
    if os.name == "nt":
        import winreg
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            try:
                path, kind = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                path,kind = "",winreg.REG_EXPAND_SZ
            def matches(entry):
                return os.path.normcase(os.path.normpath(os.path.expandvars(entry.strip('"')))) == os.path.normcase(str(folder))
            entries = path.split(";")
            if remove:
                updated = ";".join(x for x in entries if not matches(x))
            elif not any(map(matches,entries)):
                updated = str(folder)+(";"+path if path else "")
            else:
                return
            if updated != path:
                winreg.SetValueEx(key,"Path",0,kind,updated)
                import ctypes
                ctypes.windll.user32.SendMessageTimeoutW(0xffff,0x001A,0,"Environment",2,2000,None)
        return
    block = path_block(folder)
    if remove:
        for rc in (".zshrc",".bash_profile",".bashrc"):
            target = Path.home()/rc
            if not target.is_file():
                continue
            original = target.read_bytes()
            updated = original
            for chunk in (block, block.replace(b"\n",b"\r\n")):
                updated = updated.replace(b"\n\n"+chunk,b"\n").replace(b"\n"+chunk,b"\n")
                if updated.startswith(chunk):
                    updated = updated[len(chunk):]
            if updated != original:
                target.write_bytes(updated)
    elif str(folder) not in os.environ.get("PATH","").split(os.pathsep):
        rc = ".zshrc" if os.environ.get("SHELL","").endswith("zsh") else (
            ".bash_profile" if sys.platform=="darwin" else ".bashrc")
        target = Path.home()/rc
        if not target.exists() or block not in target.read_bytes():
            with target.open("ab") as out:
                out.write(b"\n"+block)


def check_location(path):
    """Do not operate through a symlink or Windows directory junction."""
    if path.is_symlink() or (path.exists() and
            getattr(path.lstat(),"st_file_attributes",0) & getattr(stat,"FILE_ATTRIBUTE_REPARSE_POINT",0x400)):
        raise SystemExit(f"Refusing to change a linked installation path: {path}")


def installed(root):
    env = root/"venv"
    for folder in (env,root/"bin"):
        check_location(folder)
    if not env.exists():
        return False
    if (env/MARKER).is_file():
        return True
    # Early releases predate the marker. Require both the installed distribution
    # and the launchers created by our installer, not just a folder called venv.
    pattern = "Lib/site-packages" if os.name=="nt" else "lib/python*/site-packages"
    if (env/"pyvenv.cfg").is_file() and any(env.glob(pattern+"/quantlab1-*.dist-info")) and all(
            (root/"bin"/(name+".exe" if os.name=="nt" else name)).is_file() for name in NAMES):
        return True
    raise SystemExit(f"Cannot verify that {env} belongs to QuantLab. Choose another --root.")


def choose(root):
    print(f"\nQuantLab 1 is already installed in {root}\n"
          "  1  Update\n"
          "  2  Remove\n"
          "  3  Cancel")
    try:
        while True:
            choice = input("Choose 1, 2 or 3 [3]: ").strip().lower()
            if choice in ("1","u","update"):
                return "update"
            if choice in ("2","r","remove"):
                print("This removes the launchers, managed Python environment and private runtime.\n"
                      "Settings, custom indicators, reports and paper trades will stay on disk.")
                return "remove" if input("Remove QuantLab 1? [y/N] ").strip().lower() in ("y","yes") else "cancel"
            if choice in ("","3","c","cancel","q"):
                return "cancel"
            print("Enter 1 to update, 2 to remove or 3 to cancel.")
    except (EOFError,KeyboardInterrupt):
        return "cancel"


def remove_installation(root, no_path):
    env, folder = root/"venv",root/"bin"
    runtime = root/"runtime"/RUNTIME
    for path in (root/"runtime",runtime):
        check_location(path)
    if not installed(root):
        raise SystemExit(f"No managed QuantLab installation in {root}")
    targets = [env]
    if (runtime/"python"/("python.exe" if os.name=="nt" else "bin/python3")).is_file():
        targets.append(runtime)
    state = os.environ.get("QUANTLAB1_HOME")
    if state and any(Path(state).expanduser().resolve().is_relative_to(t) for t in targets):
        raise SystemExit("Move QUANTLAB1_HOME outside the managed Python folders before removal.")
    # Windows locks the running interpreter. install.cmd finishes cleanup after it exits.
    defer = os.name=="nt" and any(Path(sys.prefix).resolve().is_relative_to(t) for t in targets)
    if defer and (root!=default_root().absolute() or os.environ.get("QL_ROOT")!=str(root)):
        raise SystemExit("Close QuantLab and run install.cmd or use a Python outside this installation.")
    if not no_path:
        change_path(folder,remove=True)
    for name in NAMES:
        (folder/(name+".exe" if os.name=="nt" else name)).unlink(missing_ok=True)
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    if defer:
        (env/MARKER).touch()
        return 42
    for target in targets:
        shutil.rmtree(target)
    print("QuantLab 1 removed. Your data was kept. Open a new terminal to refresh PATH.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,help="Override application directory")
    parser.add_argument("--no-path",action="store_true",help="Leave PATH unchanged")
    parser.add_argument("--no-setup",action="store_true",help="Skip provider setup on a fresh install")
    parser.add_argument("--updates",choices=("off","notify","auto"),help="Startup update policy")
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--update",action="store_true",help="Update an existing installation without the menu")
    options.add_argument("--remove",action="store_true",help="Uninstall without prompting, retaining your data")
    args = parser.parse_args(argv)
    if sys.version_info < (3,11):
        raise SystemExit("Install Python 3.11 or newer, then rerun the installer.")
    root = Path(os.path.abspath((args.root or default_root()).expanduser()))
    check_location(root)
    root = root.resolve()
    existing = installed(root)
    if not existing and (args.update or args.remove):
        raise SystemExit(f"No managed QuantLab installation in {root}")
    if existing:
        choice = "update" if args.update else "remove" if args.remove else choose(root)
        if choice=="cancel":
            print("Cancelled.")
            return 0
        if choice=="remove":
            return remove_installation(root,args.no_path)
    env = root/"venv"
    bin_dir = root/"bin"
    scripts = env/("Scripts" if os.name=="nt" else "bin")
    py = scripts/("python.exe" if os.name=="nt" else "python")
    print("Updating" if existing else "Installing", "QuantLab 1 in",root,flush=True)
    wheels = sorted(HERE.glob("quantlab1-*.whl"))
    if not (HERE/"pyproject.toml").is_file() and not wheels:
        raise SystemExit("Extract the whole QuantLab setup ZIP before installing.")
    src = HERE if (HERE/"pyproject.toml").is_file() else wheels[-1]
    if not py.is_file() or (existing and Path(sys.prefix).resolve()!=env and
                           subprocess.call([str(py),"-I","-c","import pip"])!=0):
        venv.create(env,with_pip=True)
    (env/MARKER).touch()
    subprocess.run([str(py),"-m","pip","install","--upgrade",str(src)],cwd=root,check=True)
    bin_dir.mkdir(exist_ok=True,parents=True)
    for name in NAMES:
        launch = bin_dir/(name+".exe" if os.name=="nt" else name)
        check_location(launch)
        if os.name=="nt":
            shutil.copy2(scripts/launch.name,launch)
        else:
            launch.write_text("#!/bin/sh\nexec "+shlex.quote(str(py))+' -I -m quantlab1 "$@"\n')
            launch.chmod(0o755)
    if not args.no_path:
        change_path(bin_dir)
    print("Launcher:",bin_dir/"quantlab")
    print("Python SDK interpreter:",py,flush=True)
    setup = ["--setup"] if not existing and not args.no_setup else []
    mode = args.updates
    if not mode and not args.no_setup and (not existing or (not args.update and sys.stdin.isatty())):
        mode = "ask"
    if mode:
        setup.extend(["--updates",mode])
    if setup and subprocess.call([str(py),"-I","-m","quantlab1",*setup],cwd=root):
        return 1
    if not args.no_path:
        print("Run quantlab in a new terminal.")
    return 0


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except OSError as error:
        raise SystemExit(f"Setup failed: {error}. Close QuantLab and retry.") from None
