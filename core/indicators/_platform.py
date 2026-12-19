"""Names shared by the source build and optional native backend loader."""
import platform
import sys
import sysconfig


def library_name():
    arch = platform.machine().lower()
    if sys.platform == "win32":
        arch = sysconfig.get_platform().lower().removeprefix("win-")
    arch = {"amd64":"x86_64", "aarch64":"arm64"}.get(arch, arch)
    extension = {"win32":"dll", "darwin":"dylib", "linux":"so"}.get(sys.platform)
    if not extension or arch not in ("x86_64","arm64"):
        return None
    return f"ql1_{sys.platform}_{arch}.{extension}"
