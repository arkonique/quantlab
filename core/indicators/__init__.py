"""Import indicator packages to register their classes."""
import importlib
import pkgutil


def discover_all(package_name: str = __name__) -> list[str]:
    pkg = importlib.import_module(package_name)
    if not hasattr(pkg,"__path__"):
        return []
    return [importlib.import_module(info.name).__name__
            for info in pkgutil.walk_packages(pkg.__path__, pkg.__name__ + ".")]


def discover_category(category: str, package_name: str = __name__) -> list[str]:
    if not category or "." in category:
        raise ValueError("category must be a simple subpackage name like 'trend'")
    base = f"{package_name}.{category}"
    return discover_all(base) if hasattr(importlib.import_module(base),"__path__") else [base]
