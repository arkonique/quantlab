from __future__ import annotations
import inspect
import re
from enum import Enum
from typing import Dict, Any, List, Tuple, Optional
from ....registry import Command
from .print import _print_table

def _cast_atom(v: str) -> Any:
    v = v.strip()
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    if re.fullmatch(r"-?\d+\.\d*", v):
        return float(v)
    lv = v.lower()
    if lv in ("true", "false"):
        return lv == "true"
    if lv in ("none", "null"):
        return None
    return v

def _introspect_param_order_via_class(cls) -> List[str]:
    return [p.name for p in inspect.signature(cls.__init__).parameters.values()
            if p.name != "self" and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _indicator_type_to_str(t, IndicatorTypeEnum=None) -> str:
    if isinstance(t, Enum):
        return t.name.lower()
    label = str(t) if t is not None else ""
    return (label if isinstance(t,str) else label.split(".")[-1]).strip().lower()


def _collect_indicator_classes(debug: bool = False) -> List[Tuple[str, str, str, type]]:
    from core.indicators import discover_all
    from core.indicators.base import Indicator as Base
    imported = discover_all()
    if debug:
        print(f"[i list] Imported modules: {len(imported)}")
        for name in imported:
            print(f"  - {name}")
        print(f"[i list] Discovered indicators: {len(Base._registry)}")
    return [(slug, cls.category, _indicator_type_to_str(cls.indicator_type), cls)
            for slug,cls in sorted(Base._registry.items())]


def _resolve_indicator_class(slug: str) -> Optional[type]:
    from core.indicators import discover_all
    from core.indicators.base import Indicator as Base
    discover_all()
    return Base._registry.get((slug or "").lower().strip())


def parse_indicator_token(token: str) -> Dict[str, Any]:
    token = token.strip()
    if not token:
        raise ValueError("Empty indicator token.")

    extras_str = ""
    head = token
    if "," in token:
        head, extras_str = token.split(",", 1)

    head_parts = head.split(":")
    slug = head_parts[0].strip().lower()
    pos_vals = [h.strip() for h in head_parts[1:] if h.strip()]

    cls = _resolve_indicator_class(slug)
    order = _introspect_param_order_via_class(cls) if cls else []
    if not order:
        order = ["window", "column"]

    if len(pos_vals) > len(order):
        raise ValueError(
            f"Too many positional values for '{slug}'. Expected at most {len(order)}: {order}. "
            f"Provide extra args as key=value after a comma."
        )

    params: Dict[str, Any] = {}
    for name, val in zip(order, pos_vals):
        params[name] = _cast_atom(val)

    if extras_str:
        for kv in [s for s in extras_str.split(",") if s.strip()]:
            if "=" not in kv:
                raise ValueError(f"Expected key=value in extras: '{kv}'")
            k, v = kv.split("=", 1)
            params[k.strip()] = _cast_atom(v.strip())

    display_name = (getattr(cls, "name", None) if cls else None) or slug.upper()
    if "window" in params and params["window"] is not None:
        display_name += f"({params['window']})"

    return {"slug": slug, "params": params, "name": display_name}

def _format_params_signature(cls) -> str:
    init = getattr(cls, "__init__", None)
    if not callable(init):
        return ""
    sig = inspect.signature(init)
    parts = []
    for name, p in sig.parameters.items():
        if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is inspect._empty:
            parts.append(name)
        else:
            parts.append(f"{name}={p.default!r}")
    return ", ".join(parts)

def _mark_derived_dirty(state) -> None:
    state.derived_dirty = True
    state.df = None
    state.indicator_cols = []

# ======== Command ========
class Indicator(Command):
    name = "indicator"
    aliases = ["i"]
    mode = "chart"
    help = (
        "Add/list/remove indicators.\n"
        "  i <slug>[:p1[:p2...]][,k=v[,k=v...]]    Add indicator\n"
        "  i list [category] [--debug]              List AVAILABLE indicators\n"
        "  i current                                List ADDED indicators for this ticker/session\n"
        "    aliases: i active | i show | i added\n"
        "  i remove <idx|slug> [--all]              Remove indicator by 1-based index or slug (latest match). Use --all to remove all with that slug.\n"
        "    aliases: i rm | i del | i delete\n"
        "  i clear                                   Remove ALL added indicators (alias: i reset)\n"
    )

    def run(self, args: List[str], state) -> None:
        if state.mode != "chart":
            print("Error: set mode to 'chart' first (use: mode chart | mc).")
            return
        if not args:
            print(self.help)
            return

        cmd = args[0].lower()

        # ---- List ADDED (current session) ----
        if cmd in ("current", "active", "show", "added"):
            if not state.indicators:
                print("No indicators have been added yet.")
                return
            rows = []
            for idx, spec in enumerate(state.indicators, start=1):
                slug = spec.get("slug", "")
                name = spec.get("name", slug.upper())
                params = spec.get("params", {})
                ind_cls = _resolve_indicator_class(slug)
                ind_type = _indicator_type_to_str(getattr(ind_cls, "indicator_type", None)) if ind_cls else ""
                rows.append([idx, slug, name, ind_type, params])
            _print_table(["#", "slug", "name", "type", "params"], rows)
            try:
                cols = getattr(state, "indicator_cols", None)
                if cols:
                    print(f"\nComputed indicator columns available: {len(cols)}")
            except Exception:
                pass
            return

        # ---- List AVAILABLE (introspective) ----
        if cmd in ("list", "ls"):
            debug = any(a == "--debug" for a in args[1:])
            category_filter = None
            for a in args[1:]:
                if a != "--debug":
                    category_filter = a.lower().strip()

            items = _collect_indicator_classes(debug=debug)
            if category_filter:
                items = [(slug, cat, typ, cls) for (slug, cat, typ, cls) in items if cat.lower() == category_filter]

            if not items:
                msg = "No indicators discovered"
                if category_filter:
                    msg += f" in category '{category_filter}'"
                msg += ". Ensure:\n- 'core/indicators' and each subfolder (trend, momentum, etc.) has an __init__.py\n" \
                       "- You're running from the project root so 'core' is on PYTHONPATH\n" \
                       "- Required libs (e.g. pandas) are installed"
                print(msg)
                return

            rows = []
            for slug, cat, typ, cls in items:
                name = getattr(cls, "name", slug.upper()) or slug.upper()
                sig = _format_params_signature(cls)
                rows.append((slug, name, cat, typ, sig))
            _print_table(["slug", "name", "category", "type", "params"], [[s, n, c, t, sig] for s, n, c, t, sig in rows])
            return

        # ---- Remove ALL indicators ----
        if cmd in ("clear", "reset"):
            if not state.indicators:
                print("No indicators to clear.")
                return
            count = len(state.indicators)
            state.indicators.clear()
            _mark_derived_dirty(state)
            print(f"Cleared {count} indicator(s).")
            return

        # ---- Remove one / many by idx or slug ----
        if cmd in ("remove", "rm", "del", "delete"):
            if len(args) < 2:
                print("Usage: i remove <idx|slug> [--all]")
                return
            target = args[1].strip().lower()
            remove_all = any(a == "--all" for a in args[2:])
            if not state.indicators:
                print("No indicators to remove.")
                return

            removed = 0
            # numeric index? (1-based)
            if re.fullmatch(r"\d+", target):
                idx = int(target)
                if 1 <= idx <= len(state.indicators):
                    spec = state.indicators.pop(idx - 1)
                    removed = 1
                    print(f"Removed #{idx}: {spec.get('name', spec.get('slug',''))}")
                else:
                    print(f"No indicator at index {idx}. Use 'i current' to see indices.")
            else:
                # slug match: remove last (or all) matching entries
                slug = target
                matches = [i for i, sp in enumerate(state.indicators) if sp.get("slug","").lower() == slug]
                if not matches:
                    print(f"No indicator with slug '{slug}' found. Use 'i current' to see slugs.")
                else:
                    if remove_all:
                        for i in reversed(matches):
                            state.indicators.pop(i)
                            removed += 1
                        print(f"Removed {removed} indicator(s) with slug '{slug}'.")
                    else:
                        i = matches[-1]
                        spec = state.indicators.pop(i)
                        removed = 1
                        print(f"Removed last '{slug}': {spec.get('name', slug)}")

            if removed > 0:
                _mark_derived_dirty(state)
            return

        # ---- Add an indicator ----
        spec_str = " ".join(args).strip()
        try:
            spec = parse_indicator_token(spec_str)
            state.indicators.append(spec)
            _mark_derived_dirty(state)
            print(f"Indicator added: {spec['name']} -> {spec['params']}")
        except Exception as e:
            print(f"Indicator parse error: {e}")


from ....registry import Command as _BaseCommand  # reuse the same base

class IndicatorList(_BaseCommand):
    name = "il"
    aliases = []        # add more if you like, e.g. ["ilist"]
    mode = "chart"
    help = "Alias for 'indicator list'. Usage: il [category] [--debug]"

    def run(self, args, state):
        # forward to Indicator command with "list" subcommand
        try:
            Indicator().run(["list", *args], state)
        except NameError:
            # If this class lives in a separate file (il.py), import Indicator from sibling module
            from .indicator import Indicator as _Indicator
            _Indicator().run(["list", *args], state)
