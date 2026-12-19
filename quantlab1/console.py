"""Terminal presentation shared by the interactive prompt and command output."""
import os
import shutil
import sys
from functools import lru_cache
from textwrap import wrap

from .display import fmt

PROMPT = "quantlab>> "
STYLES = {"title":"1;36", "label":"36", "good":"1;32", "bad":"1;31",
          "warn":"1;33", "quiet":"90", "bold":"1"}


@lru_cache(maxsize=2)
def _windows_vt(fd):
    import ctypes
    import msvcrt
    try:
        handle = ctypes.c_void_p(msvcrt.get_osfhandle(fd))
        mode = ctypes.c_ulong()
        api = ctypes.windll.kernel32
        return bool(api.GetConsoleMode(handle,ctypes.byref(mode)) and
                    api.SetConsoleMode(handle,mode.value | 4))
    except (ValueError,OSError,AttributeError):
        return False


def colors(stream=None):
    stream = sys.stdout if stream is None else stream
    if not getattr(stream,"isatty",lambda:False)() or "NO_COLOR" in os.environ or os.getenv("TERM")=="dumb":
        return False
    if os.name!="nt":
        return True
    try:
        return _windows_vt(stream.fileno())
    except (OSError,AttributeError,ValueError):
        return False


def style(text, role="title", enabled=None):
    if enabled is None:
        enabled = colors()
    if enabled:
        return f"\033[{STYLES[role]}m{text}\033[0m"
    return str(text)


def label(name, *values, role="label"):
    print(style(name,role), *values)


def table(headers, rows, *, wrap_last=True):
    """Align first, then add escape sequences so they don't count toward width."""
    rows = [tuple(map(str,row)) for row in rows]
    sizes = [max(map(len,col)) for col in zip(headers,*rows)]
    width = shutil.get_terminal_size().columns
    if wrap_last and sys.stdout.isatty():
        sizes[-1] = min(sizes[-1], max(12,width-sum(sizes[:-1])-2*(len(sizes)-1)))
    color = colors()
    def join(row):
        return "  ".join(v.ljust(w) for v,w in zip(row,sizes)).rstrip()
    out = [style(join(headers),"title",color),style(join(["-"*w for w in sizes]),"quiet",color)]
    for row in rows:
        first,*rest = (wrap(row[-1],width=sizes[-1]) or [""]) if wrap_last else [row[-1]]
        text = join((*row[:-1],first))
        out.append(style(text[:sizes[0]],"bold",color)+text[sizes[0]:])
        out.extend(join((*[""]*(len(row)-1),line)) for line in rest)
    print("\n".join(out))


def indicators(items, aliases, category):
    from collections import Counter
    counts = Counter(group for group,_ in items.values())
    if category=="groups":
        counts["overlays"] = 2
        table(("Category","Studies","Browse"),[(k,n,"il "+k) for k,n in sorted(counts.items())])
        label(f"{len(items)} studies + 2 chart layers", " |  il SEARCH  |  h i CODE for full details",role="quiet")
        return
    rows = []
    for key,(group,factory) in sorted(items.items(),key=lambda item:(item[1][0],item[0])):
        if category in counts and group!=category:
            continue
        name = getattr(factory,"name",key)
        alternate = [k for k,v in aliases.items() if key==v]
        if category not in counts and category not in " ".join([key,group,name,*alternate]).lower():
            continue
        rows.append((key,group,name+(" ("+", ".join(alternate)+")" if alternate else "")))
    for key,title in (("profile","Volume by price (vp)"),("poc","Point of control (pc)")):
        if category=="overlays" or (category not in counts and category in (key+" "+title.lower())):
            rows.append((key,"overlays",title))
    if not rows:
        raise ValueError(f"Unknown indicator category {category}")
    table(("Code","Category","Indicator"),rows)
    label(f"{len(rows)} indicator"+("s" if len(rows)!=1 else ""), " |  h CODE for parameters  |  a CODE to add",role="quiet")


def metrics(values, title=None):
    color = colors()
    if title:
        print(style(title,"title",color))
    cells = [(str(k),fmt(v)) for k,v in values.items()]
    if not cells:
        return
    # Retain the compact form for pipes and existing batch consumers.
    if not getattr(sys.stdout,"isatty",lambda:False)():
        print("  |  ".join(f"{key} {value}" for key,value in cells))
        return
    left = max(len(k) for k,_ in cells)
    right = max(len(v) for _,v in cells)
    per_line = 2 if len(cells)>4 and shutil.get_terminal_size().columns>=2*(left+right+5) else 1
    rows = []
    for k,v in cells:
        role = "bad" if v.startswith("-") and v!="--" else "bold"
        if k.lower() in ("pnl","net return %","target profit","open p&l") and role!="bad" and v!="--":
            role = "good"
        rows.append(style(k.ljust(left),"label",color)+"  "+style(v.rjust(right),role,color))
    print("\n".join("     ".join(rows[i:i+per_line]) for i in range(0,len(rows),per_line)))


def frame(text):
    if not colors():
        print(text)
        return
    header, _, body = text.partition("\n")
    print(style(header,"title",True))
    if body:
        print(body.replace("True",style("True","good",True)).replace("False",style("False","quiet",True)))


def help_text(text):
    if not colors():
        return text
    out = []
    for row in text.splitlines():
        if row.strip().isupper():
            row = style(row,"title",True)
        elif row.startswith("  ") and row[2:3].isalpha() and row[4:6]=="  ":
            row = style(row[:5],"good",True)+style(row[5:],"bold",True)
        out.append(row)
    return "\n".join(out)
