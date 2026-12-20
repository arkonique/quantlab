"""Verify the bundled reference against the runtime catalog. Requires pypdf and pandas."""
from collections import defaultdict
from pathlib import Path
import runpy
import sys

from pypdf import PdfReader

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
groups = runpy.run_path(str(root/"quantlab1/commands.py"))["GROUPS"]
catalog = runpy.run_path(str(root/"quantlab1/studies.py"))["catalog"]()
reader = PdfReader(root/"quantlab1/QuantLab1-Manual.pdf")
texts = [page.extract_text() for page in reader.pages]
pages = {page.indirect_reference.idnum:i for i,page in enumerate(reader.pages)}
targets = defaultdict(list)
for i,page in enumerate(reader.pages):
    for item in page.get("/Annots",[]):
        link = item.get_object()
        if "/Dest" in link:
            targets[i].append(pages[link["/Dest"][0].idnum])
        else:
            assert link["/A"]["/URI"].startswith("https://")

def page_of(bookmark):
    return reader.get_destination_page_number(bookmark)

guide, chapters, appendix, categories, commands, sections = reader.outline
reference = page_of(commands)
assert reference+len(sections)==len(texts)
toc, directory = page_of(guide), page_of(appendix)
assert toc==0 and page_of(chapters[0])==toc+1
assert page_of(chapters[-1])+1==directory==page_of(categories[0])-1
assert targets[toc][3:]==[*map(page_of,chapters),directory,reference]
assert all(targets[i][:3]==[reference,toc,directory] for i in range(len(texts)))
assert targets[reference][3:]==list(map(page_of,sections))
for i, rows in enumerate(groups.values()):
    for row in rows:
        assert row.usage in texts[reference+i], (i,row.usage)

def labels(page):
    # Extract individual cells even when a PDF reader merges a table row.
    cells = []
    def collect(text, cm, tm, font, size):
        if text.strip():
            cells.append(text.strip())
    reader.pages[page].extract_text(visitor_text=collect)
    return cells


groups_by_code = defaultdict(set)
for code,(group,_) in catalog.items():
    groups_by_code[group].add(code)
assert len(groups_by_code)==len(categories)
for i,(group,expected) in enumerate(sorted(groups_by_code.items())):
    name = "Candlestick patterns" if group=="candles" else group.title()
    start = page_of(categories[i])
    end = page_of(categories[i+1]) if i+1<len(categories) else reference
    assert categories[i].title.endswith(name)
    assert targets[directory][3+2*i:5+2*i]==[start,start]
    lines = labels(directory)
    assert name in lines, (name,lines[:20])
    pos = lines.index(name)
    assert int(lines[pos+2])==len(expected)
    assert lines[pos+3]==(str(start+1) if end==start+1 else f"{start+1}-{end}")
    codes = [s for page in range(start,end) for s in labels(page) if s in catalog]
    assert codes==sorted(expected),(group,codes)
print(f"Verified {len(texts)} pages, {len(categories)} categories, {len(catalog)} entries, "
      f"{sum(len(v) for v in groups.values())} command forms and {sum(map(len,targets.values()))} internal links.")
