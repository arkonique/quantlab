"""Standalone interactive reports, printable static charts and terminal sparklines."""
from html import escape
from pathlib import Path
import math
import shutil
import tempfile
import textwrap
import uuid
import webbrowser

import numpy as np
import pandas as pd

from .research import Report, panel

INK = "#152e43"
MUTED = "#506a7f"
BG = "#eff4f6"
GRID = "#e1eaee"
PALETTE = ["#007b73","#d47923","#456bb3","#944d94","#bd405a","#658e37"]


def fmt(v):
    if v is None or pd.isna(v):
        return "--"
    if isinstance(v,(float,np.floating)):
        return f"{v:,.5g}" if abs(v)<1 else f"{v:,.3f}".rstrip("0").rstrip(".")
    return str(v)


def chart(lab):
    m,d = lab.market,lab.frame
    last = d.iloc[-1]
    metrics = {"Last":last.close,"Change %":100*(last.close/d.close.iloc[-2]-1),
               "High":last.high,"Low":last.low,"Volume":last.volume,"Bars":len(d)}
    cols = ["open","high","low","close"]
    extra = []
    for name,item in m.studies.items():
        keys = [k for k in d if k==name or k.startswith(name+"_")]
        if item.panel:
            extra.append(panel(name.upper(),d[keys]))
        else:
            cols.extend(keys)
    price = d[cols].copy()
    for key,v in m.levels.items():
        price[key] = v
    panels = [panel("Price",price,"candle"),panel("Volume",d[["volume"]],"bar"),*extra]
    if m.bins:
        vp = m.volume_profile()
        metrics["POC bin"] = vp.idxmax()
        panels.append(panel("Volume by price | "+("tape" if m.tape is not None else "bar estimate"),vp,"profile"))
    if m.book:
        for side,book in m.book.sides.items():
            panels.append(panel(side.title()+" depth | "+m.book.source+" "+str(m.book.time or "")[:19],book.head(20),"profile"))
    if m.tape is not None:
        panels.append(panel("Signed volume | "+m.tape.attrs.get("source","file"),m.tape.delta.cumsum()))
    return Report(lab.symbol,metrics,panels,note=f"{m.source} | {d.index[0]} to {d.index[-1]}" + (" | "+", ".join(m.levels) if m.levels else ""))


def prepared(frame,kind):
    if kind=="hist":
        n,edges = np.histogram(frame.iloc[:,0],bins=32)
        return pd.DataFrame({"Count":n},index=(edges[:-1]+edges[1:])/2)
    return frame


def interactive(report,path,live=False):
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.offline import get_plotlyjs
    from plotly.subplots import make_subplots
    blocks = []
    groups = [[p] for p in report.panels]
    if report.panels[0][2]=="candle":
        linked = [p for p in report.panels if isinstance(p[1].index,pd.DatetimeIndex)]
        groups = [linked]+[[p] for p in report.panels if not isinstance(p[1].index,pd.DatetimeIndex)]
    for group in groups:
        main = group[0][2]=="candle"
        fig = make_subplots(rows=len(group),cols=1,shared_xaxes=True,
                            row_heights=[3]+[1]*(len(group)-1),vertical_spacing=.06/len(group))
        for i,(title,frame,kind) in enumerate(group,1):
            df = prepared(frame,kind)
            if kind=="candle":
                fig.add_trace(go.Candlestick(x=df.index,open=df.open,high=df.high,low=df.low,
                              close=df.close,name="OHLC",increasing_line_color=PALETTE[0],
                              decreasing_line_color=PALETTE[4]),row=i,col=1)
                df = df.iloc[:,4:]
            for j,(key,s) in enumerate(df.items()):
                color = PALETTE[(j+int(kind=="candle"))%len(PALETTE)]
                if kind=="profile":
                    trace = go.Bar(x=s,y=s.index,orientation="h",name=key,marker_color=color)
                elif kind in ("hist","bar"):
                    trace = go.Bar(x=s.index,y=s,name=key,marker_color=color)
                else:
                    trace = go.Scatter(x=s.index,y=s,name=key,mode="markers" if s.isna().mean()>.65 else "lines",
                             line=dict(color=color,width=1.8,dash="dot" if s.nunique()==1 else "solid"),
                             fill="tonexty" if key in ("Median","P95") and title=="Path percentiles" else None)
                fig.add_trace(trace,row=i,col=1)
        fig.update_layout(height=470+155*(len(group)-1) if main else 335,margin=dict(l=54,r=24,b=35,t=20),
                          hovermode="x unified",paper_bgcolor="white",plot_bgcolor="white",
                          font=dict(color=INK,family="Arial"),legend=dict(orientation="h",y=1.01,yanchor="bottom"))
        fig.update_xaxes(rangeslider_visible=False,gridcolor=GRID)
        fig.update_yaxes(gridcolor=GRID,zerolinecolor=MUTED)
        widget = pio.to_html(fig,full_html=False,include_plotlyjs=False,config={"displaylogo":False,"responsive":True})
        blocks.append(f'<article class="{"wide" if main or len(groups)==1 else ""}"><h2>{escape(group[0][0])}</h2>{widget}</article>')
    cards = "".join(f"<div><small>{escape(k)}</small><b>{escape(fmt(v))}</b></div>" for k,v in report.metrics.items())
    table = ""
    if not report.table.empty:
        table = "<article class=wide><h2>Detail / first 200 rows</h2>"+report.table.head(200).to_html(index=False,float_format=fmt,na_rep="--")+"</article>"
    refresh = ""
    if live:
        # A tiny local script can be refreshed from file:// without an HTTP server or fetch permissions.
        version = uuid.uuid4().hex
        refresh = """<script>window.qlUpdate=v=>{if(v!=='VERSION')location.reload()};
        setInterval(()=>{const s=document.createElement('script');s.src='revision.js?'+Date.now();
        s.onload=s.onerror=()=>s.remove();document.head.append(s)},1500)</script>""".replace("VERSION",version)
    html = """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1">
    <title>QuantLab 1 | """+escape(report.title)+"""</title><style>
    *{box-sizing:border-box}body{background:#eff4f6;color:#152e43;margin:0 auto;max-width:1480px;font:15px Arial;padding:3vw}
    header{border-left:5px solid #007b73;padding-left:20px}strong{color:#007b73;letter-spacing:3px;font-size:12px}
    h1{font-size:32px;margin:8px 0}h2{font-size:17px;margin:6px 10px 18px}p,small{color:#506a7f}
    section,main{display:grid;gap:12px;margin:22px 0;grid-template-columns:repeat(auto-fit,minmax(155px,1fr))}
    section div,article{background:white;padding:18px;border-radius:10px;min-width:0;overflow:auto}
    b{display:block;font-size:21px;margin-top:7px;font-variant-numeric:tabular-nums}
    main{grid-template-columns:1fr 1fr}.wide{grid-column:1/-1}table{width:100%;border-collapse:collapse;border:0}
    th,td{text-align:right;padding:9px;border:0;border-bottom:1px solid #e1eaee}
    @media(max-width:800px){main{display:block}article{margin-bottom:14px}}
    @media print{article{break-inside:avoid}.modebar{display:none}}
    </style><script>"""+get_plotlyjs()+"""</script><header><strong>QUANTLAB &nbsp; / &nbsp; 01</strong><h1>"""+escape(report.title)+\
        "</h1><p>"+escape(report.note)+"</p></header><section>"+cards+"</section><main>"+"".join(blocks)+table+"</main>"+refresh
    if live:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(html,encoding="utf8")
        tmp.replace(path)
        (path.parent/"revision.js").write_text(f"qlUpdate('{version}')",encoding="ascii")
    else:
        path.write_text(html,encoding="utf8")


class LiveChart:
    def __init__(self,home):
        folder = home/"charts"
        folder.mkdir(exist_ok=True)
        self.path = Path(tempfile.mkdtemp(dir=folder))/"chart.html"

    def update(self,lab):
        interactive(chart(lab),self.path,True)

    def open(self,lab):
        self.update(lab)
        webbrowser.open(self.path.as_uri())
        return self.path


def static(report,path):
    from PIL import Image, ImageDraw, ImageFont
    def font(size,bold=False):
        for family in ("arial","Arial","DejaVuSans"):
            try:
                suffix = ("-Bold" if family=="DejaVuSans" else "bd") if bold else ""
                return ImageFont.truetype(family+suffix+".ttf",size)
            except OSError:
                pass
        return ImageFont.load_default(size=size)
    small,body,head,large = font(16),font(19),font(23,True),font(34,True)
    note = textwrap.wrap(report.note,136)
    cards_y = 106+24*len(note)
    y = cards_y+94*math.ceil(len(report.metrics)/5)+10
    boxes = []
    for title,df,kind in report.panels:
        full = report.panels[0][2]=="candle" or len(report.panels)==1
        h = 510 if kind=="candle" else 370
        x = 40 if full or len(boxes)%2==0 else 808
        boxes.append((x,y,1520 if full else 752,h))
        if full or x>40:
            y += h+16
    if not full and len(boxes)%2:
        y += 386
    im = Image.new("RGB",(1600,y+30),BG)
    draw = ImageDraw.Draw(im)
    def label(x,y,text,face=small,color=INK,anchor="lt"):
        draw.text((x,y),str(text),font=face,fill=color,anchor=anchor)
    label(42,26,"QUANTLAB   /   01",body,PALETTE[0])
    label(42,55,report.title[:65],large)
    for j,line in enumerate(note):
        label(42,103+24*j,line,small,MUTED)
    for i,(k,v) in enumerate(report.metrics.items()):
        x,top = 40+307*(i%5),cards_y+94*(i//5)
        draw.rounded_rectangle((x,top,x+292,top+80),10,"white")
        label(x+18,top+13,k,small,MUTED)
        label(x+18,top+40,fmt(v),head)
    for (title,frame,kind),(x,y,w,h) in zip(report.panels,boxes):
        draw.rounded_rectangle((x,y,x+w,y+h),12,"white")
        label(x+22,y+21,title,head)
        df = prepared(frame,kind)
        if df.empty or not np.isfinite(df.values).any():
            label(x+28,y+100,"No observations",body,MUTED)
            continue
        lo,hi = np.nanmin(df.values),np.nanmax(df.values)
        bars = kind in ("bar","profile","hist")
        if bars:
            lo,hi = min(lo,0),max(hi,0)
        if hi==lo:
            hi += 1
        left,right,bottom,top = x+110,x+w-28,y+h-48,y+83
        def Y(v):
            return bottom-(v-lo)/(hi-lo)*(bottom-top)
        step = (right-left)/len(df)
        def X(i):
            return left+(i+.5)*step
        for v in np.linspace(lo,hi,5):
            draw.line((left,Y(v),right,Y(v)),GRID,2)
            label(left-10,Y(v),f"{v:.4g}",small,MUTED,"rm")
        for i in np.unique(np.linspace(0,len(df)-1,5,dtype=int)):
            v = df.index[i]
            label(X(i),bottom+15,v.strftime("%Y-%m-%d") if isinstance(v,pd.Timestamp) else fmt(v),small,MUTED,"mt")
        if kind=="candle":
            for i,(o,hi_,lo_,c) in enumerate(df.iloc[:,:4].values):
                color = PALETTE[0 if c>=o else 4]
                draw.line((X(i),Y(hi_),X(i),Y(lo_)),color,1)
                draw.line((X(i),Y(o),X(i),Y(c)),color,max(1,int(step*.72)))
            df = df.iloc[:,4:]
        cursor = x+24
        for j,(name,s) in enumerate(df.items()):
            color = PALETTE[(j+int(kind=="candle"))%len(PALETTE)]
            if cursor+draw.textlength(name,font=small)<right:
                label(cursor,y+54,name,small,color)
                cursor += draw.textlength(name,font=small)+25
            prev = None
            for i,v in enumerate(s):
                if not math.isfinite(v):
                    prev = None
                    continue
                if bars:
                    pos = X(i)+step*((j+.5)/len(df.columns)-.5)*.86
                    draw.line((pos,Y(0),pos,Y(v)),color,max(1,int(step*.8/len(df.columns))))
                elif prev:
                    draw.line((*prev,X(i),Y(v)),color,3)
                else:
                    draw.ellipse((X(i)-2,Y(v)-2,X(i)+2,Y(v)+2),color)
                prev = (X(i),Y(v))
    im.save(path,resolution=135,quality=95)


def export(report,path):
    path = Path(path).expanduser().resolve()
    ext = path.suffix.lower()
    if ext==".html":
        interactive(report,path)
    elif ext in (".png",".jpg",".jpeg",".pdf"):
        static(report,path)
    elif ext==".csv" and not report.table.empty:
        report.table.to_csv(path,index=False)
    else:
        raise ValueError("Use .html, .pdf, .png, .jpg or .csv (nonempty results)")
    return path


def terminal(report,ascii_only=False):
    chars = " .:-=+*#%@" if ascii_only else "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"
    width = max(12,min(100,shutil.get_terminal_size().columns-28))
    lines = [report.title, report.note]
    for title,frame,kind in report.panels:
        df = prepared(frame,kind)
        lines.append("  "+title)
        if kind=="candle":
            view = df.iloc[-width:,:4]
            low,high = view.low.min(),view.high.max()
            grid = [[" "]*len(view) for _ in range(11)]
            def row(v):
                return round(10*(high-v)/(high-low or 1))
            for x,(o,h,l,c) in enumerate(view.values):
                for y in range(row(h),row(l)+1):
                    grid[y][x] = "|" if ascii_only else "\u2502"
                for y in range(row(max(o,c)),row(min(o,c))+1):
                    grid[y][x] = ("+" if c>=o else "-") if ascii_only else ("\u2588" if c>=o else "\u2591")
            for y,cells in enumerate(grid):
                lines.append(f"{high-(high-low)*y/10:>12.5g} "+ "".join(cells))
            df = df.iloc[:,4:]
        for name,s in df.items():
            if s.empty or s.dropna().empty:
                continue
            v = s.to_numpy()
            lo,hi = np.nanmin(v),np.nanmax(v)
            values = v[np.linspace(0,len(v)-1,min(width,len(v)),dtype=int)]
            spark = "".join(chars[round((x-lo)/(hi-lo or 1)*(len(chars)-1))] if np.isfinite(x) else " " for x in values)
            lines.append(f"{name[:12]:>12} {spark} {fmt(v[-1])}")
    lines.append("  ".join(f"{k} {fmt(v)}" for k,v in report.metrics.items()))
    return "\n".join(lines)
