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
    side = poc = None
    notes = [m.source, f"{d.index[0]} to {d.index[-1]}", *m.levels]
    # A refresh may move the market outside a pinned range or detach a tape.
    # Never leave a stale line on screen or prevent the rest of the chart updating.
    if m.bins:
        try:
            vp = m.volume_profile()
            side = m.placement, vp
            info = vp.attrs
            notes.append(f"{info['source']} ({info['observations']} observations)")
            if "poc" in info:
                metrics["Profile POC"] = info["poc"]
        except ValueError as exc:
            notes.append(f"Profile unavailable: {exc}")
    if m.poc_options is not None:
        try:
            if side and m.poc_options == dict(bins=m.bins, **m.profile_options):
                poc = metrics.pop("Profile POC")
            else:
                dist = m.distribution(**m.poc_options)
                poc = dist.attrs["poc"]
                notes.append("POC | "+dist.attrs["source"])
            metrics["POC"] = poc
        except ValueError as exc:
            notes.append(f"POC unavailable: {exc}")
    panels = [panel("Price",price,"candle"),panel("Volume",d[["volume"]],"bar"),*extra]
    if m.book:
        for direction,book in m.book.sides.items():
            panels.append(panel(direction.title()+" depth | "+m.book.source+" "+str(m.book.time or "")[:19],book.head(20),"profile"))
    if m.tape is not None:
        panels.append(panel("Signed volume | "+m.tape.attrs.get("source","file"),m.tape.delta.cumsum()))
    return Report(lab.symbol,metrics,panels,note=" | ".join(notes),side_profile=side,poc=poc)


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
        if main and report.poc is not None:
            fig.add_hline(y=report.poc, row=1, col=1, line_color=PALETTE[1],
                          line_dash="dash", annotation_text="POC "+fmt(report.poc))
        if main and report.side_profile:
            placement, vp = report.side_profile
            left = placement=="vl"
            # Give volume an independent horizontal scale on the candle price axis.
            fig.update_xaxes(domain=[.21,1] if left else [0,.79])
            axis = str(len(group)+1)
            fig.update_layout(**{"xaxis"+axis:dict(domain=[0,.19] if left else [.81,1],
                anchor="y", visible=False, fixedrange=True,
                range=[0,vp.max()*1.03][::(-1 if left else 1)])})
            colors = [PALETTE[1] if p==vp.attrs.get("poc") else PALETTE[2] for p in vp.index]
            width = (vp.attrs["high"]-vp.attrs["low"])/len(vp)
            fig.add_trace(go.Bar(x=vp.values,y=vp.index,orientation="h",xaxis="x"+axis,yaxis="y",
                marker_color=colors, width=.92*width or max(abs(vp.index[0])*1e-4,1e-8),
                name=vp.attrs["source"],hovertemplate="Price %{y}<br>"+vp.name+" %{x}<extra></extra>"))
            fig.update_layout(hovermode="closest")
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
        side = report.side_profile if kind=="candle" else None
        poc = report.poc if kind=="candle" else None
        if side:
            placement, vp = side
            lo,hi = min(lo,vp.attrs["low"]),max(hi,vp.attrs["high"])
        if poc is not None:
            lo,hi = min(lo,poc),max(hi,poc)
        if hi==lo:
            hi += 1
        left,right,bottom,top = x+110,x+w-28,y+h-48,y+83
        axis = left
        if side:
            if placement=="vl":
                left += 268
            else:
                right -= 268
        def Y(v):
            return bottom-(v-lo)/(hi-lo)*(bottom-top)
        step = (right-left)/len(df)
        def X(i):
            return left+(i+.5)*step
        for v in np.linspace(lo,hi,5):
            draw.line((left,Y(v),right,Y(v)),GRID,2)
            label(axis-10,Y(v),f"{v:.4g}",small,MUTED,"rm")
        for i in np.unique(np.linspace(0,len(df)-1,5,dtype=int)):
            v = df.index[i]
            label(X(i),bottom+15,v.strftime("%Y-%m-%d") if isinstance(v,pd.Timestamp) else fmt(v),small,MUTED,"mt")
        if kind=="candle":
            for i,(o,hi_,lo_,c) in enumerate(df.iloc[:,:4].values):
                color = PALETTE[0 if c>=o else 4]
                draw.line((X(i),Y(hi_),X(i),Y(lo_)),color,1)
                draw.line((X(i),Y(o),X(i),Y(c)),color,max(1,int(step*.72)))
            df = df.iloc[:,4:]
        if side:
            origin = left-12 if placement=="vl" else right+12
            length = (-246 if placement=="vl" else 246)/vp.max()
            thickness = max(1,int(.92*(bottom-top)*(vp.attrs["high"]-vp.attrs["low"])/(hi-lo)/len(vp)))
            for p,size in vp.items():
                if size>0:
                    shade = PALETTE[1] if p==vp.attrs.get("poc") else PALETTE[2]
                    draw.line((origin,Y(p),origin+length*size,Y(p)),shade,thickness)
            label(origin+length*vp.max()/2,bottom+15,vp.name.title()+" by price",small,MUTED,"mt")
        if poc is not None:
            for start in range(left,right,16):
                draw.line((start,Y(poc),start+9,Y(poc)),PALETTE[1],3)
            label((left+right)/2,Y(poc)-3,"POC "+fmt(poc),small,PALETTE[1],"mb")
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


def terminal(report,ascii_only=False,*,color=False):
    from .console import style
    chars = " .:-=+*#%@" if ascii_only else "\u2581\u2582\u2583\u2584\u2585\u2586\u2587\u2588"
    width = max(12,min(100,shutil.get_terminal_size().columns-28))
    lines = [style(report.title,"title",color), style(report.note,"quiet",color)]
    for title,frame,kind in report.panels:
        df = prepared(frame,kind)
        lines.append("  "+style(title,"label",color))
        if kind=="candle":
            side = report.side_profile
            space = min(15,width//3) if side else 0
            view = df.iloc[-(width-space):,:4]
            candles = view.to_numpy()
            low,high = float(np.nanmin(candles[:,2])),float(np.nanmax(candles[:,1]))
            if report.poc is not None:
                low,high = min(low,report.poc),max(high,report.poc)
            if side:
                placement, vp = side
                low,high = min(low,vp.attrs["low"]),max(high,vp.attrs["high"])
            grid = [[" "]*len(view) for _ in range(11)]
            def row(v):
                return round(10*(high-v)/(high-low or 1))
            for x,(o,h,l,c) in enumerate(candles.tolist()):
                for y in range(row(h),row(l)+1):
                    grid[y][x] = "|" if ascii_only else "\u2502"
                for y in range(row(max(o,c)),row(min(o,c))+1):
                    grid[y][x] = ("+" if c>=o else "-") if ascii_only else ("\u2588" if c>=o else "\u2591")
            if report.poc is not None:
                at = row(report.poc)
                grid[at] = ["." if s==" " else s for s in grid[at]]
            if side:
                amounts = np.zeros(11)
                for p,v in vp.items():
                    amounts[row(p)] += v
            for y,cells in enumerate(grid):
                row_text = "".join(cells)
                if color:
                    up,down = ("+","-") if ascii_only else ("\u2588","\u2591")
                    row_text = row_text.replace(up,style(up,"good",True)).replace(down,style(down,"bad",True))
                if side:
                    bar = ("#" if ascii_only else "\u2588")*round((space-1)*amounts[y]/amounts.max())
                    row_text = (bar.rjust(space-1)+" "+row_text if placement=="vl" else row_text+" "+bar)
                if report.poc is not None and y==row(report.poc):
                    row_text += " POC"
                lines.append(f"{high-(high-low)*y/10:>12.5g} "+row_text)
            df = df.iloc[:,4:]
        for name,s in df.items():
            v = s.to_numpy()
            if not len(v) or pd.isna(v).all():
                continue
            lo,hi = float(np.nanmin(v)),float(np.nanmax(v))
            values = v[np.linspace(0,len(v)-1,min(width,len(v)),dtype=int)]
            spark = "".join(chars[round((x-lo)/(hi-lo or 1)*(len(chars)-1))] if math.isfinite(x) else " " for x in values.tolist())
            lines.append(f"{name[:12]:>12} "+style(spark,"label",color)+" "+fmt(v[-1]))
    lines.append("  ".join(f"{k} {fmt(v)}" for k,v in report.metrics.items()))
    return "\n".join(lines)
