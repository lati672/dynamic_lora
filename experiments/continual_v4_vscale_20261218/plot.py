"""Render the observed dose responses from the verified comparison table."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent/"results"
with (ROOT/"comparison.csv").open() as f:
    rows = {(r["order"],r["task"],r["method"]):r for r in csv.DictReader(f)}
methods = ["full","keep50","keep25","keep10","keep0"]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 650" role="img">',
       '<title>Effect of reducing the QQP V update, seed 42, MNLI and QQP development sets</title>',
       '<rect width="1100" height="650" rx="14" fill="#f8fafc"/>',
       '<g font-family="Arial,Helvetica,sans-serif">']


def label(x,y,text,size=15,anchor="start",col="#17334b",weight=400):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{col}" font-weight="{weight}">{text}</text>')


def line(x,y,x2,y2,col="#d7dee5",w=1,dash="none"):
    svg.append(f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash}"/>')


label(36,43,"QQP V update  /  retained fraction",26,weight=700)
label(36,73,"Seed 42   ·   1,000 development examples per task   ·   all changes relative to full",16)
series=[("O1","#006960"),("O2","#a54610")]
for i,(order,col) in enumerate(series):
    x=880+i*95
    line(x,40,x+30,40,col,3,("none","6,4")[i])
    label(x+36,45,order,17,col=col,weight=700)
for colidx,task in enumerate(("mnli","qqp")):
    x0=100+520*colidx
    label(x0-36,120,task.upper(),21,weight=700)
    for idx,key in enumerate(("gain_pp","nll_change")):
        y0=170+239*idx
        label(x0-36,y0-16,("Accuracy gain (pp)","NLL reduction (× 0.001)")[idx],15)
        def val(o,m):
            return float(rows[o,task,m][key]) * (1 if idx==0 else -1000)
        values=[val(o,m) for o,_ in series for m in methods]
        lo,hi = ((-0.5,2) if idx==0 else (-10,40))
        assert min(values)>=lo and max(values)<=hi, (min(values),max(values))
        def y(v):
            return y0+150*(hi-v)/(hi-lo)
        for j in range(6):
            t=lo+(hi-lo)*j/5
            line(x0-6,y(t),x0+390,y(t),"#758ca2" if not t else "#d7dee5",1)
            label(x0-16,y(t)+5,f"{t:g}",14,"end")
        for i,(order,col) in enumerate(series):
            points=[(x0+95*j,y(val(order,m))) for j,m in enumerate(methods)]
            for a,b in zip(points,points[1:]):
                line(*a,*b,col,3,("none","6,4")[i])
            for x,cy in points:
                if not i:
                    svg.append(f'<circle cx="{x}" cy="{cy}" r="5" fill="{col}"/>')
                else:
                    svg.append(f'<rect x="{x-3}" y="{cy-3}" width="6" height="6" stroke="{col}" stroke-width="2" fill="white"/>')
        for j,text in enumerate(("100%","50%","25%","10%","0%")):
            label(x0+j*95,y0+173,text,14,"middle")
label(550,627,"Ordered conditions, equally spaced   ·   higher values are better in all panels",15,"middle")
(ROOT/"dose.svg").write_text("\n".join(svg+["</g></svg>"])+"\n")
