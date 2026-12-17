"""Plot individual seed effects and the prespecified decision rules."""
from pathlib import Path
import csv
import math
from html import escape

root=Path(__file__).resolve().parent/"results"
with (root/"by_seed.csv").open() as f:
    data={(int(r["seed"]),r["order"],r["task"],int(r["keep_pct"])):float(r["delta_pp"]) for r in csv.DictReader(f)}
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="749" viewBox="0 0 1120 749">',
     '<title>Accuracy versus retained QQP V update by training seed</title>',
     '<rect width="1120" height="749" fill="#fbfcfc"/>',
     '<g font-family="Arial, Helvetica, sans-serif">']
def line(x,y,x1,y1,col="#d1dce1",w=1,dash="none"):
    out.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def txt(x,y,s,size=16,col="#193246",anchor="start",weight=400):
    out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(s))}</text>')
colors={42:"#3165ae",43:"#b04b13",44:"#047362"}
def marker(x,y,s):
    c=colors[s]
    if s==42:out.append(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{c}"/>')
    if s==43:out.append(f'<rect x="{x-4}" y="{y-4}" width="8" height="8" fill="{c}"/>')
    if s==44:out.append(f'<path d="M{x},{y-5.5} l5.5,9.5 h-11 Z" fill="{c}"/>')
txt(38,42,"Retaining more of the QQP V update",29,weight=700)
txt(38,72,"Accuracy change from the full model, in percentage points",17)
for i,s in enumerate(colors):
    x=714+i*125
    line(x,44,x+26,44,colors[s],2)
    marker(x+13,44,s)
    txt(x+34,49,f"Seed {s}",15)
steps=[0,10,25,50,100]
for col,task in enumerate(("mnli","qqp")):
    left=89+col*531
    width=439
    target=1 if col==0 else -.5
    txt(left,119,task.upper(),22,weight=700)
    txt(left+width,119,"Gain ≥ +1.0 pp" if col==0 else "Loss ≤ 0.5 pp",16,"#275d47","end")
    for row,o in enumerate(("O1","O2")):
        top=148+row*266
        ht=204
        def X(p):return left+width*p/100
        def Y(v):return top+ht*(2-v)/4
        assert max(abs(data[s,o,task,p]) for s in colors for p in steps)<=2
        out.append(f'<rect x="{left}" y="{top}" width="{width}" height="{Y(target)-top}" fill="#e5f3eb"/>')
        if not col:txt(12,top+106,o,18,weight=700)
        for tick in (-2,-1,0,1,2):
            line(left,Y(tick),X(100),Y(tick),"#8b9faa" if tick==0 else "#d6dedf")
            txt(left-13,Y(tick)+5,f"{tick:+}" if tick else "0",14,"#506370","end")
        for p in steps:
            line(X(p),top,X(p),top+ht,"#d6dedf")
            txt(X(p),top+ht+24,f"{p}%",15,"#415365","middle")
        line(left,Y(target),X(100),Y(target),"#3d7a5b",1.5,"5 4")
        for s,c in colors.items():
            points=[(X(p),Y(data[s,o,task,p])) for p in steps]
            for a,b in zip(points,points[1:]):line(*a,*b,c,2.4)
            for x,y in points[:-1]:marker(x,y,s)
        out.append(f'<circle cx="{X(100)}" cy="{Y(0)}" r="4.5" fill="#20394c"/>')
txt(560,688,"Fraction of the new QQP V update retained across all 16 layers",18,anchor="middle")
txt(560,722,"Green bands mark the target range. Lines connect measured settings only. All seeds share the same development items.",15,"#506370","middle")
out.append("</g></svg>")
(root/"doses.svg").write_text("\n".join(out)+"\n")
