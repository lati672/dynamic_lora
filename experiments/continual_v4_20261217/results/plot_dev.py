"""Draw the V projection trade-off directly from gates.csv. Python standard library."""
import csv
from pathlib import Path

folder = Path(__file__).resolve().parent
with (folder/"gates.csv").open() as f:
    rows = [r for r in csv.DictReader(f) if r["site"]=="v_proj"]
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 460" role="img">',
       '<title>V projection on seed 42. Only full-dose intervention crosses the accuracy threshold. The NLL gap then reverses.</title>',
       '<rect width="1120" height="460" rx="14" fill="#f8fafc"/>',
       '<g font-family="Arial, Helvetica, sans-serif" fill="#162b3f">']


def label(x,y,txt,size=16,anchor="start",colour="#162b3f",weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{colour}">{txt}</text>')


def line(x,y,x2,y2,col,dash="",w=1):
    svg.append(f'<line x1="{x}" x2="{x2}" y1="{y}" y2="{y2}" stroke="{col}" stroke-width="{w}" stroke-dasharray="{dash or "none"}"/>')


label(36,43,"V projection   /   MNLI development set",25,weight=700)
label(36,70,"QQP adapter only, 16 layers  ·  1,000 examples per task  ·  seed 42",16,colour="#496276")
series = [("O1","#006f6e"),("O2","#984017")]
for i,(order,col) in enumerate(series):
    x = 900+100*i
    line(x,42,x+30,42,col,"" if i==0 else "6,3",3)
    label(x+39,48,order,17,colour=col,weight=700)

for x0,title,unit,field,lo,hi,ticks,threshold in [
        (102,"A   Accuracy gain over full","Percentage points  ·  target ≥ 1","mnli_gain_pp",0,1.6,[0,.5,1,1.5],1),
        (650,"B   NLL gap to matched random","Random mean − old direction  ·  × 10⁻³ nats  ·  target > 0",
         "random_same_dose",-.8,.8,[-.8,-.4,0,.4,.8],0)]:
    def y(v):
        return 374-190*(v-lo)/(hi-lo)
    label(x0-50,116,title,20,weight=700)
    label(x0-50,144,unit,15,colour="#496276")
    svg.append(f'<rect x="{x0-18}" width="426" y="184" height="{y(threshold)-184}" fill="#e1f1ea"/>')
    for t in ticks:
        line(x0-18,y(t),x0+408,y(t),"#5e796b" if t==threshold else "#d1dbe2","6,4" if t==threshold else "")
        label(x0-28,y(t)+5,f"{t:g}",14,"end")
    for i,(order,col) in enumerate(series):
        pts=[]
        for j,r in enumerate(sorted([r for r in rows if r["order"]==order],key=lambda r:float(r["dose"]))):
            v=float(r[field])*(1000 if field=="random_same_dose" else 1)
            x=x0+130*j
            pts.append((x,y(v)))
            if not i:
                label(x,401,f'{float(r["dose"]):.0%}',15,"middle")
        for a,b in zip(pts,pts[1:]):
            line(*a,*b,col,"" if i==0 else "7,4",3)
        for x,cy in pts:
            if i==0:
                svg.append(f'<circle cx="{x}" cy="{cy}" r="5.5" fill="{col}"/>')
            else:
                svg.append(f'<rect x="{x-4}" y="{cy-4}" width="8" height="8" stroke="{col}" stroke-width="2" fill="#fff"/>')
    label(x0+195,435,"Intervention strength",15,"middle",colour="#496276")
(folder/"v_dose.svg").write_text("\n".join(svg+["</g></svg>"])+"\n")
