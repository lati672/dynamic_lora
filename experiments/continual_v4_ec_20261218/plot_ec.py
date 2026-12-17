"""Plot the prespecified paired accuracy thresholds using only stdlib."""
from pathlib import Path
from html import escape
import math
import csv

folder=Path(__file__).resolve().parent/"results"
with (folder/"criteria.csv").open() as f:
    rows=list(csv.DictReader(f))
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 578" width="1080" height="578" role="img">',
     '<title>Accuracy changes by training seed and order relative to 100% retention</title>',
     '<rect width="1080" height="578" rx="12" fill="#fafbfc"/>',
     '<g font-family="Arial, Helvetica, sans-serif" fill="#172f44">']
def label(x,y,s,size=16,align="start",color="#172f44",weight=400):
    out.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{weight}">{escape(s)}</text>')
def line(x,y,u,v,color,w=1,dash="none"):
    out.append(f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def point(x,y,p):
    if p=="0":
        out.append(f'<circle cx="{x}" cy="{y}" r="6.5" fill="#10635b" stroke="white" stroke-width="1.4"/>')
    else:
        out.append(f'<path d="M{x},{y-7} l7,7 -7,7 -7,-7 Z" fill="#ae4f13" stroke="white" stroke-width="1.4"/>')
label(32,41,"Accuracy change after reducing the QQP V update",27,weight=700)
label(32,75,"Percentage points relative to the full model in each row",17,color="#496275")
for i,p in enumerate(("0","10")):
    point(780+i*132,68,p)
    label(794+i*132,74,p+"% retained",15)
label(32,136,"Seed   Order",16,weight=700)
for i,(s,o) in enumerate((s,o) for s in ("42","43","44") for o in ("O1","O2")):
    y=188+i*51
    label(43,y+5,s,17,weight=700)
    label(100,y+5,o,17)
    if i in (1,3): line(32,y+26,1050,y+26,"#b8c7cf")

vals=[float(r[k]) for r in rows for k in ("mnli_pp","qqp_pp")]
lim=max(2,math.ceil(max(abs(v) for v in vals)))
for i,(task,target) in enumerate([("mnli",1),("qqp",-.5)]):
    left=168+459*i
    width=395
    def pos(x):
        return left+(x+lim)*width/(2*lim)
    label(left,134,task.upper(),21,weight=700)
    label(left+width,134,("Target  +1.0 pp" if i==0 else "Tolerance  −0.5 pp"),16,"end","#365f56")
    out.append(f'<rect x="{pos(target)}" y="156" width="{pos(lim)-pos(target)}" height="315" fill="#dbeee6" opacity="0.75"/>')
    for v in range(-lim,lim+1):
        line(pos(v),156,pos(v),471,"#7c94a3" if v==0 else "#d3dfe3",1.4 if v==0 else 1)
        label(pos(v),496,f"{v:+}" if v else "0",15,"middle","#41586c")
    line(pos(target),156,pos(target),471,"#447f6e",1.6,"6 4")
    for r in rows:
        p=r["keep_pct"]
        y=188+(int(r["seed"])-42)*102+(51 if r["order"]=="O2" else 0)+(-9 if p=="0" else 9)
        v=float(r[task+"_pp"])
        point(pos(v),y,p)
        right=v<lim-.35
        label(pos(v)+(11 if right else -11),y+5,f"{v:+.1f}",14,"start" if right else "end", "#124b48" if p=="0" else "#893907",600)
line(32,518,1048,518,"#b8c7cf")
label(32,550,"Shading marks the prespecified range for each task. Seed 42 was exploratory. Seeds 43 and 44 are replications.",16,color="#476071")
out.append('</g></svg>')
(folder/"accuracy.svg").write_text("\n".join(out)+"\n")
