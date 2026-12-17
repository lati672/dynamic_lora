"""Paired points with the full model as reference, by task and pair."""
from pathlib import Path
import csv
from html import escape
import math

folder=Path(__file__).resolve().parent/"results"
with (folder/"criteria.csv").open() as f:
    rows=list(csv.DictReader(f))
with (folder/"norms.csv").open() as f:
    gamma={(r["order"],r["pair"]):100*float(r["gamma"]) for r in csv.DictReader(f)}
out=['<svg xmlns="http://www.w3.org/2000/svg" width="1130" height="734" viewBox="0 0 1130 734">',
     '<title>Seed 43. Removing two QQP V blocks compared with removing the same weight norm uniformly.</title>',
     '<rect width="1130" height="734" fill="#fbfcfd"/>',
     '<g font-family="Arial, Helvetica, sans-serif">']
ink="#17334b"
block="#03655e"
uniform="#a44909"
def text(x,y,s,size=15,c=ink,align="start",w=400):
    out.append(f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" text-anchor="{align}" font-weight="{w}">{escape(str(s))}</text>')
def line(x,y,x1,y1,c="#ccdae0",w=1,dash="none"):
    out.append(f'<line x1="{x}" y1="{y}" x2="{x1}" y2="{y1}" stroke="{c}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
def marker(x,y,mode):
    if mode=="pair":
        out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{block}"/>')
    else:
        out.append(f'<path d="M{x},{y-7} l7,7 -7,7 -7,-7 Z" fill="{uniform}"/>')
text(32,43,"Joint removal of two QQP V blocks",28,w=700)
text(32,74,"O1    /    Seed 43    /    Accuracy change from the full model in percentage points",17)
marker(744,42,"pair")
text(760,48,"Pair off",16)
marker(898,42,"uniform")
text(913,48,"Matched scaling",16)
for x,label in [(28,"Pair"),(88,"Blocks"),(177,"Keep*")]:
    text(x,134,label,16,w=700)
for i,r in enumerate(rows):
    y=195+i*78
    text(28,y+5,"P"+r["pair"],18,w=700)
    text(88,y+5,"+".join("L"+str(int(s.split("-")[0])//4+1) for s in r["layers"].split(" + ")),16)
    text(176,y+5,f'{gamma[r["order"],r["pair"]]:.1f}%',16)
for i,t in enumerate(("mnli","qqp")):
    left=268+433*i
    width=384
    target=1 if i==0 else -.5
    vals=[float(r[k+t+"_pp"]) for r in rows for k in ("","uniform_")]
    low=min(-1.5,math.floor((min(vals)-.15)*2)/2)
    high=max(1.5,math.ceil((max(vals)+.15)*2)/2)
    def X(v):
        return left+width*(v-low)/(high-low)
    text(left,134,t.upper(),22,w=700)
    text(left+width,134,"Goal ≥ +1.0" if not i else "Goal ≥ −0.5",16,"#326b4c","end")
    out.append(f'<rect x="{X(target)}" y="154" width="{X(high)-X(target)}" height="472" fill="#e2f2e9" opacity=".75"/>')
    for j in range(round(low*2),round(high*2)+1):
        v=j/2
        if high-low>4 and j%2:continue
        line(X(v),154,X(v),626,"#9bafbd" if v==0 else "#d5dfe6",1.5 if v==0 else 1)
        text(X(v),650,f"{v:+g}" if v else "0",14,"#476378","middle")
    line(X(target),154,X(target),626,"#59876b",1.5,"5 4")
    for j,r in enumerate(rows):
        y=195+j*78
        a,b=[float(r[k+t+"_pp"]) for k in ("","uniform_")]
        line(X(a),y-10,X(b),y+10,"#93a6b4",1.5)
        for m,v,dy,c in (("pair",a,-10,block),("uniform",b,10,uniform)):
            x=X(v)
            marker(x,y+dy,m)
            sign=1 if x<left+width-51 else -1
            if v<0 and v<target and x-X(low)>48:
                sign=-1
            bg="#e2f2e9" if v>=target else "#fbfcfd"
            out.append(f'<rect x="{x+9 if sign>0 else x-45}" y="{y+dy-9}" width="36" height="18" fill="{bg}"/>')
            text(x+sign*12,y+dy+5,f"{v:+.1f}" if v else "0.0",15,c,"start" if sign>0 else "end",600)
line(28,672,1103,672)
text(30,705,"* Share retained in all 16 layers by the matched control. Shading marks the target range for each task.",16,"#415e72")
out.append("</g></svg>")
(folder/"pairs.svg").write_text("\n".join(out)+"\n")
