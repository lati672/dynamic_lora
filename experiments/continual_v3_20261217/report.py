"""Rebuild lightweight, paired summaries using completed records only."""
from collections import defaultdict
from statistics import mean,stdev
from html import escape
from common import OUT,STACK,SEEDS,ORDERS,A,V2,read,write,csv_rows,save_table,utc

def grouped(rows,keys,values):
    groups=defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    table=[]
    for ids,subset in sorted(groups.items()):
        seeds={r["seed"] for r in subset}
        assert len(seeds)==len(subset)
        rec=dict(zip(keys,ids),n_seeds=len(seeds))
        for k in values:
            vals=[r[k] for r in subset]
            rec[k+"_mean"]=mean(vals)
            rec[k+"_sd"]=stdev(vals) if len(vals)>1 else None
        table.append(rec)
    return table

def heatmap(rows,path):
    # Cells are per-seed mean changes in percentage points, shown only with three seeds.
    groups=defaultdict(dict)
    for r in rows:
        if r["n_seeds"]==3 and r["mode"]=="full" and r["tag"]=="core":
            groups[r["order"],r["branch"]][r["old"],r["new"]]=r["old_pp_mean"]
    if not groups:
        return
    s=[f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{len(groups)*285+42}">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<g font-family="sans-serif" font-size="13" fill="#192d42">',
       '<text x="12" y="20">Old task accuracy change (pp), three seeds. Rows: old task. Columns: new task.</text>']
    for g,((order,b),m) in enumerate(sorted(groups.items())):
        top=285*g+48
        s.append(f'<text x="12" y="{top}" font-weight="bold">{order} / {escape(b)}</text>')
        for i,old in enumerate(ORDERS[order]):
            y=top+37+i*32
            s.append(f'<text x="12" y="{y+19}">{old}</text>')
            for j,new in enumerate(ORDERS[order]):
                x=110+j*98
                if i==0:
                    s.append(f'<text x="{x+47}" y="{top+28}" text-anchor="middle">{new}</text>')
                if (old,new) not in m:
                    continue
                v=m[old,new]
                color="#cd512e" if v<0 else "#148576"
                opacity=min(.7,abs(v)/12)
                s.extend([f'<rect x="{x}" y="{y}" width="94" height="30" fill="{color}" opacity="{opacity:.3f}"/>',
                          f'<text x="{x+47}" y="{y+20}" text-anchor="middle">{v:+.2f}</text>'])
    path.write_text("".join(s)+"</g></svg>")

def summarize(records,ppls):
    path=OUT/"summary"
    path.mkdir(parents=True,exist_ok=True)
    rows,controls=[],[]
    for rec in records:
        order,b,seed,j,old=rec["key"]
        ident=dict(order=order,branch=b,seed=seed,stage=j+1,old=old,new=rec["new"],tag=rec["tag"])
        for mode,m in rec["modes"].items():
            a,c=m["old"],m["new"]
            rows.append(dict(**ident,mode=mode,old_n=a["n"],old_nll=a["nll"],
                old_delta_nll=a["delta_nll"],old_kl=a["kl"],old_pct=a["accuracy_pct"],
                old_pp=a["delta_pp"],lost=a["lost"],gained=a["gained"],changed=a["changed"],
                new_pct=c["accuracy_pct"],new_pp=c["delta_pp"],new_delta_nll=c["delta_nll"],
                new_kl=c["kl"],seconds_per_event=rec["seconds"],peak_gib=rec["peak_gib"]))
        m=rec["modes"]
        if "remove_residual" in m:
            p=m["remove_residual"]
            diff={name:m[name]["old"]["nll"]-p["old"]["nll"]
                  for name in ["full","scale","random_matched"]}
            controls.append(dict(**ident,versus_full=diff["full"],versus_scale=diff["scale"],
                versus_random=diff["random_matched"],new_pp=p["new"]["delta_pp"],
                old_pp=p["old"]["delta_pp"],beats_controls=int(min(diff["scale"],diff["random_matched"])>0)))
    save_table(path/"behavior.csv",rows)
    keys=["order","branch","stage","old","new","tag"]
    by=grouped(rows,keys+["mode"],["old_delta_nll","old_kl","old_pp","lost","gained","new_pp","new_delta_nll"])
    save_table(path/"by_event.csv",by)
    heatmap(by,path/"heatmap.svg")
    save_table(path/"paired_controls.csv",controls)
    save_table(path/"paired_stats.csv",grouped(controls,keys,["versus_full","versus_scale","versus_random","new_pp","old_pp"]))
    gate={}
    for order in ORDERS:
        x=[r for r in controls if r["branch"]==STACK and r["order"]==order and r["tag"]=="core"
           and r["old"]=="mnli" and r["new"]=="qqp"]
        if len(x)==3:
            positive=sum(r["beats_controls"] for r in x)
            avg={k:mean(r[k] for r in x) for k in ["versus_scale","versus_random","versus_full","new_pp"]}
            gate[order]=dict(**avg,positive=positive,passes=positive>=2 and
                             min(avg["versus_scale"],avg["versus_random"])>0)
    save_table(path/"ppl.csv",ppls)
    ref={(r["branch"],int(r["seed"])):r for r in csv_rows(A/"per_checkpoint.csv")
         if r["stage"]=="fever" and r["branch"]!="base"}
    ref.update({("single192",int(r["seed"])):r for r in csv_rows(V2/"B/results.csv")})
    o2={(r["branch"],int(r["seed"])):r for r in ppls if r["order"]=="O2" and r["stage"]=="fever"}
    paired=[]
    for s in SEEDS:
        for left,right in [("single192",STACK),(STACK,"single")]:
            if (left,s) not in o2 or (right,s) not in o2:
                continue
            row=dict(seed=s,left=left,right=right)
            for name,table in [("O1",ref),("O2",o2)]:
                l,r=table[left,s],table[right,s]
                row[name+"_delta_nll"]=float(l["nll"])-float(r["nll"])
                row[name+"_relative_ppl_pct"]=100*(float(l["ppl"])/float(r["ppl"])-1)
            row["delta_nll_interaction"]=row["O2_delta_nll"]-row["O1_delta_nll"]
            paired.append(row)
    save_table(path/"ppl_paired.csv",paired)
    save_table(path/"ppl_stats.csv",grouped(paired,["left","right"],
          ["O1_delta_nll","O2_delta_nll","O1_relative_ppl_pct","O2_relative_ppl_pct","delta_nll_interaction"]))
    write(path/"coverage.json",dict(utc=utc(),core_stacked=sum(r["tag"]=="core" and r["key"][1].startswith("stacked") for r in records),
          single=sum(r["key"][1].startswith("single") for r in records),
          secondary=sum(r["tag"]!="core" for r in records),o2_finals=len(o2),ppl_jobs=len(ppls),
          primary=gate,advance_screen=all(r["passes"] for r in gate.values()) if len(gate)==2 else None))
