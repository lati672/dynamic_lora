"""Recompute E-C and the exact seed-42 references locally from stored logits."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "continual_v4_ebc_20261218"
sys.path.insert(0, str(PRIOR))
import audit as a

RESULT = HERE/"results"
RAW = a.ROOT/"outputs"/HERE.name
SEEDS = (42,43,44)
ORDERS = ("O1","O2")
TASKS = ("mnli","qqp")
LEVELS = (100,0,10)
NAMES = {"mnli":["entailment","neutral","contradiction"],"qqp":["not_duplicate","duplicate"]}


def hashes(path,folder):
    out={}
    for line in path.read_text().splitlines():
        h,name=line.split()
        f=RAW.parent/name
        assert f.parent==folder or f==folder.with_suffix(".log")
        assert a.sha(f)==h and f.name not in out
        out[f.name]=h
    return out


def load42():
    old=hashes(HERE.parent/a.V42.name/"results"/"remote.sha256",a.V42)
    state=a.read(a.V42/"end.json")
    assert state["status"]=="complete"
    labels,blocks,records={},{},{}
    for o in ORDERS:
        src=a.V4/f"{o}_ref.npz"
        assert a.sha(src)==state["references"][o]
        with np.load(src,allow_pickle=False) as z:
            for t in TASKS:
                y=z[t+"_labels"]
                assert np.array_equal(y,labels.setdefault(t,y))
                blocks[42,o,t,100]=z[t]
        for pct in (0,10):
            r,=[r for r in a.table(a.V42/"metrics.csv") if r["order"]==o and int(r["keep_pct"])==pct]
            assert old[r["file"]]==r["sha256"] and r["seed"]=="42"
            with np.load(a.V42/r["file"],allow_pickle=False) as z:
                for t in TASKS:
                    key=(42,o,t,pct)
                    blocks[key]=z[t]
                    records[key]={k[len(t)+1:]:v for k,v in r.items() if k.startswith(t+"_")}
    return labels,blocks,records


def loadnew(labels,blocks,records):
    files=hashes(RESULT/"remote.sha256",RAW)
    meta=a.read(RAW/"end.json")
    assert len(files)==28 and meta["status"]=="complete" and meta["task_rows"]==24
    assert meta["code"]==a.sha(HERE/"run_ec.py") and meta["plan"]==a.sha(HERE/"PROTOCOL.md")
    assert meta["prior"]==a.sha(a.RAW/"end.json") and meta["evaluator"]==a.sha(PRIOR/"run_ebc.py")
    assert meta["inputs"]==a.read(a.RAW/"end.json")["inputs"]==a.read(a.V42/"end.json")["inputs"]
    assert meta["inputs"]["splits"]==a.sha(a.V4.parent/"splits.json")
    assert meta["references"]==a.read(a.V42/"end.json")["references"]
    assert set(meta["runs"])=={f"C_{o}_{s}" for s in SEEDS[1:] for o in ORDERS}
    assert all(r["restored"] and r["v_slots"]==16 for r in meta["runs"].values())
    for row in a.table(RAW/"metrics.csv"):
        s,o,t,p=int(row["seed"]),row["order"],row["task"],int(row["keep_pct"])
        key=s,o,t,p
        assert row["phase"]=="C" and row["file"]==f"C_{o}_{s}_{t}_{p}.npz"
        assert files[row["file"]]==row["sha256"] and key not in blocks
        with np.load(RAW/row["file"],allow_pickle=False) as z:
            assert np.array_equal(z["labels"],labels[t])
            blocks[key]=z["logits"]
            records[key]=row
    assert set(blocks)=={(s,o,t,p) for s in SEEDS for o in ORDERS for t in TASKS for p in LEVELS}
    return meta


def auc(x,y):
    """QQP pairwise ranking, with half credit for tied positive/negative scores."""
    z=x.astype(float)
    gap=z[:,1]-z[:,0]
    diff=gap[y==1,None]-gap[y==0][None,:]
    return (diff>0).mean()+.5*(diff==0).mean()


def calculate(labels,blocks,records):
    rows,distribution,diffs=[],[],{}
    changes,ranking=[],[]
    for (s,o,t,p),x in sorted(blocks.items(),key=lambda item: (*item[0][:3],LEVELS.index(item[0][-1]))):
        base=blocks[s,o,t,100]
        y=labels[t]
        assert x.shape==(1000,len(NAMES[t]))
        m,g,d=a.compute(y,x,base)
        if (s,o,t,p) in records:
            row=records[s,o,t,p]
            assert all(abs(float(row[k])-v)<1e-9 for k,v in m.items()),(s,o,t,p)
        else:
            assert (s,p)==(42,100)
        tag=dict(seed=s,order=o,task=t,keep_pct=p)
        pred,ref=x.argmax(1),base.argmax(1)
        if t=="qqp":
            ranking.append(dict(**tag,auc=auc(x,y),delta_auc_pp=100*(auc(x,y)-auc(base,y)),
                    delta_nll_duplicate=d[y==1].mean(),delta_nll_not_duplicate=d[y==0].mean(),
                    duplicate_to_other=((ref==1)&(pred==0)).sum(),
                    other_to_duplicate=((ref==0)&(pred==1)).sum()))
        macro=[]
        for k,name in enumerate(NAMES[t]):
            truth=y==k
            recall=100*(pred[truth]==k).mean()
            dr=recall-100*(ref[truth]==k).mean()
            macro.append(dr)
            distribution.append(dict(**tag,label=name,true_n=truth.sum(),pred_n=(pred==k).sum(),
                pred_delta_n=(pred==k).sum()-(ref==k).sum(),recall_pct=recall,delta_recall_pp=dr))
        rows.append(dict(**tag,**m,delta_balanced_acc_pp=np.mean(macro)))
        if p!=100:
            diffs[s,o,t,p]=np.column_stack((g,d))
            flip=pred!=ref
            order=np.sort(base,axis=1)
            margin=order[:,-1]-order[:,-2]
            low=margin<=np.quantile(margin,.1)
            changes.append(dict(**tag,changed=flip.sum(),changed_low_decile=(flip&low).sum(),
                nll_from_flips=d[flip].sum()/len(y),nll_from_unchanged=d[~flip].sum()/len(y),
                gained=m["gained"],lost=m["lost"],net_correct=m["gained"]-m["lost"]))
    a.save("changes.csv",changes)
    a.save("qqp_ranking.csv",ranking)
    a.save("by_seed.csv",rows)
    a.save("by_class.csv",distribution)
    return rows,diffs


def summarize(rows,diffs):
    summary,decisions,ci=[],[],[]
    lookup={(r["seed"],r["order"],r["task"],r["keep_pct"]):r for r in rows}
    for s in SEEDS:
        for o in ORDERS:
            for p in (0,10):
                m,q=[lookup[s,o,t,p] for t in TASKS]
                decisions.append(dict(seed=s,order=o,keep_pct=p,mnli_pp=m["delta_pp"],qqp_pp=q["delta_pp"],
                    mnli_nll_change=m["delta_nll"],qqp_nll_change=q["delta_nll"],
                    mnli_target=m["delta_pp"]>=1,qqp_within_cost=q["delta_pp"]>=-.5,
                    both_acc=m["delta_pp"]>=1 and q["delta_pp"]>=-.5,qqp_nll_up=q["delta_nll"]>0))
    for o in ORDERS:
        for t in TASKS:
            for seeds in (SEEDS[1:],SEEDS):
                for p in LEVELS:
                    selected=[lookup[s,o,t,p] for s in seeds]
                    tag=dict(seeds="/".join(map(str,seeds)),order=o,task=t,keep_pct=p)
                    row=tag.copy()
                    for metric in ("accuracy_pct","delta_pp","nll","delta_nll","delta_balanced_acc_pp","changed"):
                        v=[r[metric] for r in selected]
                        row[metric+"_mean"]=np.mean(v)
                        row[metric+"_sd"]=np.std(v,ddof=1)
                    summary.append(row)
                    if p==100:
                        continue
                    # Resample question IDs. Keep all checkpoint pairs for each draw.
                    avg=np.mean([diffs[s,o,t,p] for s in seeds],axis=0)
                    iv=a.intervals(avg[:,0],avg[:,1])
                    ci.append(dict(**tag,pp=avg[:,0].mean(),nll=avg[:,1].mean(),**iv))
    a.save("summary.csv",summary)
    a.save("criteria.csv",decisions)
    a.save("intervals.csv",ci)
    return decisions


def main():
    a.OUT=RESULT
    labels,blocks,records=load42()
    meta=loadnew(labels,blocks,records)
    rows,diffs=calculate(labels,blocks,records)
    decisions=summarize(rows,diffs)
    result=dict(status="complete",new_files=28,new_predictions=24000,prior_predictions=12000,
                tasks=2,questions_per_task=1000,seed_orders_verified=len(meta["runs"]),
                new_conditions=12,prior_conditions=6,bootstrap_draws=10000,
                peak_gib=max(r["peak_gib"] for r in meta["runs"].values()))
    for p in (0,10):
        new=[r for r in decisions if r["seed"]!=42 and r["keep_pct"]==p]
        result[f"new_{p}"]={k:sum(bool(r[k]) for r in new) for k in ("mnli_target","qqp_within_cost","both_acc","qqp_nll_up")}
    (RESULT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
