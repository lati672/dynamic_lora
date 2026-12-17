"""Audit all V doses from archived and new logits, with E-C's metric functions."""
from pathlib import Path
import json
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"continual_v4_ec_20261218"))
import audit_ec as c
from audit_ec import a,SEEDS,ORDERS,TASKS

RESULT=HERE/"results"
RAW=a.ROOT/"outputs"/HERE.name
GRID=(100,50,25,10,0)


def previous():
    y,x,records=c.load42()
    c.loadnew(y,x,records)
    for r in a.table(a.V42/"metrics.csv"):
        o,p=r["order"],int(r["keep_pct"])
        if p not in (25,50):
            continue
        f=a.V42/r["file"]
        assert r["seed"]=="42" and a.sha(f)==r["sha256"]
        with np.load(f,allow_pickle=False) as z:
            for t in TASKS:
                k=42,o,t,p
                assert k not in x
                x[k]=z[t]
                records[k]={name[len(t)+1:]:val for name,val in r.items() if name.startswith(t+"_")}
    assert len(x)==44
    return y,x,records


def load_run(y,x,records):
    files=c.hashes(RESULT/"remote.sha256",RAW)
    assert len(files)==19
    meta=a.read(RAW/"end.json")
    assert meta["status"]=="complete" and meta["task_rows"]==16
    assert meta["code"]==a.sha(HERE/"run_mid.py") and meta["plan"]==a.sha(HERE/"PROTOCOL.md")
    assert meta["splits"]==a.sha(a.V4.parent/"splits.json")
    assert meta["prior"]==c.hashes(HERE/"prior.sha256",c.RAW)
    assert set(meta["runs"])=={f"{o}_{s}" for o in ORDERS for s in SEEDS[1:]}
    for r in meta["runs"].values():
        assert r["restored"] and r["checks"]==6 and r["v_slots"]==16 and r["max_error"]<=1e-4
    for r in a.table(RAW/"metrics.csv"):
        s,o,t,p=int(r["seed"]),r["order"],r["task"],int(r["keep_pct"])
        key=s,o,t,p
        assert key not in x and r["file"]==f"C_{o}_{s}_{t}_{p}.npz"
        assert files[r["file"]]==r["sha256"]
        with np.load(RAW/r["file"],allow_pickle=False) as z:
            assert np.array_equal(z["labels"],y[t])
            x[key]=z["logits"]
            records[key]=r
    assert set(x)=={(s,o,t,p) for s in SEEDS for o in ORDERS for t in TASKS for p in GRID}
    return meta


def summarize(rows,diffs):
    lookup={(r["seed"],r["order"],r["task"],r["keep_pct"]):r for r in rows}
    criteria,stats=[],[]
    for s in SEEDS:
        for o in ORDERS:
            for p in GRID[1:]:
                m,q=[lookup[s,o,t,p] for t in TASKS]
                criteria.append(dict(seed=s,order=o,keep_pct=p,mnli_pp=m["delta_pp"],qqp_pp=q["delta_pp"],
                    mnli_dnll=m["delta_nll"],qqp_dnll=q["delta_nll"],mnli_hit=m["delta_pp"]>=1,
                    qqp_ok=q["delta_pp"]>=-.5,both=m["delta_pp"]>=1 and q["delta_pp"]>=-.5))
    for seeds in (SEEDS[1:],SEEDS):
        for o in ORDERS:
            for p in GRID:
                for t in TASKS:
                    tag=dict(seeds="/".join(map(str,seeds)),order=o,task=t,keep_pct=p)
                    items=[lookup[s,o,t,p] for s in seeds]
                    for k in ("accuracy_pct","delta_pp","nll","delta_nll","delta_balanced_acc_pp"):
                        vals=[r[k] for r in items]
                        tag[k+"_mean"]=np.mean(vals)
                        tag[k+"_sd"]=np.std(vals,ddof=1)
                    if p!=100:
                        avg=np.mean([diffs[s,o,t,p] for s in seeds],axis=0)
                        tag.update(a.intervals(avg[:,0],avg[:,1]))
                    else:
                        tag.update(pp_lo=0,pp_hi=0,nll_lo=0,nll_hi=0)
                    stats.append(tag)
    a.save("summary.csv",stats)
    a.save("criteria.csv",criteria)
    return criteria


def crossfit(y,x):
    """Secondary threshold diagnostic. One stratified split shared by every QQP model."""
    rng=np.random.default_rng(20261218)
    folds=np.empty(len(y),dtype=int)
    for k in (0,1):
        ids=rng.permutation(np.flatnonzero(y==k))
        folds[ids]=np.arange(len(ids))%5
    grid=np.arange(-20,21)/20
    result=[]
    for s in SEEDS:
        for o in ORDERS:
            for p in GRID:
                z=x[s,o,"qqp",p].astype(float)
                margin=z[:,1]-z[:,0]
                predictions=margin[:,None]>grid
                correct=predictions==y[:,None]
                out=np.empty_like(y)
                thresholds=[]
                for fold in range(5):
                    test=folds==fold
                    scores=correct[~test].sum(0)
                    best=min(np.flatnonzero(scores==scores.max()),key=lambda j:(abs(grid[j]),grid[j]))
                    out[test]=predictions[test,best]
                    thresholds.append(grid[best])
                if p==100:
                    ref=out.copy()
                result.append(dict(seed=s,order=o,keep_pct=p,original_acc=100*correct[:,20].mean(),
                    oof_acc=100*(out==y).mean(),oof_delta_pp=100*((out==y).sum()-(ref==y).sum())/len(y),
                    thresholds=" ".join(map(str,thresholds))))
    a.save("qqp_crossfit.csv",result)


def main():
    a.OUT=RESULT
    y,x,records=previous()
    meta=load_run(y,x,records)
    c.LEVELS=GRID
    rows,diffs=c.calculate(y,x,records)
    decisions=summarize(rows,diffs)
    crossfit(y["qqp"],x)
    result=dict(status="complete",new_evals=16,reused_evals=44,new_files=19,total_predictions=60000,
                bootstrap_draws=10000,peak_gib=max(r["peak_gib"] for r in meta["runs"].values()),
                max_error=max(r["max_error"] for r in meta["runs"].values()))
    for p in GRID[1:]:
        for seeds in (SEEDS[1:],SEEDS):
            items=[r for r in decisions if r["seed"] in seeds and r["keep_pct"]==p]
            result[f"{p}_{seeds[0]}-44"]={k:sum(bool(r[k]) for r in items) for k in ("mnli_hit","qqp_ok","both")}
    (RESULT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
