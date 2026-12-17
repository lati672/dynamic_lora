"""Local, independent verification of E-B and conditional E-C. Requires NumPy."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/"results"
RAW=ROOT/"outputs"/HERE.name
V4=ROOT/"outputs/continual_v4_20261217/dev"
V42=ROOT/"outputs/continual_v4_vscale_20261218"
LEVELS=(100,0,10)
TASKS=("sst2","siqa","winogrande")


def read(p):
    return json.loads(p.read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def table(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def save(file,rows):
    with (OUT/file).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in r.items()})


def probs(x):
    z=x.astype(np.float64)
    return z-np.logaddexp.reduce(z,axis=1,keepdims=True)


def compute(y,x,base):
    assert x.shape==base.shape and np.isfinite(x).all() and np.isfinite(base).all()
    assert y.shape==(len(x),) and y.min()>=0 and y.max()<x.shape[1]
    pred,ref=x.argmax(1),base.argmax(1)
    c,b=pred==y,ref==y
    log,old=probs(x),probs(base)
    ix=(np.arange(len(y)),y)
    losses=-log[ix]
    diff=losses+old[ix]
    gain=100*(c.astype(float)-b)
    return dict(n=len(y),accuracy_pct=100*c.mean(),delta_pp=gain.mean(),nll=losses.mean(),
                delta_nll=diff.mean(),kl=(np.exp(old)*(old-log)).sum(1).mean(),
                gained=(c&~b).sum(),lost=(~c&b).sum(),changed=(pred!=ref).sum()),gain,diff


def intervals(gain,diff):
    rng=np.random.default_rng(20261218)
    vals=np.stack([gain,diff],axis=1)
    sims=np.concatenate([vals[rng.integers(len(vals),size=(200,len(vals)))].mean(1)
                         for _ in range(50)])
    lo,hi=np.percentile(sims,[2.5,97.5],axis=0)
    return dict(pp_lo=lo[0],pp_hi=hi[0],nll_lo=lo[1],nll_hi=hi[1])


def compare(phase,order,seed,task,pct,x,y,base,prior=None,row=None):
    m,g,d=compute(y,x,base)
    if row:
        for key,v in m.items():
            assert abs(float(row[key])-v)<1e-9,(row["file"],key)
    result=dict(phase=phase,order=order,seed=seed,task=task,keep_pct=pct,**m,**intervals(g,d))
    if prior is not None:
        before=compute(y,prior,prior)[0]
        result.update(before_pct=before["accuracy_pct"],before_nll=before["nll"],
                      vs_before_pp=m["accuracy_pct"]-before["accuracy_pct"],
                      vs_before_nll=m["nll"]-before["nll"])
    return result


def decision_diagnostics():
    classes,changes=[],[]
    for t in TASKS:
        arrays={}
        for p in LEVELS:
            with np.load(RAW/f"B_O2_42_{t}_{p}.npz",allow_pickle=False) as src:
                arrays[p]=src["logits"].astype(float)
                if p==100:
                    arrays["before"]=src["before"].astype(float)
                    y=src["labels"]
        pred={p:x.argmax(1) for p,x in arrays.items()}
        ordered=np.sort(arrays[100],axis=1)
        margin=ordered[:,-1]-ordered[:,-2]
        low=margin<=np.quantile(margin,.1)
        for p,x in arrays.items():
            for label in range(x.shape[1]):
                truth=y==label
                chosen=pred[p]==label
                classes.append(dict(task=t,keep_pct=p,label=label,examples=truth.sum(),
                                  selected=chosen.sum(),correct=(truth&chosen).sum(),
                                  recall_pct=100*chosen[truth].mean()))
        for p,other in ((0,10),(10,0)):
            flip=pred[p]!=pred[100]
            common=flip&(pred[other]!=pred[100])
            loss=probs(arrays[100])-probs(arrays[p])
            diff=loss[np.arange(len(y)),y]
            changes.append(dict(task=t,keep_pct=p,changed=flip.sum(),
                also_changed_at_other_strength=common.sum(),
                different_0_vs_10=(pred[0]!=pred[10]).sum(),
                median_full_margin=np.median(margin),
                median_full_margin_for_flips=np.median(margin[flip]) if flip.any() else None,
                flips_in_lowest_decile=(flip&low).sum(),
                returned_to_before=(flip&(pred[p]==pred["before"])).sum(),
                nll_same_prediction=diff[~flip].sum()/len(y),
                nll_different_prediction=diff[flip].sum()/len(y)))
    save("B_per_class.csv",classes)
    save("B_prediction_changes.csv",changes)


def verify():
    if not __debug__:
        raise RuntimeError("Assertions required")
    files=(OUT/"remote.sha256").read_text().splitlines()
    expected={str(p.relative_to(RAW.parent)) for p in RAW.glob("*")}|{HERE.name+".log"}
    assert {line.split("  ",1)[1] for line in files}==expected
    for line in files:
        digest,name=line.split("  ",1)
        assert sha(RAW.parent/name)==digest
    meta,gate=read(RAW/"end.json"),read(RAW/"gate.json")
    assert meta["status"]=="complete" and meta["plan"]==sha(HERE/"PROTOCOL.md")
    assert meta["code"]==sha(HERE/"run_ebc.py") and meta["inputs"]==read(V42/"end.json")["inputs"]
    assert all(r["restored"] and r["v_slots"]==16 for r in meta["runs"].values())
    assert set(meta["runs"]["B_O2_42"]["baseline_error"])==set(TASKS)
    plan=[("B","O2",42,t,p) for p in LEVELS for t in TASKS]
    if gate["proceed"]:
        plan+=[("C",o,s,t,p) for s in (43,44) for o in ("O1","O2") for p in LEVELS for t in ("mnli","qqp")]
    assert meta["phase_c"]==("complete" if gate["proceed"] else "skipped_by_gate")
    source=table(RAW/"metrics.csv")
    assert len(source)==len(plan)==meta["task_rows"]==len(list(RAW.glob("*.npz")))
    base,prior,labels={},{},{}
    b,c=[],[]
    for row,k in zip(source,plan):
        phase,o,s,t,p=k
        assert (row["phase"],row["order"],int(row["seed"]),row["task"],int(row["keep_pct"]))==k
        f=RAW/row["file"]
        assert f.name==f"{phase}_{o}_{s}_{t}_{p}.npz" and sha(f)==row["sha256"]
        with np.load(f,allow_pickle=False) as z:
            x,y=z["logits"],z["labels"]
            assert len(y)==(872 if t=="sst2" else 1000) and np.array_equal(labels.setdefault(t,y),y)
            if p==100:
                base[o,s,t]=x
                if phase=="B":
                    prior[t]=z["before"]
        a=compare(phase,o,s,t,p,x,y,base[o,s,t],prior.get(t),row)
        if phase=="B":
            a["stop_pp"]=bool(a["delta_pp"]<-.5)
            a["stop_nll"]=bool(a["delta_nll"]>=.01)
            b.append(a)
        else:
            c.append(a)
    flags={(r["task"],r["keep_pct"]) for r in b if r["stop_pp"] or r["stop_nll"]}
    assert flags=={(r["task"],r["keep_pct"]) for r in gate["flagged"]}
    assert gate["proceed"]==(len(flags)==0)
    hist=table(HERE.parent/"continual_v3_20261217/results/summary/behavior.csv")
    for r in b:
        if r["keep_pct"]==100:
            ref=next(h for h in hist if h["order"]=="O2" and h["branch"]=="stacked_no_orth"
                     and h["seed"]=="42" and h["new"]=="qqp" and h["old"]==r["task"]
                     and h["tag"]=="core" and h["mode"]=="full")
            for a,bkey in (("accuracy_pct","old_pct"),("nll","old_nll"),
                           ("vs_before_pp","old_pp"),("vs_before_nll","old_delta_nll")):
                assert abs(r[a]-float(ref[bkey]))<1e-8
    save("B_verified.csv",b)
    decision_diagnostics()
    if c:
        combine_seeds(c,labels)
    summary=dict(files=len(files),b_rows=len(b),c_rows=len(c),
                 predictions_including_repetitions=sum(len(labels[t]) for _,_,_,t,_ in plan),
                 proceed=gate["proceed"],flags=sorted(flags),status=meta["status"])
    (OUT/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(summary)


def combine_seeds(c,labels):
    rows=table(V42/"metrics.csv")
    for o in ("O1","O2"):
        path=V4/f"{o}_ref.npz"
        assert sha(path)==read(V42/"end.json")["references"][o]
        with np.load(path,allow_pickle=False) as z:
            for t in ("mnli","qqp"):
                y=z[t+"_labels"]
                assert np.array_equal(y,labels[t])
                for p in LEVELS:
                    x=z[t]
                    if p!=100:
                        rec=next(r for r in rows if r["order"]==o and int(r["keep_pct"])==p)
                        assert sha(V42/rec["file"])==rec["sha256"]
                        with np.load(V42/rec["file"],allow_pickle=False) as item:
                            x=item[t]
                    c.append(compare("prior",o,42,t,p,x,y,z[t]))
    save("C_by_seed.csv",sorted(c,key=lambda r:(r["order"],r["seed"],r["task"],-r["keep_pct"])))
    stats=[]
    for seeds in ((43,44),(42,43,44)):
        for o in ("O1","O2"):
            for p in LEVELS:
                for t in ("mnli","qqp"):
                    select=[r for r in c if r["seed"] in seeds and
                            (r["order"],r["keep_pct"],r["task"])==(o,p,t)]
                    assert len(select)==len(seeds)
                    item=dict(seeds="/".join(map(str,seeds)),order=o,keep_pct=p,task=t)
                    for metric in ("accuracy_pct","nll","delta_pp","delta_nll"):
                        values=[r[metric] for r in select]
                        item[metric+"_mean"]=np.mean(values)
                        item[metric+"_sd"]=np.std(values,ddof=1)
                    stats.append(item)
    save("C_summary.csv",stats)


if __name__=="__main__":
    verify()
