"""Local E-D1 verification, paired by question against full and matched predictions."""
from pathlib import Path
import sys
import json
import math
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"continual_v4_ec_20261218"))
import audit_ec as c
from audit_ec import a, ORDERS, TASKS, NAMES

RESULT=HERE/"results"
RAW=a.ROOT/"outputs"/HERE.name
MODES=("block","uniform")
BLOCKS=range(1,5)


def load():
    files=c.hashes(RESULT/"remote.sha256",RAW)
    assert len(files)==37 and set(files)=={p.name for p in RAW.iterdir()}|{RAW.name+".log"}
    meta=a.read(RAW/"end.json")
    assert meta["status"]=="complete" and meta["task_rows"]==32
    assert meta["prior"]==c.hashes(HERE/"prior.sha256",c.RAW)
    assert meta["code"]==a.sha(HERE/"run_ed1.py") and meta["plan"]==a.sha(HERE/"PROTOCOL.md")
    assert meta["splits"]==a.sha(a.V4.parent/"splits.json")
    assert set(meta["runs"])==set(ORDERS)
    labels,base,energy={},{},{}
    for o in ORDERS:
        r=meta["runs"][o]
        assert r["restored"] and r["checks"]==18 and r["v_slots"]==16 and r["max_error"]<=1e-4
        layers=a.read(RAW/f"{o}_layers.json")
        assert [v["index"] for v in layers]==list(range(16))
        assert all(f"layers.{i}." in v["path"] and v["path"].endswith(".v_proj") and
                   v["norm_sq"]>0 and v["scale"]>0 for i,v in enumerate(layers))
        energy[o]=np.asarray([v["norm_sq"] for v in layers]).reshape(4,4).sum(1)
        for t in TASKS:
            f=c.RAW/f"C_{o}_43_{t}_100.npz"
            assert a.sha(f)==meta["prior"][f.name]
            with np.load(f,allow_pickle=False) as z:
                base[o,t]=z["logits"]
                assert np.array_equal(z["labels"],labels.setdefault(t,z["labels"]))
    records,x={},{}
    for r in a.table(RAW/"metrics.csv"):
        o,b,m,t=r["order"],int(r["block"]),r["mode"],r["task"]
        key=o,b,m,t
        assert key not in records and r["seed"]=="43"
        assert r["file"]==f"{o}_43_L{b}_{m}_{t}.npz" and files[r["file"]]==r["sha256"]
        expected=math.sqrt(energy[o][b-1])
        gamma=1-expected/math.sqrt(energy[o].sum())
        assert abs(float(r["gamma"])-gamma)<1e-10
        assert math.isclose(float(r["target"]),expected,rel_tol=1e-9)
        assert math.isclose(float(r["removed"]),expected,rel_tol=1e-6)
        with np.load(RAW/r["file"],allow_pickle=False) as z:
            assert np.array_equal(labels[t],z["labels"]) and len(labels[t])==1000
            x[key]=z["logits"]
        records[key]=r
    assert set(x)=={(o,b,m,t) for o in ORDERS for b in BLOCKS for m in MODES for t in TASKS}
    return meta,labels,base,x,records


def calculate(labels,base,x,records):
    details,classes,matches,weights=[],[],[],[]
    stats={}
    for o in ORDERS:
        for b in BLOCKS:
            tag=dict(order=o,block=b,layers=f"{4*b-4}-{4*b-1}")
            grouped=[records[o,b,m,t] for m in MODES for t in TASKS]
            assert len({r["gamma"] for r in grouped})==1
            assert all(grouped[k]["removed"]==grouped[k+1]["removed"] for k in (0,2))
            gamma=float(grouped[0]["gamma"])
            v,w=[float(grouped[k]["removed"]) for k in (0,2)]
            weights.append(dict(**tag,gamma=gamma,energy_share_pct=100*(1-gamma)**2,
                                removed_block=v,removed_uniform=w,relative_gap=abs(w-v)/v))
            for t in TASKS:
                y=labels[t]
                for m in MODES:
                    key=o,b,m,t
                    z=x[key]
                    ref=base[o,t]
                    vals,g,d=a.compute(y,z,ref)
                    assert all(abs(float(records[key][k])-v)<1e-9 for k,v in vals.items()),key
                    stats[key]=vals
                    pred,full=z.argmax(1),ref.argmax(1)
                    scores=dict(roc_auc="",delta_auc_pp="")
                    if t=="qqp":
                        scores=dict(roc_auc=c.auc(z,y),delta_auc_pp=100*(c.auc(z,y)-c.auc(ref,y)))
                    details.append(dict(**tag,mode=m,task=t,**vals,**scores,**a.intervals(g,d)))
                    for k,name in enumerate(NAMES[t]):
                        truth=y==k
                        recall=100*(pred[truth]==k).mean()
                        classes.append(dict(**tag,mode=m,task=t,label=name,n=truth.sum(),
                            predicted=(pred==k).sum(),pred_delta=(pred==k).sum()-(full==k).sum(),
                            recall_pct=recall,delta_recall_pp=recall-100*(full[truth]==k).mean()))
                z,u=x[o,b,"block",t],x[o,b,"uniform",t]
                vals,g,d=a.compute(y,z,u)
                matches.append(dict(**tag,task=t,**vals,**a.intervals(g,d)))
    a.save("norms.csv",weights)
    a.save("by_task.csv",details)
    a.save("by_class.csv",classes)
    a.save("vs_uniform.csv",matches)
    return stats,weights


def decide(stats):
    rows=[]
    for o in ORDERS:
        for b in BLOCKS:
            def net(m,t):
                r=stats[o,b,m,t]
                return int(r["gained"]-r["lost"])
            m,q=[net("block",t) for t in TASKS]
            u,v=[net("uniform",t) for t in TASKS]
            meets=m>=10 and q>=-5
            dominates=m>=u and q>=v and (m>u or q>v)
            rows.append(dict(order=o,block=b,layers=f"{4*b-4}-{4*b-1}",
                mnli_pp=m/10,qqp_pp=q/10,uniform_mnli_pp=u/10,uniform_qqp_pp=v/10,
                over_uniform_mnli_pp=(m-u)/10,over_uniform_qqp_pp=(q-v)/10,
                mnli_short_count=max(0,10-m),qqp_excess_count=max(0,-5-q),
                accuracy_pass=meets,beats_control=dominates,pass_order=meets and dominates))
    a.save("criteria.csv",rows)
    return {o:[r["block"] for r in rows if r["order"]==o and r["pass_order"]] for o in ORDERS}


def diagnose(y,base,x):
    """Exploratory overlap with archived 0% V runs. No new model evaluations."""
    pins=c.hashes(c.RESULT/"remote.sha256",c.RAW)
    rows=[]
    for o in ORDERS:
        for t in TASKS:
            path=c.RAW/f"C_{o}_43_{t}_0.npz"
            assert a.sha(path)==pins[path.name]
            with np.load(path,allow_pickle=False) as z:
                assert np.array_equal(z["labels"],y[t])
                all_off=z["logits"]
            full=base[o,t]
            full_ok=full.argmax(1)==y[t]
            off_ok=all_off.argmax(1)==y[t]
            gains=off_ok & ~full_ok
            losses=~off_ok & full_ok
            single=np.stack([x[o,b,"block",t].argmax(1)==y[t] for b in BLOCKS])
            changes=np.stack([x[o,b,"block",t].argmax(1)!=full.argmax(1) for b in BLOCKS])
            # Remove additive logit shifts common to all classes per question.
            def shift(z):
                delta=z.astype(float)-full
                return delta-delta.mean(1,keepdims=True)
            actual=shift(all_off)
            additive=sum(shift(x[o,b,"block",t]) for b in BLOCKS)
            rows.append(dict(order=o,task=t,all_off_corrected=gains.sum(),all_off_harmed=losses.sum(),
                corrected_also_by_any_block=(gains & single.any(0)).sum(),
                corrected_only_with_all_vs_single=(gains & ~single.any(0)).sum(),
                harmed_also_by_any_block=(losses & ~single.all(0)).sum(),
                max_single_changed=changes.sum(1).max(),min_single_changed=changes.sum(1).min(),
                any_single_changed=changes.any(0).sum(),
                all_off_changed=(full.argmax(1)!=all_off.argmax(1)).sum(),
                relative_logit_residual=np.linalg.norm(actual-additive)/np.linalg.norm(actual)))
    a.save("overlap.csv",rows)


def main():
    a.OUT=RESULT
    meta,y,base,x,records=load()
    stats,weights=calculate(y,base,x,records)
    passed=decide(stats)
    diagnose(y,base,x)
    accepted=sorted(set.intersection(*(set(v) for v in passed.values())))
    result=dict(status="complete",new_files=37,reference_files=5,new_predictions=32000,
        baseline_predictions=4000,paired_bootstrap=10000,
        peak_gib=max(r["peak_gib"] for r in meta["runs"].values()),
        restored_max_error=max(r["max_error"] for r in meta["runs"].values()),
        max_relative_norm_error=max(r["relative_gap"] for r in weights),
        passed_by_order=passed,eligible_ed2=accepted)
    (RESULT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
