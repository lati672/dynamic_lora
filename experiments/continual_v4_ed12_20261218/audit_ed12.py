"""Local E-D1.2 verification, paired by question against full and matched predictions."""
from pathlib import Path
import sys
import json
import math
from itertools import combinations
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"continual_v4_ec_20261218"))
import audit_ec as c
from audit_ec import a, TASKS, NAMES

RESULT=HERE/"results"
RAW=a.ROOT/"outputs"/HERE.name
ORDERS=("O1",)
MODES=("pair","uniform")
PAIRS=dict(enumerate(combinations(range(1,5),2),1))
ED=HERE.parent/"continual_v4_ed1_20261218"
PRE=HERE.parent/"continual_v4_ed11_20261218"


def layer_name(pair):
    return " + ".join(f"{4*i-4}-{4*i-1}" for i in PAIRS[pair])


def load():
    files=c.hashes(RESULT/"remote.sha256",RAW)
    assert len(files)==28 and set(files)=={p.name for p in RAW.iterdir()}|{RAW.name+".log"}
    meta=a.read(RAW/"end.json")
    assert meta["status"]=="complete" and meta["task_rows"]==24
    assert meta["prior"]==c.hashes(HERE/"prior.sha256",c.RAW)
    assert meta["code"]==a.sha(HERE/"run_ed12.py") and meta["plan"]==a.sha(HERE/"PROTOCOL.md")
    assert meta["splits"]==a.sha(a.V4.parent/"splits.json")
    assert set(meta["runs"])==set(ORDERS)
    labels,base,energy={},{},{}
    assert a.sha(RAW/"O1_layers.json")==a.sha(RAW.parent/ED.name/"O1_layers.json")
    for o in ORDERS:
        r=meta["runs"][o]
        assert r["restored"] and r["checks"]==26 and r["v_slots"]==16 and r["max_error"]<=1e-4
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
        o,b,m,t=r["order"],int(r["pair"]),r["mode"],r["task"]
        key=o,b,m,t
        assert key not in records and r["seed"]=="43"
        assert r["file"]==f"{o}_43_P{b}_{m}_{t}.npz" and files[r["file"]]==r["sha256"]
        assert PAIRS[b]==(int(r["left"]),int(r["right"]))
        expected=math.sqrt(sum(energy[o][i-1] for i in PAIRS[b]))
        gamma=1-expected/math.sqrt(energy[o].sum())
        assert abs(float(r["gamma"])-gamma)<1e-10
        assert math.isclose(float(r["target"]),expected,rel_tol=1e-9)
        assert math.isclose(float(r["removed"]),expected,rel_tol=1e-6)
        with np.load(RAW/r["file"],allow_pickle=False) as z:
            assert np.array_equal(labels[t],z["labels"]) and len(labels[t])==1000
            x[key]=z["logits"]
        records[key]=r
    assert set(x)=={(o,b,m,t) for o in ORDERS for b in PAIRS for m in MODES for t in TASKS}
    return meta,labels,base,x,records


def calculate(labels,base,x,records):
    details,classes,matches,weights=[],[],[],[]
    stats={}
    for o in ORDERS:
        for b in PAIRS:
            tag=dict(order=o,pair=b,layers=layer_name(b))
            grouped=[records[o,b,m,t] for m in MODES for t in TASKS]
            assert len({r["gamma"] for r in grouped})==1
            assert all(grouped[k]["removed"]==grouped[k+1]["removed"] for k in (0,2))
            gamma=float(grouped[0]["gamma"])
            v,w=[float(grouped[k]["removed"]) for k in (0,2)]
            weights.append(dict(**tag,gamma=gamma,energy_share_pct=100*(1-gamma)**2,
                                removed_pair=v,removed_uniform=w,relative_gap=abs(w-v)/v))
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
                z,u=x[o,b,"pair",t],x[o,b,"uniform",t]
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
        for b in PAIRS:
            def net(m,t):
                r=stats[o,b,m,t]
                return int(r["gained"]-r["lost"])
            m,q=[net("pair",t) for t in TASKS]
            u,v=[net("uniform",t) for t in TASKS]
            meets=m>=10 and q>=-5
            dominates=m>=u and q>=v and (m>u or q>v)
            rows.append(dict(order=o,pair=b,layers=layer_name(b),
                mnli_pp=m/10,qqp_pp=q/10,uniform_mnli_pp=u/10,uniform_qqp_pp=v/10,
                over_uniform_mnli_pp=(m-u)/10,over_uniform_qqp_pp=(q-v)/10,
                mnli_short_count=max(0,10-m),qqp_excess_count=max(0,-5-q),
                accuracy_pass=meets,beats_control=dominates,pass_order=meets and dominates))
    a.save("criteria.csv",rows)
    return {o:[r["pair"] for r in rows if r["order"]==o and r["pass_order"]] for o in ORDERS}


def trace(labels,base,x):
    """Separate recoveries of QQP-induced losses from other changes in correctness."""
    for folder in (ED,PRE,c.HERE):
        c.hashes(folder/"results"/"remote.sha256",RAW.parent/folder.name)
    y=labels["mnli"]
    def read_logits(path):
        with np.load(path,allow_pickle=False) as z:
            assert np.array_equal(z["labels"],y)
            return z["logits"].astype(float)
    pre=read_logits(RAW.parent/PRE.name/"O1_43_before.npz").argmax(1)==y
    full=base["O1","mnli"].astype(float)
    post=full.argmax(1)==y
    off=read_logits(c.RAW/"C_O1_43_mnli_0.npz").argmax(1)==y
    single={k:read_logits(RAW.parent/ED.name/f"O1_43_L{k}_block_mnli.npz") for k in range(1,5)}
    saved={k:z.argmax(1)==y for k,z in single.items()}
    lost=pre&~post
    gain=~pre&post
    special=lost&off&~np.stack(list(saved.values())).any(0)
    assert (pre.sum(),post.sum(),lost.sum(),gain.sum(),special.sum())==(823,805,51,33,9)
    details=[]
    hits=[]
    for pair,(i,j) in PAIRS.items():
        for mode in MODES:
            z=x["O1",pair,mode,"mnli"]
            ok=z.argmax(1)==y
            restored=(ok&lost).sum()
            new=(ok&~pre&~post).sum()
            undo=(~ok&gain).sum()
            harmed=(~ok&pre&post).sum()
            net=restored+new-undo-harmed
            assert net==ok.sum()-post.sum()
            row=dict(pair=pair,layers=layer_name(pair),mode=mode,restored=restored,
                     new_correct=new,reversed_gain=undo,harmed_stable=harmed,
                     net_correct=net,neutral_restored=(ok&lost&(y==1)).sum(),
                     special_nine=(ok&special).sum(),neither_component="",missed_by_both_but_additive="")
            if mode=="pair":
                hits.append(ok&lost)
                novel=ok&lost&~saved[i]&~saved[j]
                # Diagnostic only: can summed single-block logit shifts also fix these questions?
                additive=(single[i]+single[j]-full).argmax(1)==y
                row.update(neither_component=novel.sum(),missed_by_both_but_additive=(novel&additive).sum())
            details.append(row)
    a.save("recovery.csv",details)
    any_pair=np.stack(hits).any(0)
    return dict(lost_recovered_by_any_pair=int(any_pair.sum()),
                special_recovered_by_any_pair=int((any_pair&special).sum()))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    a.OUT=RESULT
    meta,labels,base,x,records=load()
    assert [(base["O1",t].argmax(1)==labels[t]).sum() for t in TASKS]==[805,858]
    stats,weights=calculate(labels,base,x,records)
    qualified=decide(stats)["O1"]
    run=meta["runs"]["O1"]
    result=dict(status="verified",seed=43,order="O1",files=28,new_evaluations=24,
                predictions=24000,bootstrap_draws=10000,checks=run["checks"],
                restored_max_error=run["max_error"],peak_gib=run["peak_gib"],
                max_norm_gap=max(w["relative_gap"] for w in weights),
                eligible_for_o2=qualified,**trace(labels,base,x))
    (RESULT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
