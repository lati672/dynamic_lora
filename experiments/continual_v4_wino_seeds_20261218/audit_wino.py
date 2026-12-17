"""Recompute all 18 evaluations from logits with NumPy, matching by question."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = HERE/"results"
RAW = HERE.parents[1]/"outputs"/HERE.name
B2 = HERE.parent/"continual_v4_eb2_20261218"
sys.path.insert(0,str(B2))
from audit_pairs import verify, eb
from verify_saved import verify_saved

SEEDS = (42,43,44)
LEVELS = (100,0,10)
ORDERS = ("original","swapped")


def validate():
    new = verify(RESULT/"remote.sha256",RAW)
    orig = verify(eb.HERE/"results"/"remote.sha256",eb.RAW)
    swap = verify(HERE/"prior.sha256",RAW.parent/B2.name)
    assert len(new)==16 and len(orig)==14 and len(swap)==7
    state = eb.read(RAW/"end.json")
    assert verify_saved()==eb.read(RAW/"verification.json")
    assert state["protocol"]==eb.sha(HERE/"PROTOCOL.md")
    assert state["pairs_sha"]==swap["pairs.json"]
    prior=eb.read(eb.RAW/"end.json")["inputs"]["checkpoints"]
    for seed in SEEDS[1:]:
        run=state["runs"][str(seed)]
        assert run["restored"] and run["checkpoint"]==prior[f"O2_{seed}"]["sha"]
        assert run["historical_error"]==0 and all(x==0 for x in run["replay_error"].values())
    pairs=eb.read(RAW.parent/B2.name/"pairs.json")
    idx=np.asarray([r["source_index"] for r in pairs])
    y=np.asarray([r["old_label"] for r in pairs])
    assert len(idx)==len(set(idx))==1000 and set(y)=={0,1}
    rows=eb.table(RAW/"metrics.csv")
    sources={(int(r["seed"]),r["order"],int(r["keep_pct"])):(RAW,new,r) for r in rows}
    assert len(rows)==len(sources)==12
    for order,root,checks in [("original",eb.RAW,orig),("swapped",RAW.parent/B2.name,swap)]:
        for row in eb.table(root/"metrics.csv"):
            if row.get("task","winogrande")=="winogrande":
                sources[42,order,int(row["keep_pct"])]=(root,checks,row)
    assert len(sources)==18
    x,details={},[]
    for seed in SEEDS:
        for order in ORDERS:
            labels=y if order=="original" else 1-y
            for pct in LEVELS:
                key=seed,order,pct
                root,checks,row=sources[key]
                assert row["sha256"]==checks[row["file"]]
                with np.load(root/row["file"],allow_pickle=False) as f:
                    assert np.array_equal(f["labels"],labels)
                    if root!=eb.RAW:
                        assert np.array_equal(f["source_index"],idx)
                    logits=x[key]=f["logits"]
                assert logits.shape==(1000,2) and np.all(logits[:,0]!=logits[:,1])
                m,_,_=eb.compute(labels,logits,x[seed,order,100])
                assert all(abs(float(row[k])-v)<1e-9 for k,v in m.items())
                details.append(dict(seed=seed,order=order,keep_pct=pct,**m,
                                    flag=bool(m["delta_pp"]<-.5 or m["delta_nll"]>=.01)))
    eb.save("per_order.csv",details)
    return x,y,idx,details


def pairs(x,y,idx):
    q={}
    levels=[]
    examples=[dict(source_index=i,label=j) for i,j in zip(idx,y)]
    for seed in SEEDS:
        for pct in LEVELS:
            a,b=[x[seed,o,pct] for o in ORDERS]
            p,r=a.argmax(1),b.argmax(1)
            for row,u,v in zip(examples,p,r):
                row[f"original_{seed}_{pct}"]=u
                row[f"swapped_back_{seed}_{pct}"]=1-v
            c,d=p==y,r==1-y
            n,m=[-eb.probs(z)[np.arange(len(y)),lab] for z,lab in ((a,y),(b,1-y))]
            measures=dict(original=100.*c,swapped=100.*d,mean_acc=50.*c+50.*d,
                          consistency=100.*(p!=r),both_correct=100.*(c&d),both_wrong=100.*(~c&~d),
                          first_choice=50.*(p==0)+50.*(r==0),original_nll=n,swapped_nll=m,
                          mean_nll=(n+m)/2)
            q[seed,pct]=measures
            vals={k:v.mean() for k,v in measures.items()}
            assert np.allclose(vals["mean_acc"],50+(vals["both_correct"]-vals["both_wrong"])/2)
            levels.append(dict(seed=seed,keep_pct=pct,**vals))
            if seed==42:
                prior,=[item for item in eb.table(B2/"results"/"paired_summary.csv") if int(item["keep_pct"])==pct]
                for key,ref in (("original","original_pp"),("swapped","swapped_pp"),("consistency","consistency_pp"),
                                ("mean_acc","mean_accuracy_pp"),("mean_nll","mean_nll"),("first_choice","first_choice_pp")):
                    assert abs(vals[key]-float(prior[ref]))<1e-8
                assert int(prior["both_right"])==int((c&d).sum())
    eb.save("levels.csv",levels)
    eb.save("predictions.csv",examples)
    return q


def summarize(q,details):
    keys=list(q[42,100])
    contrasts,intervals,summary=[],[],[]
    deltas={}
    for pct in (0,10):
        for seed in SEEDS:
            deltas[seed,pct]=np.column_stack([q[seed,pct][k]-q[seed,100][k] for k in keys])
            values=deltas[seed,pct].mean(0)
            contrasts.append(dict(seed=seed,keep_pct=pct,**dict(zip(keys,values))))
    eb.save("deltas.csv",contrasts)
    # Each draw resamples question indices once for all seeds and both interventions.
    rng=np.random.default_rng(20261218)
    blocks=np.stack([deltas[s,p] for s in SEEDS for p in (0,10)],axis=1)
    # Shape of each resampled mean: seed x retention x metric.
    sims=np.concatenate([blocks[rng.integers(1000,size=(50,1000))].mean(1) for _ in range(200)])
    sims=sims.reshape((10000,3,2,len(keys)))
    for seeds in [(42,),(43,),(44,),(43,44),SEEDS]:
        tag="/".join(map(str,seeds))
        for i,pct in enumerate((0,10)):
            values=np.stack([deltas[s,pct].mean(0) for s in seeds])
            if len(seeds)>1:
                summary.append(dict(seeds=tag,keep_pct=pct,**{
                    k+suffix:val for k,column in zip(keys,values.T)
                    for suffix,val in (("_mean",column.mean()),("_sd",column.std(ddof=1)))}))
            draws=sims[:,[SEEDS.index(s) for s in seeds],i,:].mean(1)
            ci=np.percentile(draws,[2.5,97.5],axis=0)
            for key,estimate,lo,hi in zip(keys,values.mean(0),*ci):
                intervals.append(dict(seeds=tag,keep_pct=pct,metric=key,estimate=estimate,lo=lo,hi=hi))
    eb.save("summary.csv",summary)
    eb.save("intervals.csv",intervals)
    flags=[[r["seed"],r["keep_pct"]] for r in details if r["order"]=="original" and r["flag"]]
    recurrent={str(p):[r["seed"] for r in contrasts if r["keep_pct"]==p and
                       r["consistency"]<0 and r["both_correct"]<0] for p in (0,10)}
    pause=any(s!=42 for s,p in flags) or any({43,44}<=set(v) for v in recurrent.values())
    status=dict(files_new=16,files_reference=21,new_evaluations=12,reference_evaluations=6,
                original_final_check="failed",recovery="hashes and logits independently verified",
                unique_questions=1000,new_predictions=12000,all_predictions=18000,
                bootstrap_draws=10000,original_flags=flags,joint_declines=recurrent,
                prioritize_milder_scaling=pause,status="complete")
    (RESULT/"audit.json").write_text(json.dumps(status,indent=2)+"\n")
    print(status)


if __name__=="__main__":
    eb.OUT=RESULT
    x,y,idx,per_order=validate()
    summarize(pairs(x,y,idx),per_order)
