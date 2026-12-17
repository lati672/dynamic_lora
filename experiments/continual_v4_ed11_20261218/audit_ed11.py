"""Recompute the transition and trace previous corrections back to lost items."""
from pathlib import Path
import sys
import json
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"continual_v4_ec_20261218"))
import audit_ec as c
from audit_ec import a

RESULT=HERE/"results"
RAW=a.ROOT/"outputs"/HERE.name
ED=HERE.parent/"continual_v4_ed1_20261218"
EDRAW=RAW.parent/ED.name


def check():
    new=c.hashes(RESULT/"remote.sha256",RAW)
    assert len(new)==5
    prior=c.hashes(HERE/"prior.sha256",c.RAW)
    assert len(prior)==3
    c.hashes(c.RESULT/"remote.sha256",c.RAW)
    c.hashes(ED/"results"/"remote.sha256",EDRAW)
    meta=a.read(RAW/"end.json")
    assert meta["status"]=="complete" and meta["task_rows"]==2 and meta["prior"]==prior
    assert meta["code"]==a.sha(HERE/"run_ed11.py") and meta["plan"]==a.sha(HERE/"PROTOCOL.md")
    ec=a.read(c.RAW/"end.json")
    manifest=a.V4.parent/"splits.json"
    assert meta["splits"]==a.sha(manifest)==ec["inputs"]["splits"]
    ids=np.asarray([r["source_index"] for r in a.read(manifest)["tasks"]["mnli"]["dev"]])
    assert len(set(ids))==len(ids)==1000
    rows=a.table(RAW/"metrics.csv")
    assert len(rows)==2
    labels=None
    for o,active in [("O1",["mnli"]),("O2",["mnli","winogrande","sst2","siqa"])]:
        r,=[r for r in rows if r["order"]==o]
        info=meta["runs"][o]
        assert r["seed"]=="43" and int(r["stage_before"])==len(active)==int(r["stage_after"])-1
        assert info["before_adapters"]==active and info["replay_error"]<=1e-4
        assert info["checkpoint"]==ec["inputs"]["checkpoints"][o+"_43"]
        assert r["file"]==f"{o}_43_before.npz" and new[r["file"]]==r["sha256"]
        with np.load(RAW/r["file"],allow_pickle=False) as z:
            assert np.array_equal(z["source_index"],ids)
            before,y=z["logits"],z["labels"]
            if labels is None:
                labels=y
            assert np.array_equal(y,labels)
        def load(f):
            with np.load(f,allow_pickle=False) as z:
                assert np.array_equal(z["labels"],y)
                return z["logits"]
        after=load(c.RAW/f"C_{o}_43_mnli_100.npz")
        off=load(c.RAW/f"C_{o}_43_mnli_0.npz")
        blocks=[load(EDRAW/f"{o}_43_L{i}_block_mnli.npz") for i in range(1,5)]
        assert before.shape==after.shape==(1000,3)
        yield o,ids,y,before,after,off,blocks,r


def main():
    a.OUT=RESULT
    summary,classes,corrections,examples,overlap=[],[],[],[],[]
    paired=[]
    for o,ids,y,before,after,off,blocks,r in check():
        m,g,d=a.compute(y,after,before)
        b=a.compute(y,before,before)[0]
        assert all(abs(float(r[k])-v)<1e-9 for k,v in m.items())
        assert abs(b["accuracy_pct"]-float(r["before_pct"]))<1e-9
        assert abs(b["nll"]-float(r["before_nll"]))<1e-9 and abs(g.mean()+float(r["forgetting_pp"]))<1e-9
        pre,post=before.argmax(1),after.argmax(1)
        lost=(pre==y)&(post!=y)
        gained=(pre!=y)&(post==y)
        both_wrong=(pre!=y)&(post!=y)
        both_right=(pre==y)&(post==y)
        paired.append((-g,d))
        summary.append(dict(order=o,before_pct=b["accuracy_pct"],after_pct=m["accuracy_pct"],
                forgetting_pp=-g.mean(),before_nll=b["nll"],after_nll=m["nll"],delta_nll=d.mean(),
                lost=lost.sum(),gained=gained.sum(),wrong_switch=(both_wrong&(pre!=post)).sum(),
                changed=m["changed"],both_right=both_right.sum(),both_wrong=both_wrong.sum(),
                **a.intervals(-g,d)))
        block_ok=np.stack([z.argmax(1)==y for z in blocks])
        off_ok=off.argmax(1)==y
        unique_off=(post!=y)&off_ok&~block_ok.any(0)
        for i,name in enumerate(c.NAMES["mnli"]):
            t=y==i
            classes.append(dict(order=o,label=name,n=t.sum(),before_pct=100*(pre[t]==i).mean(),
                after_pct=100*(post[t]==i).mean(),lost=lost[t].sum(),gained=gained[t].sum(),
                net_loss=lost[t].sum()-gained[t].sum(),
                predicted_before=(pre==i).sum(),predicted_after=(post==i).sum(),
                recovered_off=(t&lost&off_ok).sum(),recovered_off_no_single=(t&lost&unique_off).sum()))
        overlap.append(dict(order=o,lost=lost.sum(),recovered_by_any_single=(lost&block_ok.any(0)).sum(),
                recovered_by_full_v_off=(lost&off_ok).sum(),off_corrections_no_single=unique_off.sum(),
                true_recoveries_no_single=(unique_off&lost).sum(),new_correct_no_single=(unique_off&both_wrong).sum(),
                lost_not_fixed_by_any=(lost&~off_ok&~block_ok.any(0)).sum()))
        for label,z in zip(["V_off","L1","L2","L3","L4"],[off,*blocks]):
            q=z.argmax(1)==y
            fixes=int((q&lost).sum())
            novel=int((q&both_wrong).sum())
            reversals=int((~q&gained).sum())
            damage=int((~q&both_right).sum())
            assert fixes+novel-reversals-damage==int(q.sum())-int((post==y).sum())
            corrections.append(dict(order=o,mode=label,recovered_lost=fixes,corrected_both_wrong=novel,
                reversed_qqp_gains=reversals,harmed_stable=damage,net_pp=(fixes+novel-reversals-damage)/10,
                remaining_gap_pp=(int((pre==y).sum())-int(q.sum()))/10))
        for j,ix in enumerate(ids):
            examples.append(dict(order=o,source_index=ix,label=y[j],before=pre[j],after=post[j],
                      V_off_correct=int(off_ok[j]),**{f"L{i+1}_correct":int(v[j]) for i,v in enumerate(block_ok)}))
    for filename,rows in [("transitions",summary),("by_class",classes),("interventions",corrections),
                         ("overlap",overlap),("by_item",examples)]:
        a.save(filename+".csv",rows)
    gap=paired[1][0]-paired[0][0]
    loss=paired[1][1]-paired[0][1]
    result=dict(status="verified",new_evaluations=2,new_files=5,unique_questions=1000,
                bootstrap_draws=10000,order_difference="O2 minus O1",forgetting_difference_pp=gap.mean(),
                delta_nll_difference=loss.mean(),**a.intervals(gap,loss))
    (RESULT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
