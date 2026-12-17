"""Local E-B2 audit. Python with NumPy only."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
RESULT = HERE/"results"
RAW = HERE.parents[1]/"outputs"/HERE.name
PREV = HERE.parent/"continual_v4_ebc_20261218"
sys.path.insert(0, str(PREV))
import audit as eb


def verify(path, folder):
    entries = {}
    for line in path.read_text().splitlines():
        h, name = line.split()
        f = RAW.parent/name
        assert (f.parent == folder or f == folder.with_suffix(".log")) and eb.sha(f) == h
        entries[f.name] = h
    return entries


def main():
    eb.OUT = RESULT
    old = verify(HERE/"prior.sha256", eb.RAW)
    new = verify(RESULT/"remote.sha256", RAW)
    assert len(new)==7 and len(old)==4
    state = eb.read(RAW/"end.json")
    assert state["status"]=="complete" and state["task_rows"]==3 and state["restored"]
    assert state["prior_hashes"]==old and state["code"]==eb.sha(HERE/"run_eb2.py")
    assert state["protocol"]==eb.sha(HERE/"PROTOCOL.md") and state["replay_error"]==0
    pairs = eb.read(RAW/"pairs.json")
    idx = np.array([r["source_index"] for r in pairs])
    y = np.array([r["old_label"] for r in pairs])
    assert len(idx)==len(set(idx))==1000 and all(r["old_sha"]!=r["new_sha"] for r in pairs)
    assert all(0<r[k]<=256 for r in pairs for k in ("old_len","new_len"))
    original = [r for r in eb.table(eb.RAW/"metrics.csv") if r["task"]=="winogrande"]
    swapped = eb.table(RAW/"metrics.csv")
    details, summary, cis = [], [], []
    rows = [dict(source_index=i, original_label=int(label)) for i,label in zip(idx,y)]
    quantities = {}
    for pct in eb.LEVELS:
        xs = []
        for d, records, labels, checks in [(eb.RAW,original,y,old),(RAW,swapped,1-y,new)]:
            row, = [r for r in records if int(r["keep_pct"])==pct]
            assert checks[row["file"]]==row["sha256"]
            with np.load(d/row["file"],allow_pickle=False) as f:
                assert np.array_equal(f["labels"],labels)
                if d==RAW:
                    assert np.array_equal(f["source_index"],idx)
                x = f["logits"]
            assert x.shape==(1000,2) and (x[:,0]!=x[:,1]).all()
            xs.append(x)
            if pct==100:
                ref = x
            else:
                ref = baseline[len(xs)-1]
            m,_,_ = eb.compute(labels,x,ref)
            assert all(abs(float(row[k])-v)<1e-9 for k,v in m.items())
            details.append(dict(keep_pct=pct,order="original" if d==eb.RAW else "swapped",
                                **m,first_count=int((x.argmax(1)==0).sum())))
        if pct==100:
            baseline=xs
        a,b = [x.argmax(1) for x in xs]
        for r,i,j in zip(rows,a,b):
            r[f"original_{pct}"]=int(i)
            r[f"swapped_{pct}"]=int(j)
            r[f"mapped_back_{pct}"]=int(1-j)
        ok1,ok2 = a==y,b==1-y
        same = a==1-b
        assert np.array_equal(same,ok1==ok2)
        losses = [-eb.probs(x)[np.arange(len(y)),lab] for x,lab in zip(xs,(y,1-y))]
        q = dict(mean_accuracy_pp=50.*ok1+50.*ok2, mean_nll=(losses[0]+losses[1])/2,
                 consistency_pp=100.*same,first_choice_pp=50.*(a==0)+50.*(b==0),
                 swap_minus_orig_pp=100.*ok2-100.*ok1,original_pp=100.*ok1,swapped_pp=100.*ok2)
        quantities[pct]=q
        summary.append(dict(keep_pct=pct,**{k:v.mean() for k,v in q.items()},
                            both_right=sum(ok1&ok2),both_wrong=sum(~ok1&~ok2),
                            first_both=sum((a==0)&(b==0)), second_both=sum((a==1)&(b==1))))
    keys, cols = [], []
    for pct,q in quantities.items():
        for key,v in q.items():
            keys.append((pct,key))
            cols.append(v-quantities[100][key] if pct!=100 else v)
    values = np.column_stack(cols)
    rng = np.random.default_rng(20261218)
    boot = np.concatenate([values[rng.integers(1000,size=(100,1000))].mean(axis=1) for _ in range(100)])
    for (pct,key),est,(lo,hi) in zip(keys, values.mean(0), np.percentile(boot,[2.5,97.5],axis=0).T):
        cis.append(dict(keep_pct=pct,quantity=key,comparison="level" if pct==100 else "minus_full",
                        estimate=est,lo=lo,hi=hi))
    eb.save("paired_summary.csv",summary)
    eb.save("per_order.csv",details)
    eb.save("intervals.csv",cis)
    eb.save("predictions.csv",rows)
    result = dict(files_verified=len(new), prior_verified=len(old),pairs=len(rows),predictions=6000,
                  length_changed=sum(r["old_len"]!=r["new_len"] for r in pairs),truncated=0,
                  bootstrap_resamples=len(boot), status="complete")
    (RESULT/"audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    main()
