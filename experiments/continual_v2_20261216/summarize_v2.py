"""Write stage and paired summaries as the ordered experiment publishes complete phases."""
import csv
import math
from collections import defaultdict
from statistics import mean, stdev
import time
from probe_cache import D, OUT, read, sha, write


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name,rows):
    path=OUT/"summary"/name
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def stats(name,rows,keys,metrics):
    groups=defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    records=[]
    for key,group in groups.items():
        assert sorted(int(r["seed"]) for r in group)==[42,43,44]
        result=dict(zip(keys,key))
        for metric in metrics:
            vals=[float(r[metric]) for r in group]
            assert all(map(math.isfinite,vals))
            result[metric+"_mean"]=mean(vals)
            result[metric+"_sample_sd"]=stdev(vals)
        records.append(result)
    save(name,records)


def report_a():
    a=read(D/"complete.json")
    assert a["csv"]==sha(D/"per_checkpoint.csv") and a["cache"]==sha(D/"cache_manifest.json")
    rows=table(D/"per_checkpoint.csv")
    assert len(rows)==73 and rows[0]["branch"]=="base"
    base=float(rows[0]["nll"])
    last={}
    changes=[]
    for r in sorted(rows[1:],key=lambda x:int(x["stage_index"])):
        k=r["branch"],r["seed"]
        prior,index=last.get(k,(base,-1))
        assert int(r["stage_index"])==index+1 and int(r["tokens"])==a["N"]
        cur=float(r["nll"])
        assert math.isclose(math.exp(cur),float(r["ppl"]),rel_tol=1e-8)
        changes.append({**r,"step_nll":cur-prior})
        last[k]=(cur,index+1)
    assert len(last)==12 and all(t==5 for _,t in last.values())
    save("A_stages.csv",changes)
    stats("A_stage_stats.csv",changes,["branch","stage_index","stage"],["nll","ppl","step_nll","delta_base","relative_ppl_pct"])
    stats("A_joint_stats.csv",table(D/"joint.csv"),["branch"],
          ["accuracy_percent","forgetting_acquired_pp","forgetting_best_pp","bwt_pp","nll","ppl","delta_base","relative_ppl_pct"])
    pairs=table(D/"paired_effects.csv")
    for r in pairs:
        for pct in (1,2,5):
            r[f"above_{pct}pct"]=int(float(r["relative_ppl_pct"])>pct)
    save("A_thresholds.csv",pairs)
    stats("A_paired_stats.csv",pairs,["left","right"],["delta_nll","relative_ppl_pct"])


def main():
    for step,marker in (("A",D/"complete.json"),("B",OUT/"B/decision.json"),("C",OUT/"C/paired_order.csv")):
        while not marker.exists():
            state=read(OUT/"queue.json")
            if state["phase"]=="failed":
                raise RuntimeError(state)
            time.sleep(30)
        if step=="A":
            report_a()
        else:
            results=table(OUT/step/"results.csv")
            stats(step+"_stats.csv",results,["branch"],[k for k in results[0] if k not in ("seed","branch")])
            if step=="C":
                changes=table(marker)
                stats("C_order_stats.csv",changes,["control"],[k for k in changes[0] if k not in ("seed","control")])
        write(OUT/"summary"/"progress.json",dict(last_summarized=step,ddof=1,training_seeds=[42,43,44]))
        print("Summarized",step,flush=True)


if __name__=="__main__":
    main()
