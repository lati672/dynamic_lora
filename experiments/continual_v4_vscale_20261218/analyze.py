"""Recheck the synced experiment and compare all V baselines on paired rows."""
from pathlib import Path
import sys
import csv
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/"outputs"/HERE.name
PRIOR = ROOT/"outputs/continual_v4_20261217/dev"
OUT = HERE/"results"
PREV_CODE = HERE.parent/"continual_v4_20261217"
sys.path.insert(0,str(PREV_CODE/"tests"))
from verify_dev import metrics, log_probs, read, verify

ORDERS = ("O1","O2")
KEEPS = (50,25,10,0)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def save(name, rows):
    with (OUT/name).open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for r in rows:
            writer.writerow({k:round(float(v),10) if isinstance(v, (float, np.floating)) else v
                             for k,v in r.items()})


def check():
    manifest = (OUT/"remote.sha256").read_text().splitlines()
    for line in manifest:
        digest, name = line.split("  ",1)
        assert Path(name).parts[0] in (HERE.name,HERE.name+".log")
        assert sha(DATA.parent/name)==digest,name
    assert len(manifest) == 12
    meta = read(DATA/"end.json")
    assert meta["status"]=="complete" and meta["completed"]==8 and meta["seed"]==42
    assert meta["script_sha"] == sha(HERE/"run_vscale.py")
    assert meta["inputs"]["splits"] == sha(PRIOR.parent/"splits.json")
    for name, checksum in meta["inputs"]["code"].items():
        assert sha(PREV_CODE/name)==checksum
    assert meta["inputs"]["checkpoints"] == read(PRIOR/"end.json")["inputs"]["checkpoints"]
    assert verify(PRIOR)==read(PRIOR/"verification.json")
    with (DATA/"metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["order"],int(r["keep_pct"])) for r in rows]==[(o,k) for o in ORDERS for k in KEEPS]
    for o in ORDERS:
        assert sha(PRIOR/f"{o}_ref.npz")==meta["references"][o]
        log = meta["orders"][o]
        assert log["restored"] and len(set(log["slots"]))==16
        assert all(name.endswith(".v_proj") for name in log["slots"])
        assert max(log["full_logit_error"].values()) < 1e-4
    assert len(list(DATA.glob("*.npz"))) == 8
    return rows


def conditions(order, rows):
    b = load(PRIOR/f"{order}_ref.npz")
    pred = {"full":b}
    for r in rows:
        if r["order"] != order:
            continue
        path = DATA/r["file"]
        assert sha(path) == r["sha256"] and r["seed"]=="42"
        pred["keep"+r["keep_pct"]] = z = load(path)
        for task in ("mnli","qqp"):
            m = metrics(z[task],b[task+"_labels"],b[task])
            for k,v in m.items():
                assert abs(float(r[task+"_"+k])-v)<1e-9,(path,task,k)
    with (PRIOR/f"{order}.csv").open(newline="") as f:
        for i,r in enumerate(csv.DictReader(f)):
            if r["site"]=="v_proj" and float(r["dose"])==1.:
                pred[r["mode"]] = load(PRIOR/f"{order}_{i:02}.npz")
    return pred


def ci(x):
    rng = np.random.default_rng(20261218)
    estimates = np.concatenate([x[rng.integers(len(x),size=(200,len(x)))].mean(axis=1)
                                for i in range(50)])
    return np.percentile(estimates,[2.5,97.5],axis=0)


def summarize(order, pred, task):
    y = pred["full"][task+"_labels"]
    idx = np.arange(len(y))
    outputs = {k:v[task] for k,v in pred.items()}
    acc = {k:(v.argmax(1)==y).astype(float) for k,v in outputs.items()}
    nll = {k:-log_probs(v)[idx,y] for k,v in outputs.items()}
    for x in [acc,nll]:
        x["random_mean"] = np.mean([x[f"random{i}"] for i in range(3)],axis=0)
    ranked = np.sort(outputs["full"],axis=1)
    margin = ranked[:,-1]-ranked[:,-2]
    stats, contrasts = [], []
    for k in acc:
        stats.append(dict(order=order,task=task,method=k,
            acc_pct=100*acc[k].mean(),gain_pp=100*(acc[k]-acc["full"]).mean(),
            nll=nll[k].mean(),nll_change=(nll[k]-nll["full"]).mean(),
            gained=((1-acc["full"])*acc[k]).sum(),lost=(acc["full"]*(1-acc[k])).sum()))
    for method in ["keep50","keep25","keep10","keep0"]:
        for ref in ["full","old","scale","random_mean","keep10"]:
            if method==ref or (ref=="keep10" and method!="keep0"):
                continue
            gap = np.stack([100*(acc[method]-acc[ref]),nll[method]-nll[ref]],axis=1)
            lo, hi = ci(gap)
            item = dict(order=order,task=task,method=method,reference=ref,
                acc_pp=gap[:,0].mean(),acc_low=lo[0],acc_high=hi[0],
                nll_gap=gap[:,1].mean(),nll_low=lo[1],nll_high=hi[1],
                changed=None,median_full_margin_changed=None,median_full_margin_all=float(np.median(margin)),
                nll_same_prediction=None,nll_different_prediction=None)
            if ref in outputs:
                diff=outputs[method].argmax(1)!=outputs[ref].argmax(1)
                item.update(changed=diff.sum(),
                    median_full_margin_changed=float(np.median(margin[diff])) if diff.any() else None,
                    nll_same_prediction=gap[~diff,1].sum()/len(y),
                    nll_different_prediction=gap[diff,1].sum()/len(y))
            contrasts.append(item)
    return stats,contrasts


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    rows=check()
    stats,contrasts=[],[]
    for order in ORDERS:
        pred = conditions(order,rows)
        for task in ("mnli","qqp"):
            a,b=summarize(order,pred,task)
            stats.extend(a)
            contrasts.extend(b)
    save("comparison.csv",stats)
    save("paired.csv",contrasts)
    print("Verified remote SHA-256 manifest, 8 new conditions and prior E development run.")
    print("order method      MNLI%   delta    NLL      QQP%   delta    NLL")
    for r in stats:
        if r["task"]!="mnli" or r["method"] in ("random0","random1","random2"):
            continue
        q=next(v for v in stats if v["task"]=="qqp" and v["order"]==r["order"] and v["method"]==r["method"])
        print(f'{r["order"]} {r["method"]:12s} {r["acc_pct"]:6.2f} {r["gain_pp"]:+6.2f} {r["nll"]:.6f} '
              f'{q["acc_pct"]:6.2f} {q["gain_pp"]:+6.2f} {q["nll"]:.6f}')


if __name__ == "__main__":
    main()
