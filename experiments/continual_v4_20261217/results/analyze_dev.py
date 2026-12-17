"""Recompute the E development screen, then analyze paired predictions. No GPU."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

OUT = Path(__file__).resolve().parent
HERE = OUT.parent
DATA = HERE.parents[1] / "outputs" / HERE.name
DEV = DATA / "dev"
sys.path.insert(0, str(HERE / "tests"))
from verify_dev import verify, log_probs, read

def audit():
    manifest = {p.removeprefix("./"): sha for sha, p in
                (line.split("  ",1) for line in (OUT/"remote.sha256").read_text().splitlines())}
    assert len(manifest) == 101
    for name, checksum in manifest.items():
        assert hashlib.sha256((DATA/name).read_bytes()).hexdigest() == checksum, name
    results = verify(DEV)
    assert results == read(DEV/"verification.json")
    assert all((DATA/f).read_bytes() == (HERE/"evidence"/local).read_bytes()
               for f,local in [("preflight/end.json","preflight.json"),
                               ("gradient_probe.json","gradient_probe.json"),
                               ("splits.json","splits.json")])
    return dict(verified_files=len(manifest), **results)


def save(filename, rows):
    with (OUT/filename).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:
            w.writerow({k:round(v,10) if isinstance(v,float) else v for k,v in row.items()})


def paired_ci(x):
    # Percentile intervals conditional on this seed and these 3 fixed directions.
    # Resample the same examples for all contrasts within a task, not model seeds.
    rng = np.random.default_rng(20261218)
    means = np.concatenate([x[rng.integers(len(x),size=(200,len(x)))].mean(axis=1)
                            for _ in range(50)])
    return np.percentile(means,[2.5,97.5],axis=0)


def analyze(order, points):
    with (DEV/f"{order}.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(DEV/f"{order}_ref.npz",allow_pickle=False) as z:
        b = dict(z)
    logits = {"full":b}
    for i,r in enumerate(rows):
        if r["site"] == "v_proj" and float(r["dose"]) == 1:
            with np.load(DEV/f"{order}_{i:02d}.npz",allow_pickle=False) as z:
                logits[r["mode"]] = dict(z)
    diagnostics, intervals, gates, disagreements = [], [], [], []
    for task in ("mnli","qqp"):
        y = b[task+"_labels"]
        nll, correct = {}, {}
        for mode,z in logits.items():
            nll[mode] = -log_probs(z[task])[np.arange(len(y)),y]
            correct[mode] = (z[task].argmax(1)==y).astype(float)
        for metric in (nll,correct):
            metric["random_mean"] = np.mean([metric["random"+str(i)] for i in range(3)],axis=0)
        for mode in ("scale","random0","random1","random2"):
            changed = logits[mode][task].argmax(1) != logits["old"][task].argmax(1)
            gap = nll[mode]-nll["old"]
            disagreements.append(dict(order=order,task=task,comparator=mode,
                different_predictions=int(changed.sum()), old_only_correct=int((correct["old"]>correct[mode]).sum()),
                comparator_only_correct=int((correct["old"]<correct[mode]).sum()),
                gap_same_label=gap[~changed].sum()/len(y), gap_diff_label=gap[changed].sum()/len(y),
                gap_all=gap.mean()))
        for mode in correct:
            gain = (1-correct["full"])*correct[mode]
            loss = correct["full"]*(1-correct[mode])
            diagnostics.append(dict(order=order,task=task,mode=mode,
                accuracy_pct=100*correct[mode].mean(),nll=nll[mode].mean(),
                vs_full_pp=100*(correct[mode]-correct["full"]).mean(),
                gained_vs_full=gain.sum(),lost_vs_full=loss.sum(),
                nll_minus_old=(nll[mode]-nll["old"]).mean()))
        comps = ["full","scale","random_mean"]
        contrasts = np.stack([nll[k]-nll["old"] for k in comps]+
                             [100*(correct["old"]-correct[k]) for k in comps],axis=1)
        ci = paired_ci(contrasts)
        for i,k in enumerate(comps*2):
            intervals.append(dict(order=order,task=task,comparator=k,
                contrast="comparator_minus_old_nll" if i<3 else "old_minus_comparator_pp",
                estimate=contrasts[:,i].mean(),lower=ci[0,i],upper=ci[1,i]))
    for point in points:
        site,dose = point["site"],point["dose"]
        c = point["controls"]
        gaps = {f"{group}_{kind}":c[group][kind] for group in ("scale","random")
                for kind in ("same_dose","best_in_budget")}
        failed = []
        if point["recovery_pp"] < 1-1e-9:
            failed.append("mnli_gain")
        if point["cost_pp"] > .5+1e-9:
            failed.append("qqp_budget")
        failed += [k for k,v in gaps.items() if v <= 0]
        assert (not failed) == point["passes"]
        gates.append(dict(order=order,site=site,dose=dose,mnli_gain_pp=point["recovery_pp"],
                          qqp_change_pp=-point["cost_pp"],mnli_nll=point["nll"],
                          **gaps,failed_checks="|".join(failed)))
    cal = read(DEV/f"{order}_calibration.json")
    rms = [v["scales"]["1.0"][0] for k,v in cal.items() if k.endswith("v_proj")]
    assert len(rms)==16
    return diagnostics,intervals,gates,float(np.median(rms)),disagreements


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    summary = audit()
    s = read(DEV/"screen.json")
    diagnostics, intervals, gates, disagreements = [], [], [], []
    for order in ("O1","O2"):
        a,b,c,m,dis = analyze(order,s[order])
        disagreements.extend(dis)
        diagnostics.extend(a)
        intervals.extend(b)
        gates.extend(c)
        summary[order] = dict(median_v100_calibration_rms_ratio=m,
                              accuracy_eligible=sum(row["mnli_gain_pp"] >= 1-1e-9 and
                                                    row["qqp_change_pp"] >= -.5-1e-9 for row in c),
                              passed=sum(p["passes"] for p in s[order]))
    save("v100.csv", diagnostics)
    save("paired_intervals.csv", intervals)
    save("gates.csv", gates)
    save("disagreements.csv",disagreements)
    (OUT/"audit.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
