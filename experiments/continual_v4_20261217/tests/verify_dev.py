"""Independently check a completed E development run from saved logits (NumPy only)."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ORDERS = ("O1", "O2")
SITES = ("q_proj", "v_proj")
DOSES = (.25, .50, .75, 1.)
MODES = ("old", "scale", "random0", "random1", "random2")


def read(path):
    return json.loads(path.read_text())


def log_probs(logits):
    x = logits.astype("float64")
    return x - np.logaddexp.reduce(x, axis=1, keepdims=True)


def metrics(logits, labels, ref):
    assert np.isfinite(logits).all() and logits.shape == ref.shape
    assert labels.shape == (1000,) and len(logits) == 1000
    assert labels.min() >= 0 and labels.max() < logits.shape[1]
    live, prev = log_probs(logits), log_probs(ref)
    true = (np.arange(len(labels)), labels)
    pred, old = logits.argmax(1), ref.argmax(1)
    ok, was = pred == labels, old == labels
    return dict(n=len(labels), nll=-live[true].mean(),
                delta_nll=(prev[true]-live[true]).mean(),
                kl=(np.exp(prev)*(prev-live)).sum(1).mean(),
                accuracy_pct=ok.sum()/10, delta_pp=(ok.sum()-was.sum())/10,
                lost=(was & ~ok).sum(), gained=(ok & ~was).sum(), changed=(pred!=old).sum())


def verify_order(folder, order, labels):
    with (folder/f"{order}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    plan = [("all",0,"full"), *itertools.product(SITES, DOSES, MODES)]
    assert len(rows) == len(plan)
    with np.load(folder/f"{order}_ref.npz", allow_pickle=False) as f:
        base = dict(f)
    for task in ("mnli", "qqp"):
        y = base[task+"_labels"]
        assert np.array_equal(labels.setdefault(task, y), y)
    results = {}
    for i, (row, key) in enumerate(zip(rows, plan)):
        assert (row["site"], float(row["dose"]), row["mode"]) == key
        assert row["order"] == order and row["seed"] == "42"
        z = base
        if i:
            with np.load(folder/f"{order}_{i:02d}.npz", allow_pickle=False) as f:
                z = dict(f)
        scores = {}
        for task, ref in (("mnli","before"), ("qqp","qqp")):
            scores[task] = metrics(z[task], labels[task], base[ref])
            for k, val in scores[task].items():
                assert abs(float(row[task+"_"+k])-val) < 1e-9, (order, i, task, k)
        results[key] = np.array([scores["mnli"]["nll"], scores["mnli"]["accuracy_pct"],
                                 scores["qqp"]["delta_pp"]])
    cal = read(folder/f"{order}_calibration.json")
    assert len(cal) == 32
    for rec in cal.values():
        uu, up, pp = np.array(rec["moments"]).T
        for d in DOSES:
            e = uu*(1-d)**2 + 2*d*(1-d)*up + pp*d*d
            expected = np.sqrt(e[0]/np.r_[uu[0],e[1:]])
            np.testing.assert_allclose(rec["scales"][str(d)], expected, rtol=1e-6)
    return results


def screen(results, saved):
    assert len(saved) == 8
    base = results["all",0,"full"]
    passing = []
    for idx, (site, d) in enumerate(itertools.product(SITES, DOSES)):
        row = saved[idx]
        assert (row["site"],row["dose"]) == (site,d)
        old = results[site,d,"old"]
        recover = old[1]-base[1]
        np.testing.assert_allclose([row["nll"],row["recovery_pp"],row["cost_pp"]],
                                   [old[0], recover, -old[2]], rtol=0, atol=1e-9)
        passed = recover >= 1-1e-9 and old[2] >= -.5
        for group, modes in (("scale", MODES[1:2]), ("random", MODES[2:])):
            curve = {x:np.mean([results[site,x,m] for m in modes],axis=0) for x in DOSES}
            best = min([base[0]] + [v[0] for v in curve.values() if v[2] >= -.5-1e-9])
            gaps = [curve[d][0]-old[0],best-old[0]]
            control = row["controls"][group]
            np.testing.assert_allclose([control["same_dose"],control["best_in_budget"]],
                                       gaps, rtol=0, atol=1e-9)
            passed = passed and min(gaps) > 0
        assert row["passes"] == bool(passed)
        if passed:
            passing.append((old[0],d,site,idx))
    return min(passing)[-1] if passing else None


def verify(folder, meta=None):
    if meta is None:
        meta = read(folder/"end.json")
    assert meta["status"] == "complete" and meta["action"] == "dev" and meta["per_task"] == 1000
    prior = folder.parent/"preflight/end.json"
    if not prior.exists():
        prior = HERE/"evidence/preflight.json"
    assert meta["inputs"] == read(prior)["inputs"]
    for name, checksum in meta["inputs"]["code"].items():
        archived = folder/(name+".orig")
        source = archived if archived.exists() else HERE/name
        assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum
    splits = folder.parent/"splits.json"
    if not splits.exists():
        splits = HERE/"evidence/splits.json"
    assert hashlib.sha256(splits.read_bytes()).hexdigest() == meta["inputs"]["splits"]
    assert len(list(folder.glob("*.npz"))) == 82
    saved = read(folder/"screen.json")
    labels = {}
    for order in ORDERS:
        log = meta["orders"][order]
        assert log["conditions"] == 41 and log["restored"]
        assert log["matched_rms_max_relative_error"] < 1e-4
        results = verify_order(folder, order, labels)
        idx = screen(results, saved[order])
        if order == "O1":
            choice = idx
    selected, transfer = [saved[o][choice] if choice is not None else None for o in ORDERS]
    assert saved["selection"] == selected and saved["transfer"] == transfer
    assert saved["passes"] == bool(transfer and transfer["passes"])
    return dict(conditions=82, predictions_including_repetitions=164000,
                calibration_positions=64, candidates=16, selection=selected,
                transfer=transfer, passes=saved["passes"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify(Path(sys.argv[1]))
    print("Development artifact verification complete")
