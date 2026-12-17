"""Offline, descriptive MNLI analysis of frozen dev logits, with no model calls."""
from pathlib import Path
import csv
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
for run in ("ed11", "ed12"):
    sys.path.insert(0, str(HERE.parent / f"continual_v4_{run}_20261218"))
import audit_ed11 as before
import audit_ed12 as pairs

DRAWS = 20000
SEED = 20261218
KEYS = ("confidence", "p_true", "margin", "distance")


def save(file, rows):
    with (OUT / file).open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def scores(z, y):
    z = z.astype(np.float64)
    assert z.shape[0] == len(y) and np.isfinite(z).all()
    top = z.argmax(axis=1)
    p = np.exp(z - z.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    idx = np.arange(len(y)), y
    other = z.copy()
    other[idx] = -np.inf
    margin = z[idx] - other.max(axis=1)
    ordered = np.sort(z, axis=1)
    # Euclidean distance to the nearest argmax tie in logit coordinates.
    distance = (ordered[:, -1] - ordered[:, -2]) / np.sqrt(2)
    assert (distance > 0).all() and np.array_equal(margin > 0, top == y)
    return dict(pred=top, confidence=p.max(axis=1), p_true=p[idx],
                margin=margin, distance=distance)


def groups(y, pre, full, after):
    p, f, a = [stage["pred"] == y for stage in (pre, full, after)]
    return dict(restored=p & ~f & a, reversed=~p & f & ~a,
                still_lost=p & ~f & ~a, retained_gain=~p & f & a)


def compare(title, x, y, rng):
    # Independent resampling of disjoint sets of questions, conditional on membership.
    bx = rng.choice(x, size=(DRAWS, len(x)))
    by = rng.choice(y, size=(DRAWS, len(y)))
    def rank(a, b):
        diff = a[..., :, None] - b[..., None, :]
        return ((diff > 0) + 0.5 * (diff == 0)).mean(axis=(-1, -2))
    d = np.median(bx, axis=1) - np.median(by, axis=1)
    lo, hi = np.quantile(d, [.025, .975])
    left, right = np.quantile(rank(bx, by), [.025, .975])
    return dict(**title, n_a=len(x), n_b=len(y), median_a=np.median(x), median_b=np.median(y),
                diff=np.median(x)-np.median(y), lo=lo, hi=hi,
                prob_a_above_b=rank(x, y), rank_lo=left, rank_hi=right)


def gate(labels, base, blocks):
    """Replay one common cutoff on both tasks. Include all-on and all-off, preserve ties."""
    rows = []
    for b in pairs.PAIRS:
        for key in ("confidence", "distance"):
            scores_by_task, effects = [], []
            for task, y in labels.items():
                f = scores(base["O1", task], y)
                new = blocks["O1", b, "pair", task].argmax(1)
                scores_by_task.append(f[key])
                effects.append((new == y).astype(int) - (f["pred"] == y).astype(int))
            cut = np.unique(np.concatenate([[-np.inf], *scores_by_task]))
            deltas = {}
            for task, s, g in zip(labels, scores_by_task, effects):
                idx = np.argsort(s)
                totals = np.r_[0, g[idx].cumsum()]
                deltas[task] = totals[np.searchsorted(s[idx], cut, side="right")]
                for j in (0, len(cut)//2, len(cut)-1):
                    assert deltas[task][j] == g[s <= cut[j]].sum()
            for side in ("low", "high"):
                m, q = deltas["mnli"], deltas["qqp"]
                if side == "high":
                    m, q = m[-1] - m, q[-1] - q
                rows.append(dict(pair=b, score=key, apply_to=side, rules=len(cut),
                                 max_mnli=m.max(), max_mnli_qqp_loss_le5=m[q >= -5].max(),
                                 clears_absolute_targets=int(np.any((m >= 10) & (q >= -5)))))
    save("gate_bounds.csv", rows)
    return rows


def flip_check():
    # Seed 42/44 do not have the pre-QQP predictions required for true recovery counts.
    c = pairs.c
    labels, blocks, rec = c.load42()
    c.loadnew(labels, blocks, rec)
    rows = []
    y = labels["mnli"]
    for seed in c.SEEDS:
        for order in c.ORDERS:
            f = scores(blocks[seed, order, "mnli", 100], y)
            correct = f["pred"] == y
            off = blocks[seed, order, "mnli", 0].argmax(1) == y
            for kind, mask in (("wrong_to_right", ~correct & off), ("right_to_wrong", correct & ~off)):
                rows.append(dict(seed=seed, order=order, flip=kind, n=mask.sum(),
                                 **{k: np.median(f[k][mask]) for k in KEYS}))
    save("all_v_off_flips.csv", rows)


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    OUT.mkdir(exist_ok=True)
    _, labels, base, blocks, _ = pairs.load()
    old = {(int(r["pair"]), r["mode"]): r for r in pairs.a.table(pairs.RESULT/"recovery.csv")}
    rng = np.random.default_rng(SEED)
    summary, examples, differences, returns = [], [], [], []
    checks = 0
    for order, ids, y, z0, z1, off, _, _ in before.check():
        assert np.array_equal(y, labels["mnli"])
        pre, full = scores(z0, y), scores(z1, y)
        configs = {"all_v_off": off}
        if order == "O1":
            assert np.array_equal(z1, base["O1", "mnli"])
            for b in pairs.PAIRS:
                for mode in ("pair", "uniform"):
                    configs[f"P{b}_{mode}"] = blocks[order, b, mode, "mnli"]
        for label, z in configs.items():
            post = scores(z, y)
            tag = dict(order=order, intervention=label)
            masks = groups(y, pre, full, post)
            assert sum(m.sum() for m in masks.values()) == (84 if order == "O1" else 96)
            changed = full["pred"] != post["pred"]
            same_as_pre = pre["pred"] == post["pred"]
            returns.append(dict(**tag, changed=changed.sum(),
                                returned_to_pre=(changed & same_as_pre).sum(),
                                reversed=masks["reversed"].sum(),
                                reversed_to_pre=(same_as_pre & masks["reversed"]).sum()))
            if label.startswith("P"):
                b, mode = label[1:].split("_")
                prev = old[int(b), mode]
                assert int(prev["restored"]) == masks["restored"].sum()
                assert int(prev["reversed_gain"]) == masks["reversed"].sum()
                checks += 1
            stages = {"before_qqp": pre, "full": full, "intervened": post}
            for name, mask in masks.items():
                for stage, values in stages.items():
                    row = dict(**tag, group=name, n=mask.sum(), stage=stage)
                    for k in KEYS:
                        q1, mid, q3 = np.quantile(values[k][mask], [.25, .5, .75])
                        row.update({k: mid, k+"_q1": q1, k+"_q3": q3})
                        if k in ("confidence", "distance"):
                            boundary = np.quantile(values[k], .1)
                            row[k+"_p10_all"] = boundary
                            row[k+"_bottom_decile_n"] = (values[k][mask] <= boundary).sum()
                    summary.append(row)
                if label == "P1_pair":
                    for i in np.flatnonzero(mask):
                        item = dict(source_index=ids[i], row=i, group=name, gold=y[i])
                        for stage, values in stages.items():
                            item.update({stage+"_"+k: v[i] for k, v in values.items()})
                        examples.append(item)
            if label in ("P1_pair", "all_v_off"):
                for first, second in (("restored", "reversed"), ("restored", "still_lost"),
                                      ("reversed", "retained_gain")):
                    for k in ("confidence", "distance"):
                        differences.append(compare(dict(**tag, a=first, b=second, metric=k),
                                                   full[k][masks[first]], full[k][masks[second]], rng))
    assert checks == 12 and len(examples) == len({x["source_index"] for x in examples}) == 84
    save("distributions.csv", summary)
    save("p1_examples.csv", examples)
    save("contrasts.csv", differences)
    save("returns.csv", returns)
    rules = gate(labels, base, blocks)
    flip_check()
    result = dict(seed=43, mnli_dev=1000, qqp_dev=1000, checked_pair_or_control=checks,
                  p1_transition_rows=len(examples), bootstrap_draws=DRAWS, rng_seed=SEED,
                  replay_passes=sum(r["clears_absolute_targets"] for r in rules),
                  splits_sha256=pairs.a.sha(pairs.a.V4.parent/"splits.json"),
                  inputs={module.HERE.name: pairs.a.sha(module.RESULT/"remote.sha256")
                          for module in (before, pairs, pairs.c)})
    (OUT/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result)


if __name__ == "__main__":
    main()
