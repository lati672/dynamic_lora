"""Development-only decision. Never pool random draws or orders as extra seeds."""
import csv
import math
from statistics import mean

MAX_COST_PP = 0.5
MIN_RECOVERY_PP = 1.0
DOSES = (.25, .5, .75, 1.)
SITES = ("q_proj", "v_proj")
MODES = ("old", "scale", "random0", "random1", "random2")


def curves(path, order):
    with path.open(newline="") as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 41
    assert all(r["order"] == order and int(r["seed"]) == 42 and
               int(r["mnli_n"]) == int(r["qqp_n"]) == 1000 for r in raw)
    rows = {(r["site"],float(r["dose"]),r["mode"]): r for r in raw}
    base = rows["all",0,"full"]
    points = {}
    for site in SITES:
        for d in DOSES:
            for group in ("old","scale","random"):
                vals = [rows[site,d,m] for m in MODES if m.startswith(group)]
                def avg(key):
                    return mean(float(r[key]) for r in vals)
                point = dict(nll=avg("mnli_nll"), cost_pp=-avg("qqp_delta_pp"),
                             recovery_pp=avg("mnli_accuracy_pct")-float(base["mnli_accuracy_pct"]))
                assert all(math.isfinite(x) for x in point.values())
                points[site,d,group] = point
    result = []
    for site in SITES:
        for d in DOSES:
            p = points[site,d,"old"]
            controls = {}
            for group in ("scale","random"):
                eligible = [points[site,x,group]["nll"] for x in DOSES
                            if points[site,x,group]["cost_pp"] <= MAX_COST_PP+1e-9]
                controls[group] = dict(same_dose=points[site,d,group]["nll"]-p["nll"],
                    best_in_budget=min([float(base["mnli_nll"]),*eligible])-p["nll"])
            passes = (p["recovery_pp"] >= MIN_RECOVERY_PP-1e-9 and p["cost_pp"] <= MAX_COST_PP+1e-9
                      and all(x > 0 for c in controls.values() for x in c.values()))
            result.append(dict(site=site,dose=d,controls=controls,passes=passes,**p))
    return result


def summarize(folder):
    first, second = [curves(folder/f"{o}.csv", o) for o in ("O1","O2")]
    candidates = [i for i,p in enumerate(first) if p["passes"]]
    choice = min(candidates,key=lambda i:(first[i]["nll"],first[i]["dose"],first[i]["site"]),
                 default=None)
    return dict(O1=first, O2=second, selection=first[choice] if choice is not None else None,
                transfer=second[choice] if choice is not None else None,
                passes=choice is not None and second[choice]["passes"])
