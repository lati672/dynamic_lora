"""Build a planned Dolma evaluation list and check v1 classification contrasts locally."""
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "continual_v1_20261215"
RESULTS = V1 / "three_seed_results"


def read_csv(name):
    with (RESULTS / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    configs = json.loads((V1 / "formal_results/planned_configs.json").read_text())
    audit = json.loads((RESULTS / "audit.json").read_text())
    seeds = audit["seeds"]
    tasks = configs["single"]["task_sequence"]
    assert seeds == [42, 43, 44] and len(tasks) == 6 and len(configs) == 4
    assert audit["frozen_config_comparison_passed"] and not audit["errors"]
    source = read_csv("stage_accuracy_per_seed.csv")
    acc = {(r["branch"], int(r["seed"]), tasks.index(r["stage"]), tasks.index(r["eval_task"])):
           float(r["accuracy_percent"]) for r in source}
    assert len(acc) == len(source) == audit["stage_eval_cells"] == 252
    recorded = read_csv("per_seed_metrics.csv")
    ref = {(r["branch"], int(r["seed"])): r for r in recorded}
    assert len(ref) == len(recorded) == 12
    values = {}
    base = Path(configs["single"]["model_name"])
    queue = [dict(phase="A1", branch="base", seed="", stage_index=-1, stage="base",
                  expected_adapters="", expected_path=str(base))]
    for branch, cfg in configs.items():
        assert cfg["task_sequence"] == tasks and cfg["model_name"] == str(base)
        method, = cfg["methods"]
        folder = "full_finetune" if method == "full" else method
        root = Path(cfg["output_dir"]).parents[1]
        for seed in seeds:
            acquired = [acc[branch, seed, i, i] for i in range(6)]
            final = [acc[branch, seed, 5, i] for i in range(6)]
            forgetting = mean(acquired[i] - final[i] for i in range(5))
            best = mean(max(acc[branch, seed, t, i] for t in range(i, 6)) - final[i]
                        for i in range(5))
            v = dict(accuracy_percent=mean(final), forgetting_acquired_pp=forgetting,
                     forgetting_best_pp=best, bwt_pp=-forgetting)
            for k, x in v.items():
                assert isclose(x, float(ref[branch, seed][k]), abs_tol=1e-8)
            values[branch, seed] = dict(acquisition=mean(acquired), retention=-5*forgetting/6,
                                        final=mean(final), forgetting=forgetting, best=best)
            for i, task in enumerate(tasks):
                adapters = {"full": [], "single_lora": ["shared"], "stacked_lora": tasks[:i+1]}[method]
                path = root / f"formal_seed{seed}" / branch / folder / f"{method}_after_{task}"
                queue.append(dict(phase="A1" if i == 5 else "A2", branch=branch, seed=seed,
                                  stage_index=i, stage=task, expected_adapters="|".join(adapters),
                                  expected_path=str(path)))
    assert len({r["expected_path"] for r in queue}) == len(queue) == 73
    assert sum(r["phase"] == "A1" for r in queue) == 13
    contrasts = []
    for left, right in [("stacked_no_orth", "single"), ("stacked_orth", "stacked_no_orth"),
                        ("stacked_orth", "single")]:
        for metric in values[left, seeds[0]]:
            diffs = [values[left, s][metric] - values[right, s][metric] for s in seeds]
            contrasts.append(dict(left=left, right=right, metric=metric,
                                  **{f"seed{s}_pp": v for s, v in zip(seeds, diffs)},
                                  mean_pp=mean(diffs), sd_pp=stdev(diffs)))
    write_csv("v1_paired_deltas.csv", contrasts)
    write_csv("dolma_plan.csv", sorted(queue, key=lambda r: r["phase"]))


if __name__ == "__main__":
    main()
