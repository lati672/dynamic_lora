"""E pilot. Only preflight or seed-42 dev. No optimizer and no confirmation evaluation."""
import argparse
import fcntl
import runpy
import shutil
import sys
import time
import traceback
from types import SimpleNamespace

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

from splits import HERE, ROOT, V1, OUT, DATA, SOURCES, dev_rows, read, digest
V3 = HERE.parent / "continual_v3_20261217"
sys.path.insert(0, str(V3))
import common as c
import diagnose as diag
from projection import DOSES, MODES, SITES, Local

D = ROOT / "outputs/continual_v3_resume44_20261217"
SPLIT_HASH = "787a990a952d71162a8894e05a3469b6e33e8879f2e47267140253cacf9a34f2"
PLAN = [(s, d, m) for s in SITES for d in DOSES for m in MODES]


def verify():
    assert torch.cuda.is_available() and c.sha(V1/"data_manifest.json") == DATA
    assert c.sha(OUT/"splits.json") == SPLIT_HASH
    assert read(D/"end.json")["completed_jobs"] == 946
    fp = read(D/"inputs.json")["fingerprint"]
    for file in ("common.py", "diagnose.py", "geometry.py"):
        assert c.sha(V3/file) == fp["D_code"][file]
    for file in ("intruder_experiment/modeling.py", "run_intruder_experiment.py"):
        assert c.sha(ROOT/file) == read(V1/"formal_seed42/run_manifest.json")["code_sha256"][file]
    for file, checksum in fp["base"].items():
        assert c.sha(c.score.BASE/file) == checksum
    inputs = {}
    for order, seq in c.ORDERS.items():
        j = seq.index("qqp")
        for seed in c.SEEDS:
            key = (order, c.STACK, seed, j)
            prev, curr = [c.ck_path(*key[:3], i) for i in (j-1, j)]
            ref = read(D/"D1"/order/c.STACK/str(seed)/f"{j}_mnli_to_qqp/core.json")
            assert diag.signature(*key) == ref["inputs"]
            inputs[f"{order}_{seed}"] = dict(sha=ref["inputs"],
                frozen_tensors=diag.verify_frozen(prev, curr, seq[:j]))
    return dict(checkpoints=inputs, splits=SPLIT_HASH, code={
        p.name:c.sha(p) for p in sorted(HERE.glob("*.py")) if not p.name.startswith(".")})


def train_rows(task, count):
    rows = load_from_disk(str(V1/"frozen_data"/task/"train")).select(range(count))
    expected = read(V1/"data_manifest.json")["tasks"][task]["splits"]["train"]["rows"]
    for i, row in enumerate(rows):
        assert digest(row["text"]) == expected[i]["text_sha256"]
        assert row["source_index"] == expected[i]["source_index"] and row["label"] == expected[i]["label"]
    return rows


def batches(rows, tokenizer):
    args = SimpleNamespace(batch_size=8, max_length=256, num_workers=0)
    xs, ys = [], []
    for batch in diag.make_loader(rows, tokenizer, args, False, 42):
        ys.append(batch.pop("labels"))
        xs.append({k:v.cuda() for k,v in batch.items()})
    return xs, torch.cat(ys)


def predict(model, task, data):
    return torch.cat([model(task, **x).cpu() for x in data[task][0]])


@torch.no_grad()
def run_order(order, data, calibration, folder, preflight):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    idx = c.ORDERS[order].index("qqp")
    key = (order, c.STACK, 42)
    model = diag.load(*key, idx-1)
    before = predict(model, "mnli", data)
    del model
    model = diag.load(*key, idx)
    full = {task:predict(model, task, data) for task in SOURCES}
    probe = Local(model)
    with diag.without_new(model):
        off_error = diag.check_logits(before, predict(model, "mnli", data))
        with probe.collect():
            for x in calibration:
                probe.mask = x["attention_mask"]
                model("mnli", **x)
        probe.finish()
        rms_error = probe.check_calibration(calibration, model)
    print(order, "logit and RMS checks", off_error, rms_error, flush=True)
    rows = []
    def record(site, dose, mode, preds):
        old = diag.metrics(preds["mnli"], data["mnli"][1], before)
        new = diag.metrics(preds["qqp"], data["qqp"][1], full["qqp"])
        rows.append(dict(order=order, seed=42, site=site, dose=dose, mode=mode,
                         **{"mnli_"+k:v for k,v in old.items()}, **{"qqp_"+k:v for k,v in new.items()}))
    record("all", 0, "full", full)
    if not preflight:
        diag.pack(folder/f"{order}_ref.npz", before=before,
                  **{task+"_labels":data[task][1] for task in SOURCES}, **full)
    for n, (site, dose, mode) in enumerate(PLAN, 1):
        with probe.apply(site, mode, dose):
            preds = {task:predict(model, task, data) for task in SOURCES}
        record(site, dose, mode, preds)
        if not preflight:
            diag.pack(folder/f"{order}_{n:02}.npz", **preds)
            c.write(folder/"progress.json", dict(order=order, n=n, total=len(PLAN), utc=c.utc()))
            print(order, n, site, dose, mode, flush=True)
    assert all(torch.equal(v["param"], v["a"]) for v in probe.layers.values())
    for task in SOURCES:
        diag.check_logits(full[task], predict(model, task, data))
    assert len(rows) == 41
    if not preflight:
        c.save_table(folder/f"{order}.csv", rows)
        c.write(folder/f"{order}_calibration.json", {
            name:{"moments":v["moments"].tolist(),"scales":{str(d):f.tolist()
                  for d,f in v["factors"].items()}} for name,v in probe.layers.items()})
    return dict(conditions=len(rows), seconds=time.monotonic()-started, off_max_error=off_error,
                matched_rms_max_relative_error=rms_error, restored=True,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("preflight", "dev"))
    action = parser.parse_args().action
    if not __debug__ or shutil.disk_usage(ROOT).free < 8.1*2**30:
        raise RuntimeError("Need assertions enabled and at least 8.1 GiB free")
    lock = (OUT/"pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    diag.formal.settings()
    diag.formal.run.seed_everything(42)
    inputs = verify()
    preflight = action == "preflight"
    if not preflight:
        prior = read(OUT/"preflight"/"end.json")
        assert prior["status"] == "complete" and inputs == prior["inputs"]
    folder = OUT/action
    folder.mkdir(exist_ok=preflight)
    meta = dict(status="running", started=c.utc(), inputs=inputs, device=torch.cuda.get_device_name(),
                action=action, per_task=16 if preflight else 1000, orders={})
    c.write(folder/"end.json", meta)
    try:
        tok = AutoTokenizer.from_pretrained(c.score.BASE, local_files_only=True)
        tok.pad_token, tok.padding_side = tok.eos_token, "right"
        calibration = batches(train_rows("mnli", 64), tok)[0]
        data = {}
        for task in SOURCES:
            rows = train_rows(task, 80).select(range(64,80)) if preflight else dev_rows(read(OUT/"splits.json"), task)
            data[task] = batches(rows, tok)
        for order in ("O1", "O2"):
            meta["orders"][order] = run_order(order, data, calibration, folder, preflight)
            print(order, meta["orders"][order], flush=True)
        if not preflight:
            # V1 is on sys.path and its summarize.py writes files on import.
            summarize = runpy.run_path(str(HERE / "summarize.py"))["summarize"]
            c.write(folder/"screen.json", summarize(folder))
        meta.update(status="complete", finished=c.utc())
    except BaseException:
        meta.update(status="failed", failed=c.utc(), error=traceback.format_exc())
        raise
    finally:
        c.write(folder/"end.json", meta)


if __name__ == "__main__":
    main()
