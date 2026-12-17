"""Immutable inputs and isolated output tree for the overnight D experiment."""
from pathlib import Path
import csv
import functools
import json
import math
import shutil
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V2CODE = HERE.parent / "continual_v2_20261216"
sys.path[:0] = [str(ROOT.parent), str(V2CODE), str(HERE.parent / "continual_v1_20261215")]
from probe_cache import V1, OUT as V2, D as A, MODEL, DATA, read, sha, write
from disk_budget import ensure_free
import score
import torch

OUT = ROOT / "outputs" / HERE.name
O1 = list(score.TASKS)
O2 = ["mnli","winogrande","sst2","siqa","qqp","fever"]
ORDERS = {"O1": O1, "O2": O2}
STACK = "stacked_no_orth"
ORTH = "stacked_orth"
SEEDS = [42, 43, 44]
BRANCHES = ["single", "single192", STACK]
N = 373754

def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))

def save_table(path, rows):
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        score.save_csv(path, rows)

def budget_disk():
    if shutil.disk_usage(ROOT).free < 8.10 * 2**30:
        ensure_free(8.15, "D: protect 8 GiB reserve, discard old test weights only")

def branch_dir(order, b, seed):
    assert order in ORDERS and seed in SEEDS
    assert b in BRANCHES or (order == "O1" and b == ORTH)
    root = V2/"C" if order == "O2" else V2/"B" if b == "single192" else V1
    return root/f"formal_seed{seed}"/b

@functools.lru_cache(None)
def checkpoint(order, b, seed, stage):
    seq = ORDERS[order]
    d = branch_dir(order,b,seed)
    assert read(d/"completed.json")["passed"]
    method = "stacked_lora" if b.startswith("stacked") else "single_lora"
    path = d / method / f"{method}_after_{seq[stage]}"
    adapters = seq[:stage+1] if b.startswith("stacked") else ["shared"]
    row = dict(phase="D2", order=order, branch=b, seed=str(seed), stage_index=str(stage),
               stage=seq[stage], expected_adapters="|".join(adapters), expected_path=str(path))
    # Original scorer reads TASKS for validation only. No v1/v2 files are modified.
    saved = score.TASKS
    try:
        score.TASKS = seq
        score.validate(row)
    finally:
        score.TASKS = saved
    m = read(path/"metadata.json")
    assert m["batch_size"] == 8 and m["max_length"] == 256 and m["evaluation_dtype"] == "float32"
    assert m["attention_backend"] == "math_sdpa"
    return row

def ck_path(order,b,seed,stage):
    return Path(checkpoint(order,b,seed,stage)["expected_path"])

def verify():
    assert __debug__ and torch.cuda.is_available()
    manifest = read(V2/"manifest.json")
    assert manifest["order_B"] == O1 and manifest["order_C"] == O2 and manifest["seeds"] == SEEDS
    assert manifest["data"] == DATA == sha(V1/"data_manifest.json")
    assert manifest["lock"] == read(V1/"source_lock.json")
    assert manifest["lock"]["model"]["revision"] == MODEL
    assert manifest["code"]["score.py"] == sha(V2CODE/"score.py")
    assert manifest["code"]["probe_cache.py"] == sha(V2CODE/"probe_cache.py")
    assert manifest["code"]["formal.py"] == sha(HERE.parent/"continual_v1_20261215/formal.py")
    for file in ["intruder_experiment/modeling.py","run_intruder_experiment.py"]:
        assert sha(ROOT/file) == read(V1/"formal_seed42/run_manifest.json")["code_sha256"][file]
    assert sha(A/"per_checkpoint.csv") == manifest["A"]["csv"]
    assert sha(A/"cache_manifest.json") == manifest["A"]["cache"]
    assert manifest["A"]["N"] == N
    budget_disk()
    docs,fp = score.setup()
    assert sum(len(r["ids"])-1 for r in docs) == N
    fp["D_code"] = {p.name:sha(p) for p in sorted(HERE.glob("*.py"))}
    lock = dict(fingerprint=fp, data=DATA, model=MODEL, orders=ORDERS, seeds=SEEDS,
                torch=str(torch.__version__), gpu=torch.cuda.get_device_name(),
                protocol=sha(HERE/"PROTOCOL.md"))
    path = OUT/"inputs.json"
    if path.exists():
        assert read(path) == lock, "Input or algorithm change requires a fresh output directory"
    else:
        write(path,lock)
    return docs,fp

def ppl(order,b,seed,stage,docs,fp,regress=False):
    row = checkpoint(order,b,seed,stage)
    original = score.D
    try:
        score.D = OUT/"D2"/order
        r = score.measure(row,docs,dict(fp,order=order))
    finally:
        score.D = original
    assert r["tokens"] == N and math.isfinite(r["ppl"])
    if regress:
        ref = next(x for x in csv_rows(A/"per_checkpoint.csv")
                   if x["expected_path"] == row["expected_path"])
        assert abs(float(ref["nll"])-r["nll"]) <= 1e-6, (ref["nll"], r["nll"])
    return r
