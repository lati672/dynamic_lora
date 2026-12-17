"""Freeze unused GLUE validation rows for E. Confirmation stores identities only."""
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from dynamic_lora.intruder_experiment.data import normalize_example

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V1 = ROOT / "outputs/continual_v1_20261215"
OUT = ROOT / "outputs" / HERE.name
DATA = "ec8f2c32e77261e009527ef8c2e166b1a158c0726de38b03fef73cb4d49a6c10"
GLUE = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
SOURCES = {"mnli": "validation_matched", "qqp": "validation"}
CHECKSUMS = {
    "mnli": "7f918c09d9c35446b8e8f06a5672f8ab704e2897fecbf52e2e154141f3d7c421",
    "qqp": "efd86a539c412d74874ee451573d7bd142f56c47fe36de033b9f367d8bb0fa71",
}
SIZE = 1000


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def source(task):
    hub = Path(read(V1 / "source_lock.json")["model"]["local_path"]).parents[2]
    path = hub / "datasets--nyu-mll--glue/snapshots" / GLUE / task
    path /= SOURCES[task] + "-00000-of-00001.parquet"
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    if checksum != CHECKSUMS[task]:
        raise ValueError("Parquet checksum mismatch")
    return pq.read_table(path), checksum


def row_at(table, task, i):
    return normalize_example(table.slice(i, 1).to_pylist()[0], task)


def plan():
    frozen = V1 / "data_manifest.json"
    assert __debug__ and hashlib.sha256(frozen.read_bytes()).hexdigest() == DATA
    manifest = read(frozen)
    assert manifest["sources"]["datasets"]["nyu-mll/glue"] == GLUE
    used = {r["text_sha256"] for t in manifest["tasks"].values()
            for split in t["splits"].values() for r in split["rows"]}
    result = dict(data=DATA, glue=GLUE, data_seed=42, tasks={})
    for task, split in SOURCES.items():
        table, checksum = source(task)
        old = manifest["tasks"][task]["splits"]["eval"]["rows"]
        excluded = {r["source_index"] for r in old}
        assert len(excluded) == len(old) == SIZE
        for r in old:
            x = row_at(table, task, r["source_index"])
            assert digest(x["text"]) == r["text_sha256"] and x["label"] == r["label"]
        chosen = []
        for i in sorted(set(range(len(table))) - excluded,
                        key=lambda i: digest(f"E-v1:42:{task}:{split}:{i}")):
            x = row_at(table, task, i)
            if not x or digest(x["text"]) in used:
                continue
            h = digest(x["text"])
            used.add(h)
            chosen.append(dict(source_index=i, text_sha256=h))
            if len(chosen) == 2 * SIZE:
                break
        assert len(chosen) == 2 * SIZE
        result["tasks"][task] = dict(split=split, sha256=checksum,
                                     dev=chosen[:SIZE], confirmation=chosen[SIZE:])
    return result


def dev_rows(manifest, task):
    entry = manifest["tasks"][task]
    table, checksum = source(task)
    assert checksum == entry["sha256"]
    rows = []
    for r in entry["dev"]:
        x = row_at(table, task, r["source_index"])
        assert digest(x["text"]) == r["text_sha256"]
        rows.append(x)
    assert len(rows) == SIZE
    return rows


if __name__ == "__main__":
    if not __debug__ or shutil.disk_usage(ROOT).free < 8.1 * 2**30:
        raise RuntimeError("Need assertions enabled and at least 8.1 GiB free")
    obj = plan()
    OUT.mkdir(exist_ok=True)
    dst = OUT / "splits.json"
    if dst.exists():
        assert read(dst) == obj
    else:
        with dst.open("x") as f:
            json.dump(obj, f, indent=2)
    print("Verified frozen rows and new splits", digest(dst.read_text()),
          {t: (len(e["dev"]), len(e["confirmation"])) for t, e in obj["tasks"].items()})
