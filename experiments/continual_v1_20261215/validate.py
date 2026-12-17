"""Pinned six-task data preparation and four-branch GPU validation.

Run from the repository root. This validates infrastructure, not accuracy.
Only the final smoke checkpoint of each branch is retained to limit storage.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from datasets import Dataset, load_from_disk
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from transformers import AutoTokenizer

from dynamic_lora import run_intruder_experiment as run
from dynamic_lora.intruder_experiment import data as source
from dynamic_lora.intruder_experiment.modeling import ContinualClassifier


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/continual_v1_20261215"
TASKS = list(source.TASK_SPECS)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    lockpath = OUT / "source_lock.json"
    if lockpath.exists():
        lock = json.loads(lockpath.read_text())
    else:
        api = HfApi()
        lock = {"model": {"repo": "Kt672/Dolma_pretain",
                          "revision": api.model_info("Kt672/Dolma_pretain").sha},
                "datasets": {}}
        for repo, rev in [("nyu-mll/glue", "main"), ("allenai/social_i_qa", "refs/convert/parquet"),
                          ("allenai/winogrande", "refs/convert/parquet"), ("fever/fever", "refs/convert/parquet")]:
            lock["datasets"][repo] = api.dataset_info(repo, revision=rev).sha
        save(lockpath, lock)
    model = snapshot_download(lock["model"]["repo"], revision=lock["model"]["revision"])
    lock["model"]["local_path"] = model
    save(lockpath, lock)
    metadata = Path(model) / "training_metadata.json"
    if metadata.exists():
        save(OUT / "model_training_metadata.json", json.loads(metadata.read_text()))
    real_load = source.load_dataset

    def pinned_load(repo, config=None, data_files=None):
        if repo != "parquet":
            return real_load(repo, config, revision=lock["datasets"][repo])
        local = {}
        for split, url in data_files.items():
            repo_id, filename = url.split("/datasets/", 1)[1].split("/resolve/refs%2Fconvert%2Fparquet/")
            local[split] = hf_hub_download(repo_id, filename, repo_type="dataset",
                                         revision=lock["datasets"][repo_id])
        return real_load("parquet", data_files=local)

    source.load_dataset = pinned_load
    manifest = {"data_seed": 42, "sources": lock, "tasks": {}}
    for task in TASKS:
        target = OUT / "frozen_data" / task
        if target.exists():
            print("[data:cached]", task, flush=True)
            manifest["tasks"][task] = json.loads((target / "manifest.json").read_text())
            continue
        print("[data:prepare]", task, flush=True)
        train, evaluation = source.load_and_sample_task(task, 8000, 1000, 42, OUT / "source_indices")
        spec = source.TASK_SPECS[task]
        entry = {"dataset": spec.dataset, "config": spec.config, "data_files": spec.data_files,
                 "requested_train": 8000, "requested_eval": 1000, "splits": {}}
        hashes = {}
        for name, ds in [("train", train), ("eval", evaluation)]:
            ids = json.loads((OUT / "source_indices" / f"{task}_{name}_indices.json").read_text())
            rows = [{**dict(row), "source_index": index, "text_sha256": digest(row["text"])}
                    for row, index in zip(ds, ids)]
            frozen = Dataset.from_list(rows)
            frozen.save_to_disk(str(target / name))
            hashes[name] = {r["text_sha256"] for r in rows}
            entry["splits"][name] = {"count": len(rows), "fingerprint": ds._fingerprint,
                                     "rows": [{"source_index": r["source_index"], "text_sha256": r["text_sha256"],
                                               "label": r["label"]} for r in rows]}
        entry["train_eval_text_overlap_count"] = len(hashes["train"] & hashes["eval"])
        entry["formal_status"] = "review_overlap" if entry["train_eval_text_overlap_count"] else "ready"
        save(target / "manifest.json", entry)
        manifest["tasks"][task] = entry
    save(OUT / "data_manifest.json", manifest)
    save(OUT / "environment.json", {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
         "runner_sha256": digest(Path(__file__).read_text()), "torch": torch.__version__,
         "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
         "packages": subprocess.check_output([str(ROOT / ".venv/bin/python"), "-m", "pip", "freeze"], text=True).splitlines()})
    return lock


def validate(branch, lock):
    method = {"full": "full", "single": "single_lora", "stacked_no_orth": "stacked_lora",
              "stacked_orth": "stacked_lora"}[branch]
    folder = OUT / "smoke" / branch
    if (folder / "validation.json").exists():
        print("[branch:already_validated]", branch, flush=True)
        return
    data = {}
    for task in TASKS:
        train = load_from_disk(str(OUT / "frozen_data" / task / "train"))
        evaluation = load_from_disk(str(OUT / "frozen_data" / task / "eval"))
        data[task] = (train.select(range(16)), evaluation.select(range(16)))
    args = SimpleNamespace(model_name=lock["model"]["local_path"], output_dir=folder,
         train_samples_per_task=16, eval_samples_per_task=16, task_sequence=TASKS, methods=[method],
         adapter_eval_mode="all", rank=32, lora_alpha=32, lora_dropout=0.05,
         orthogonal_penalty_weight=0.03 if branch == "stacked_orth" else 0.0,
         orthogonal_penalty_type="effective_update", orthogonal_schedule="linear", orthogonal_delay_epochs=1,
         target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], epochs=1, batch_size=2,
         learning_rate=2e-5 if method == "full" else 5e-5, weight_decay=0.01,
         warmup_ratio=0.06, max_length=256, seed=42, num_workers=0, save_checkpoints=True)
    folder.mkdir(parents=True, exist_ok=True)
    run.write_config(folder / "config.json", args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    run.seed_everything(42)
    records = []
    original_train, original_save = run.train_stage, ContinualClassifier.save_checkpoint
    original_evaluate = run.evaluate

    def fp32_evaluate(model, *pos, **kw):
        dtypes = [(p, p.dtype) for p in model.parameters()]
        try:
            model.float()
            return original_evaluate(model, *pos, **kw)
        finally:
            for p, dtype in dtypes:
                p.data = p.data.to(dtype=dtype)

    def checked_train(model, task, dataset, tokenizer, args, device, seed, **kwargs):
        if method == "stacked_lora":
            assert model.active_adapters == TASKS[:TASKS.index(task)+1]
        frozen = [(p, p._version) for p in model.parameters() if not p.requires_grad]
        active = [(p, p._version) for p in model.parameters() if p.requires_grad]
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.monotonic()
        loss = original_train(model, task, dataset, tokenizer, args, device, seed, **kwargs)
        torch.cuda.synchronize()
        assert math.isfinite(loss), "Nonfinite training loss"
        assert all(p._version == v for p, v in frozen), "Frozen parameter changed"
        assert any(p._version > v for p, v in active), "No optimizer parameter updates"
        row = {"task": task, "loss": loss, "seconds": time.monotonic()-start,
               "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
               "trainable_parameters": sum(p.numel() for p, _ in active),
               "total_parameters": sum(p.numel() for p in model.parameters()),
               "dtype": str(next(model.parameters()).dtype), "optimizer_steps": 8,
               "active_adapters": list(model.active_adapters), "frozen_parameters_unchanged": True}
        records.append(row)
        save(folder / "resource_records.json", records)
        return loss

    def checked_save(model, path, metadata):
        if metadata["stage"] != TASKS[-1]:
            return
        original_save(model, path, metadata)
        dtypes = [(p, p.dtype) for p in model.parameters()]
        model.float()
        model.eval()
        probes = []
        for task in TASKS:
            for batch in run.make_loader(data[task][1], tokenizer, args, False, 42):
                batch.pop("labels")
                with torch.no_grad():
                    expected = model(task, **{k:v.to("cuda") for k,v in batch.items()}).cpu()
                probes.append((task, batch, expected))
        loaded, saved = ContinualClassifier.load_checkpoint(path)
        assert all(torch.equal(v.cpu(), loaded.state_dict()[k]) for k,v in model.state_dict().items()), "Checkpoint weights differ"
        loaded.set_active_adapters(saved["adapters"])
        loaded.to("cuda").float().eval()
        buffers = {k: (v.detach().cpu()-dict(loaded.named_buffers())[k].detach().cpu()).abs().max().item()
                   for k,v in model.named_buffers() if k in dict(loaded.named_buffers()) and v.numel()}
        print("[reload:buffer_differences]", buffers, flush=True)
        differences = []
        mismatches = 0
        for task, batch, expected in probes:
            with torch.no_grad():
                actual = loaded(task, **{k:v.to("cuda") for k,v in batch.items()}).cpu()
            # Record BF16 logit differences rather than assuming FP32-level
            # equality. Acceptance requires exact saved weights and predictions.
            mismatches += (expected.argmax(-1) != actual.argmax(-1)).sum().item()
            torch.testing.assert_close(expected, actual, rtol=1e-4, atol=1e-4)
            differences.append((expected-actual).abs().max().item())
        save(folder / "reload_diagnostics.json", {"buffer_differences": buffers,
             "prediction_mismatches": mismatches, "max_logit_difference": max(differences)})
        assert mismatches == 0, "Reload predictions differ; see reload_diagnostics.json"
        save(folder / "reload_validation.json", {"passed": True, "probe_examples": 96,
             "weights_exact": True, "predictions_exact": True,
             "evaluation_dtype": "float32", "rtol": 1e-4, "atol": 1e-4,
             "logits_bitwise_equal": max(differences) == 0,
             "max_logit_difference": max(differences), "active_adapters": saved["adapters"]})
        del loaded
        for p, dtype in dtypes:
            p.data = p.data.to(dtype=dtype)
        gc.collect()
        torch.cuda.empty_cache()

    run.train_stage = checked_train
    run.evaluate = fp32_evaluate
    ContinualClassifier.save_checkpoint = checked_save
    try:
        print("[branch:start]", branch, flush=True)
        started = time.monotonic()
        run.run_method(method, data, tokenizer, args, torch.device("cuda"))
        result = folder / ("full_finetune" if method == "full" else method) / "results.csv"
        rows = list(csv.DictReader(result.open()))
        assert len(rows) == 21 and len(records) == 6
        assert all(math.isfinite(float(r["loss"])) for r in rows)
        save(folder / "validation.json", {"passed": True, "branch": branch, "eval_rows": len(rows),
             "seconds": time.monotonic()-started, "note": "16 examples per split; infrastructure check only"})
        print("[branch:passed]", branch, flush=True)
    finally:
        run.train_stage = original_train
        run.evaluate = original_evaluate
        ContinualClassifier.save_checkpoint = original_save
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", choices=["all", "full", "single", "stacked_no_orth", "stacked_orth"], default="all")
    cli = parser.parse_args()
    assert torch.cuda.is_available(), "GPU required"
    # Use one explicit attention backend for training and reloaded evaluation.
    # Fused BF16 SDPA produced weight-identical but prediction-different probes.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    lock = prepare()
    for branch in (["full", "single", "stacked_no_orth", "stacked_orth"] if cli.branch == "all" else [cli.branch]):
        validate(branch, lock)
    print("[validation:done]", flush=True)
