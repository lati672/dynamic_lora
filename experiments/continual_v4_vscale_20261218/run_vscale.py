"""Frozen developer-set experiment. Change only QQP's V update in RAM."""
from contextlib import contextmanager
from pathlib import Path
import fcntl
import sys
import shutil
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "continual_v4_20261217"))
import pilot as e

OUT = e.ROOT / "outputs" / HERE.name
PRIOR = e.OUT / "dev"
PILOT = "bdc340b69e4780992003a7374f5f5955cbaff9e7b1589efa8220f3ec4666c216"
REF = {"O1": "1ece812487b8943144f8565708a2089caba891db5036a88459f310767f8697fc",
       "O2": "3c208e4f1aefdae167d9a3d8bd68dc02fb3275fc7573c699806083a8ed4408fe"}
KEEP_PCT = (50, 25, 10, 0)


@contextmanager
def scale_v(slots, pct):
    assert pct in KEEP_PCT
    try:
        for param, original in slots.values():
            param.copy_(original * (pct/100))
        yield
    finally:
        for param, original in slots.values():
            param.copy_(original)


@torch.no_grad()
def evaluate(order, data, results):
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    path = PRIOR / f"{order}_ref.npz"
    assert e.c.sha(path) == REF[order]
    with np.load(path, allow_pickle=False) as saved:
        ref = {k:torch.from_numpy(saved[k]) for k in saved.files}
    stages = e.c.ORDERS[order]
    j = stages.index("qqp")
    model = e.diag.load(order, e.c.STACK, 42, j)
    assert model.active_adapters == stages[:j+1] and not model.training
    slots = {}
    for name, layer in model.encoder.named_modules():
        if name.endswith(".v_proj"):
            a = layer.adapters["qqp"]["A"].weight
            slots[name] = (a, a.detach().clone())
    assert len(slots) == model.encoder.config.num_hidden_layers == 16
    others = [(p, p._version) for p in model.parameters() if all(p is not a for a,_ in slots.values())]
    errors = {}
    for task, (_, labels) in data.items():
        assert len(labels) == 1000 and torch.equal(labels,ref[task+"_labels"])
        errors[task] = e.diag.check_logits(ref[task], e.predict(model,task,data))
    print(order, "full verified", errors, flush=True)
    for pct in KEEP_PCT:
        t = time.monotonic()
        with scale_v(slots,pct):
            predicted = {task:e.predict(model,task,data) for task in data}
        assert all(torch.equal(p,x) for p,x in slots.values())
        assert all(p._version == v for p,v in others)
        dst = OUT/f"{order}_v{pct:02d}.npz"
        e.diag.pack(dst, **predicted)
        row = dict(order=order,seed=42,keep_pct=pct,file=dst.name,sha256=e.c.sha(dst))
        for task,x in predicted.items():
            stats = e.diag.metrics(x,data[task][1],ref[task])
            row.update({task+"_"+k:v for k,v in stats.items()})
        row["seconds"] = time.monotonic()-t
        results.append(row)
        e.c.save_table(OUT/"metrics.csv",results)
        e.c.write(OUT/"progress.json",dict(completed=len(results),total=8,order=order,
                                          keep_pct=pct,utc=e.c.utc()))
        print(order, "V retained", pct, "saved",len(results),"/8",flush=True)
    for task in data:
        e.diag.check_logits(ref[task][:8], model(task, **data[task][0][0]).cpu())
    return dict(seconds=time.monotonic()-start, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                full_logit_error=errors, restored=True, slots=list(slots))


def main():
    if not __debug__ or shutil.disk_usage(e.ROOT).free < 8.1*2**30:
        raise RuntimeError("Need assertions and at least 8.1 GiB free")
    lock = (e.OUT/"pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=False)
    rows = []
    state = dict(started=e.c.utc(),status="running",seed=42,keep_pct=KEEP_PCT,
                 references=REF,orders={},script_sha=e.c.sha(Path(__file__)))
    e.c.write(OUT/"end.json",state)
    try:
        e.diag.formal.settings()
        e.diag.formal.run.seed_everything(42)
        prior = e.read(PRIOR/"end.json")
        assert prior["status"] == "complete" and prior["action"] == "dev"
        pins = e.verify()
        # V4 pilot changed only to load its own summarizer after the import collision.
        expected = prior["inputs"]
        expected["code"]["pilot.py"] = PILOT
        assert pins == expected
        state.update(inputs=pins,device=torch.cuda.get_device_name())
        tok = e.AutoTokenizer.from_pretrained(e.c.score.BASE,local_files_only=True)
        tok.pad_token, tok.padding_side = tok.eos_token, "right"
        manifest = e.read(e.OUT/"splits.json")
        data = {task:e.batches(e.dev_rows(manifest,task),tok) for task in e.SOURCES}
        for order in REF:
            state["orders"][order] = evaluate(order,data,rows)
        assert len(rows) == 8
        state.update(status="complete",finished=e.c.utc())
    except BaseException:
        state.update(status="failed",failed=e.c.utc(),error=traceback.format_exc())
        raise
    finally:
        state["completed"] = len(rows)
        e.c.write(OUT/"end.json",state)


if __name__ == "__main__":
    main()
