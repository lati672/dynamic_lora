"""Frozen WinoGrande option swap. No path to E-C."""
import fcntl
import sys
import time
import traceback
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "continual_v4_ebc_20261218"
sys.path.insert(0, str(PREV))
from run_ebc import e, vs, LEVELS

RAW = e.ROOT / "outputs"
OUT = RAW / HERE.name
OLD = RAW / PREV.name
TASK = "winogrande"


def swap(text):
    header, opts = text.split("\nOption 1: ")
    a, tail = opts.split("\nOption 2: ")
    suffix = "\nChoose the correct option."
    assert header.startswith("Sentence: ") and tail.endswith(suffix)
    b = tail[:-len(suffix)]
    assert a and b and a != b
    return f"{header}\nOption 1: {b}\nOption 2: {a}{suffix}"


def prepare(tok, state):
    ds = e.load_from_disk(str(e.V1/"frozen_data"/TASK/"eval"))
    records = e.read(e.V1/"data_manifest.json")["tasks"][TASK]["splits"]["eval"]["rows"]
    assert len(ds) == len(records) == 1000
    swapped, manifest = [], []
    for x, r in zip(ds, records):
        text = x["text"]
        assert x["source_index"] == r["source_index"] and x["label"] == r["label"] in (0, 1)
        assert e.digest(text) == r["text_sha256"]
        new = swap(text)
        assert swap(new) == text
        swapped.append(dict(x, text=new, label=1-x["label"]))
        manifest.append(dict(source_index=x["source_index"], old_label=x["label"],
                             old_sha=r["text_sha256"], new_sha=e.digest(new)))
    lengths = [tok(list(d), truncation=False, padding=False, return_length=True)["length"]
               for d in (ds["text"], [x["text"] for x in swapped])]
    for r, a, b in zip(manifest, *lengths):
        r.update(old_len=int(a), new_len=int(b))
    state["max_lengths"] = [int(max(ls)) for ls in lengths]
    assert max(state["max_lengths"]) <= 256
    idx = np.asarray(ds["source_index"])
    assert len(np.unique(idx)) == 1000
    e.c.write(OUT/"pairs.json", manifest)
    data = {TASK: e.batches(swapped, tok)}
    y = data[TASK][1].numpy()
    assert np.array_equal(y, 1-np.asarray(ds["label"]))
    ref = e.D/"D1"/"O2"/e.c.STACK/"42"/"4_winogrande_to_qqp"/"core.npz"
    assert e.c.sha(ref) == e.read(ref.with_suffix(".json"))["sha"]
    with np.load(ref, allow_pickle=False) as z:
        assert np.array_equal(z["old_idx"], idx) and np.array_equal(z["old_y"], 1-y)
        baseline = z["old_full"]
    for p in LEVELS:
        f = OLD/f"B_O2_42_winogrande_{p}.npz"
        assert e.c.sha(f) == state["prior_hashes"][f.name]
        with np.load(f, allow_pickle=False) as z:
            assert np.array_equal(z["labels"], 1-y)
            if p == 100:
                assert np.array_equal(z["logits"], baseline)
    return data, idx


@torch.no_grad()
def run(state, rows):
    e.diag.formal.settings()
    e.diag.formal.run.seed_everything(42)
    prev = e.read(OLD/"end.json")
    assert e.c.sha(OLD/"end.json") == state["prior_hashes"]["end.json"]
    assert prev["status"] == "complete" and prev["code"] == e.c.sha(PREV/"run_ebc.py")
    assert e.c.sha(Path(vs.__file__)) == e.read(vs.OUT/"end.json")["script_sha"]
    assert e.verify() == prev["inputs"]
    tok = e.AutoTokenizer.from_pretrained(e.c.score.BASE, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    data, idx = prepare(tok, state)
    y = data[TASK][1]
    print("Verified inputs, paired labels and token lengths", state["max_lengths"])
    torch.cuda.reset_peak_memory_stats()
    seq = e.c.ORDERS["O2"]
    assert seq.index("qqp") == 4
    model = e.diag.load("O2", e.c.STACK, 42, 4)
    assert not model.training and model.active_adapters == seq[:5]
    slots = {}
    for name, layer in model.encoder.named_modules():
        if name.endswith(".v_proj"):
            a = layer.adapters["qqp"]["A"].weight
            slots[name] = (a, a.detach().clone())
    assert len(slots) == model.encoder.config.num_hidden_layers == 16
    others = [(p,p._version) for p in model.parameters() if all(p is not a for a,_ in slots.values())]
    for pct in LEVELS:
        t = time.monotonic()
        with nullcontext() if pct == 100 else vs.scale_v(slots, pct):
            x = e.predict(model, TASK, data)
        assert all(torch.equal(a, orig) for a, orig in slots.values())
        assert all(p._version == v for p,v in others)
        if pct == 100:
            full = x
        metrics = e.diag.metrics(x, y, full)
        assert x.shape == (1000,2) and all(np.isfinite(v) for v in metrics.values())
        path = OUT/f"B2_O2_42_winogrande_{pct}.npz"
        e.diag.pack(path, logits=x, labels=y, source_index=idx)
        rows.append(dict(keep_pct=pct, **metrics, file=path.name, sha256=e.c.sha(path),
                         seconds=time.monotonic()-t))
        e.c.save_table(OUT/"metrics.csv",rows)
        print("Saved", pct, metrics)
    err = e.diag.check_logits(full[:8], model(TASK, **data[TASK][0][0]).cpu())
    state.update(restored=True, replay_error=err, device=torch.cuda.get_device_name(),
                 peak_gib=torch.cuda.max_memory_allocated()/2**30)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock = (e.OUT/"pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=False)
    pins = {Path(f).name:h for h,f in (line.split() for line in (HERE/"prior.sha256").read_text().splitlines())}
    rows = []
    state = dict(started=e.c.utc(), status="running", code=e.c.sha(Path(__file__)),
                 protocol=e.c.sha(HERE/"PROTOCOL.md"), prior_hashes=pins)
    e.c.write(OUT/"end.json",state)
    try:
        run(state, rows)
        assert len(rows) == 3 and all(e.c.sha(OUT/r["file"]) == r["sha256"] for r in rows)
        state.update(status="complete")
    except BaseException:
        state.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        state.update(finished=e.c.utc(), task_rows=len(rows))
        e.c.write(OUT/"end.json", state)
        print(state["status"], len(rows))
