"""O2 WinoGrande. Two seeds, two permutations, three V levels. Forward passes only."""
from contextlib import nullcontext
import fcntl
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
PREV = HERE.parent / "continual_v4_eb2_20261218"
sys.path.insert(0, str(PREV))
from run_eb2 import e, vs, TASK, LEVELS, swap, OLD, RAW
OUT = RAW / HERE.name


def inputs(state):
    prior = RAW / PREV.name
    for line in (HERE/"prior.sha256").read_text().splitlines():
        digest, name = line.split()
        assert e.c.sha(RAW/name) == digest
    p = e.read(prior/"end.json")
    assert p["status"] == "complete" and e.c.sha(PREV/"run_eb2.py") == p["code"]
    assert e.c.sha(OLD/"end.json") == p["prior_hashes"]["end.json"]
    assert e.c.sha(Path(vs.__file__)) == e.read(vs.OUT/"end.json")["script_sha"]
    assert e.verify() == e.read(OLD/"end.json")["inputs"]
    tok = e.AutoTokenizer.from_pretrained(e.c.score.BASE, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    orig = e.load_from_disk(str(e.V1/"frozen_data"/TASK/"eval"))
    pairs = e.read(prior/"pairs.json")
    state["pairs_sha"] = e.c.sha(prior/"pairs.json")
    assert len(orig) == len(pairs) == 1000
    rev = []
    for row,r in zip(orig,pairs):
        assert row["source_index"] == r["source_index"] and row["label"] == r["old_label"]
        text = swap(row["text"])
        assert e.digest(text) == r["new_sha"] and e.digest(row["text"]) == r["old_sha"]
        assert swap(text) == row["text"] and r["old_len"] == r["new_len"] <= 256
        rev.append(dict(row,text=text,label=1-row["label"]))
    a,b = e.batches(orig,tok), e.batches(rev,tok)
    idx = np.asarray(orig["source_index"])
    assert np.array_equal(a[1].numpy(),np.asarray(orig["label"])) and torch.equal(a[1],1-b[1])
    for batches in (a,b):
        lens = torch.cat([batch["attention_mask"].sum(1).cpu() for batch in batches[0]])
        assert lens.tolist() == [r["old_len"] for r in pairs]
    return {"original":{TASK:a}, "swapped":{TASK:b}},idx


@torch.no_grad()
def evaluate(seed, data, idx, rows):
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    key = ("O2",e.c.STACK,seed,4)
    ref = e.D/"D1"/"O2"/e.c.STACK/str(seed)/"4_winogrande_to_qqp"/"core.npz"
    meta = e.read(ref.with_suffix(".json"))
    assert e.c.sha(ref)==meta["sha"] and e.diag.signature(*key)==meta["inputs"]
    with np.load(ref,allow_pickle=False) as z:
        assert np.array_equal(z["old_idx"],idx)
        assert np.array_equal(z["old_y"],data["original"][TASK][1].numpy())
        history = torch.from_numpy(z["old_full"])
    model = e.diag.load(*key)
    assert not model.training and model.active_adapters == e.c.ORDERS["O2"][:5]
    slots = {}
    for name,layer in model.encoder.named_modules():
        if name.endswith(".v_proj"):
            a = layer.adapters["qqp"]["A"].weight
            slots[name] = (a,a.detach().clone())
    assert len(slots)==model.encoder.config.num_hidden_layers==16
    others = [(p,p._version) for p in model.parameters() if all(p is not a for a,_ in slots.values())]
    full = {}
    for pct in LEVELS:
        for order,d in data.items():
            t = time.monotonic()
            y = d[TASK][1]
            with nullcontext() if pct==100 else vs.scale_v(slots,pct):
                x = e.predict(model,TASK,d)
            assert all(torch.equal(a,b) for a,b in slots.values())
            assert all(p._version==v for p,v in others)
            if pct==100:
                full[order]=x
                if order=="original":
                    err=e.diag.check_logits(history,x)
            m=e.diag.metrics(x,y,full[order])
            assert x.shape==(1000,2) and all(np.isfinite(v) for v in m.values())
            file=OUT/f"O2_{seed}_{order}_{pct}.npz"
            e.diag.pack(file,logits=x,labels=y,source_index=idx)
            rows.append(dict(seed=seed,order=order,keep_pct=pct,**m,file=file.name,
                             sha256=e.c.sha(file),seconds=time.monotonic()-t))
            e.c.save_table(OUT/"metrics.csv",rows)
            print(len(rows),seed,order,pct,m["accuracy_pct"],m["delta_pp"],m["delta_nll"])
    replay = {o:e.diag.check_logits(full[o][:8],model(TASK,**d[TASK][0][0]).cpu())
              for o,d in data.items()}
    return dict(seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                historical_error=err,replay_error=replay,restored=True,checkpoint=meta["inputs"])


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock = (e.OUT/"pilot.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=False)
    state = dict(status="running",started=e.c.utc(),code=e.c.sha(Path(__file__)),
                 protocol=e.c.sha(HERE/"PROTOCOL.md"),runs={})
    rows = []
    e.c.write(OUT/"end.json",state)
    try:
        e.diag.formal.settings()
        e.diag.formal.run.seed_everything(42)
        data,idx = inputs(state)
        state["device"]=torch.cuda.get_device_name()
        print("Paired inputs verified",state["pairs_sha"])
        for seed in (43,44):
            state["runs"][str(seed)]=evaluate(seed,data,idx,rows)
            e.c.write(OUT/"end.json",state)
        assert len(rows)==12 and all(e.c.sha(OUT / r["file"])==r["sha256"] for r in rows)
        state.update(status="complete")
    except BaseException:
        state.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        state.update(finished=e.c.utc(),task_rows=len(rows))
        e.c.write(OUT/"end.json",state)
        print(state["status"],len(rows))


if __name__=="__main__":
    main()
