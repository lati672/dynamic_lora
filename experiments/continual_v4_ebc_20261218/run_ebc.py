"""E-B first, then E-C only if every precommitted comparison clears the stop rule."""
import sys
from pathlib import Path
import fcntl
import time
import traceback
import shutil

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"continual_v4_vscale_20261218"))
import run_vscale as vs
from run_vscale import e

OUT = e.ROOT/"outputs"/HERE.name
TASKS = ("sst2","siqa","winogrande")
LEVELS = (100,0,10)


def guard(row):
    return row["delta_pp"] < -0.5 or row["delta_nll"] >= 0.01


def get_data(tokenizer, phase):
    data, history = {}, {}
    if phase == "B":
        manifest = e.read(e.V1/"data_manifest.json")
        for task in TASKS:
            ds = e.load_from_disk(str(e.V1/"frozen_data"/task/"eval"))
            records = manifest["tasks"][task]["splits"]["eval"]["rows"]
            assert len(ds)==len(records)==(872 if task=="sst2" else 1000)
            for x,r in zip(ds,records):
                assert x["label"]==r["label"] and x["source_index"]==r["source_index"]
                assert e.digest(x["text"])==r["text_sha256"]
            data[task] = e.batches(ds,tokenizer)
            f = e.D/"D1"/"O2"/e.c.STACK/"42"/f"4_{task}_to_qqp"/"core.npz"
            record = e.read(f.with_suffix(".json"))
            assert e.c.sha(f)==record["sha"] and record["inputs"]==e.diag.signature("O2",e.c.STACK,42,4)
            with np.load(f,allow_pickle=False) as z:
                assert np.array_equal(z["old_idx"],np.array(ds["source_index"]))
                assert np.array_equal(z["old_y"],data[task][1].numpy())
                history[task] = {k:torch.from_numpy(z[k]) for k in ("old_full","old_before")}
    else:
        manifest = e.read(e.OUT/"splits.json")
        for task in ("mnli","qqp"):
            data[task] = e.batches(e.dev_rows(manifest,task),tokenizer)
            for order in vs.REF:
                p=vs.PRIOR/f"{order}_ref.npz"
                assert e.c.sha(p)==vs.REF[order]
                with np.load(p,allow_pickle=False) as z:
                    assert np.array_equal(z[task+"_labels"],data[task][1].numpy())
    return data, history


@torch.no_grad()
def evaluate(phase,order,seed,data,history,rows):
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    stages = e.c.ORDERS[order]
    j = stages.index("qqp")
    model = e.diag.load(order,e.c.STACK,seed,j)
    assert model.active_adapters==stages[:j+1] and not model.training
    slots = {}
    for name,layer in model.encoder.named_modules():
        if name.endswith(".v_proj"):
            a = layer.adapters["qqp"]["A"].weight
            slots[name]=(a,a.detach().clone())
    assert len(slots)==model.encoder.config.num_hidden_layers==16
    others = [(p,p._version) for p in model.parameters() if all(p is not a for a,_ in slots.values())]
    full, errors = {}, {}
    for pct in LEVELS:
        for task,(_,y) in data.items():
            t=time.monotonic()
            if pct==100:
                full[task]=x=e.predict(model,task,data)
                if phase=="B":
                    errors[task]=e.diag.check_logits(history[task]["old_full"],x)
            else:
                with vs.scale_v(slots,pct):
                    x=e.predict(model,task,data)
                assert all(torch.equal(a,o) for a,o in slots.values())
            assert all(p._version==v for p,v in others)
            m=e.diag.metrics(x,y,full[task])
            assert all(np.isfinite(v) for v in m.values())
            dst=OUT/f"{phase}_{order}_{seed}_{task}_{pct}.npz"
            extra={"before":history[task]["old_before"]} if pct==100 and phase=="B" else {}
            e.diag.pack(dst,logits=x,labels=y,**extra)
            r=dict(phase=phase,order=order,seed=seed,task=task,keep_pct=pct,
                   **m,file=dst.name,sha256=e.c.sha(dst),seconds=time.monotonic()-t)
            rows.append(r)
            e.c.save_table(OUT/"metrics.csv",rows)
            e.c.write(OUT/"progress.json",dict(phase=phase,order=order,seed=seed,task=task,
                keep_pct=pct,task_rows=len(rows),utc=e.c.utc()))
            print("saved",len(rows),phase,order,seed,task,pct,flush=True)
    for task in data:
        e.diag.check_logits(full[task][:8],model(task,**data[task][0][0]).cpu())
    return dict(seconds=time.monotonic()-t0,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                baseline_error=errors,restored=True,v_slots=len(slots))


def main():
    if not __debug__ or shutil.disk_usage(e.ROOT).free < 8.1*2**30:
        raise RuntimeError("Check assertions or disk reserve")
    lock=(e.OUT/"pilot.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    OUT.mkdir(exist_ok=False)
    rows=[]
    state=dict(status="running",started=e.c.utc(),runs={},phase_c="pending",
               code=e.c.sha(Path(__file__)),plan=e.c.sha(HERE/"PROTOCOL.md"))
    e.c.write(OUT/"end.json",state)
    try:
        e.diag.formal.settings()
        e.diag.formal.run.seed_everything(42)
        prev=e.read(vs.OUT/"end.json")
        assert prev["status"]=="complete" and prev["script_sha"]==e.c.sha(Path(vs.__file__))
        pins=e.verify()
        assert pins==prev["inputs"]
        state.update(inputs=pins,device=torch.cuda.get_device_name())
        tok=e.AutoTokenizer.from_pretrained(e.c.score.BASE,local_files_only=True)
        tok.pad_token,tok.padding_side=tok.eos_token,"right"
        data,hist=get_data(tok,"B")
        state["runs"]["B_O2_42"]=evaluate("B","O2",42,data,hist,rows)
        assert len(rows)==9 and {(r["task"],r["keep_pct"]) for r in rows}=={
            (task,pct) for task in TASKS for pct in LEVELS}
        assert all(e.c.sha(OUT/r["file"])==r["sha256"] for r in rows)
        flagged=[r for r in rows if r["keep_pct"]!=100 and guard(r)]
        gate=dict(utc=e.c.utc(),completed_b=9,proceed=not flagged,flagged=flagged)
        e.c.write(OUT/"gate.json",gate)
        state["phase_c"]="skipped_by_gate" if flagged else "running"
        e.c.write(OUT/"end.json",state)
        print("B complete. C:",state["phase_c"],flush=True)
        if not flagged:
            data,hist=get_data(tok,"C")
            for seed in (43,44):
                for order in ("O1","O2"):
                    state["runs"][f"C_{order}_{seed}"]=evaluate("C",order,seed,data,hist,rows)
                    e.c.write(OUT/"end.json",state)
            assert len(rows)==33
            state["phase_c"]="complete"
        state.update(status="complete",finished=e.c.utc())
    except BaseException:
        state.update(status="failed",failed=e.c.utc(),error=traceback.format_exc())
        raise
    finally:
        state.update(task_rows=len(rows))
        e.c.write(OUT/"end.json",state)


if __name__=="__main__":
    main()
