"""Two additional V retention levels. Reuse the exact E-C development baselines."""
import fcntl
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent/"continual_v4_ec_20261218"
sys.path.insert(0,str(PRIOR))
from run_ec import e, ec, vs, torch, OUT as OLD

OUT = e.ROOT/"outputs"/HERE.name
LEVELS = (25,50)


@torch.no_grad()
def evaluate(order,seed,data,pins,rows):
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    stages=e.c.ORDERS[order]
    j=stages.index("qqp")
    model=e.diag.load(order,e.c.STACK,seed,j)
    assert not model.training and model.active_adapters==stages[:j+1]
    slots={}
    for name,layer in model.encoder.named_modules():
        if name.endswith(".v_proj"):
            a=layer.adapters["qqp"]["A"].weight
            slots[name]=(a,a.detach().clone())
    assert len(slots)==model.encoder.config.num_hidden_layers==16
    others=[(p,p._version) for p in model.parameters() if all(p is not a for a,_ in slots.values())]
    errors=[]
    for task,(xs,y) in data.items():
        src=OLD/f"C_{order}_{seed}_{task}_100.npz"
        assert e.c.sha(src)==pins[src.name]
        with np.load(src,allow_pickle=False) as z:
            assert np.array_equal(z["labels"],y.numpy())
            full=torch.from_numpy(z["logits"])
        errors.append(e.diag.check_logits(full[:8],model(task,**xs[0]).cpu()))
        for pct in LEVELS:
            t=time.monotonic()
            with vs.scale_v(slots,pct):
                x=e.predict(model,task,data)
            assert all(torch.equal(a,b) for a,b in slots.values())
            assert all(p._version==v for p,v in others)
            errors.append(e.diag.check_logits(full[:8],model(task,**xs[0]).cpu()))
            m=e.diag.metrics(x,y,full)
            assert m["n"]==1000 and all(np.isfinite(v) for v in m.values())
            dst=OUT/f"C_{order}_{seed}_{task}_{pct}.npz"
            e.diag.pack(dst,logits=x,labels=y)
            rows.append(dict(phase="C",order=order,seed=seed,task=task,keep_pct=pct,
                             **m,file=dst.name,sha256=e.c.sha(dst),seconds=time.monotonic()-t))
            e.c.save_table(OUT/"metrics.csv",rows)
            print("saved",len(rows),seed,order,task,pct,m["accuracy_pct"],m["delta_pp"],flush=True)
    return dict(seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                restored=True,v_slots=len(slots),max_error=max(errors),checks=len(errors))


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock=(e.OUT/"pilot.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pins={Path(path).name:h for h,path in (line.split() for line in (HERE/"prior.sha256").read_text().splitlines())}
    assert e.c.sha(OLD/"end.json")==pins["end.json"]
    prev=e.read(OLD/"end.json")
    assert prev["status"]=="complete" and e.c.sha(PRIOR/"run_ec.py")==prev["code"]
    assert prev["evaluator"]==e.c.sha(Path(ec.__file__))
    assert e.c.sha(Path(vs.__file__))==e.read(vs.OUT/"end.json")["script_sha"]
    OUT.mkdir(exist_ok=False)
    state=dict(status="running",started=e.c.utc(),runs={},prior=pins,
               code=e.c.sha(Path(__file__)),plan=e.c.sha(HERE/"PROTOCOL.md"))
    rows=[]
    e.c.write(OUT/"end.json",state)
    try:
        e.diag.formal.settings()
        e.diag.formal.run.seed_everything(42)
        assert e.verify()==prev["inputs"]
        state.update(device=torch.cuda.get_device_name(),splits=prev["inputs"]["splits"])
        tok=e.AutoTokenizer.from_pretrained(e.c.score.BASE,local_files_only=True)
        tok.pad_token,tok.padding_side=tok.eos_token,"right"
        data,hist=ec.get_data(tok,"C")
        assert not hist and set(data)=={"mnli","qqp"}
        print("Verified checkpoints and E-C dev data",flush=True)
        for s in (43,44):
            for o in ("O1","O2"):
                state["runs"][f"{o}_{s}"]=evaluate(o,s,data,pins,rows)
                e.c.write(OUT/"end.json",state)
        expected={(s,o,t,p) for s in (43,44) for o in ("O1","O2") for t in data for p in LEVELS}
        assert len(rows)==16 and {(r["seed"],r["order"],r["task"],r["keep_pct"]) for r in rows}==expected
        assert all(e.c.sha(OUT / r["file"])==r["sha256"] for r in rows)
        state.update(status="complete")
    except BaseException:
        state.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        state.update(finished=e.c.utc(),task_rows=len(rows))
        e.c.write(OUT/"end.json",state)
        print(state["status"],len(rows),flush=True)


if __name__=="__main__":
    main()
