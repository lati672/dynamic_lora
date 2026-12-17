"""E-D1, seed 43. Intervene on V updates only, compare against norm-matched controls."""
import math
import re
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
def norm2(a,b,scale):
    # Squared Frobenius norm of the effective low-rank update.
    return float((b.double() @ a.double()).square().sum()) * (scale**2)


@torch.no_grad()
def evaluate(order,data,pins,rows):
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    seq=e.c.ORDERS[order]
    model=e.diag.load(order,e.c.STACK,43,seq.index("qqp"))
    assert not model.training and model.active_adapters==seq[:seq.index("qqp")+1]
    slots={}
    layers=[]
    for name,module in model.encoder.named_modules():
        if not name.endswith(".v_proj"):
            continue
        i=int(re.search(r"(?:^|\.)layers\.(\d+)\.",name).group(1))
        assert i not in slots and module.active==model.active_adapters and module.active_weights is None
        a,b=[module.adapters["qqp"][k].weight for k in ("A","B")]
        scale=float(module.scale)
        energy=norm2(a,b,scale)
        gram=float(((a.double()@a.double().T)*(b.double().T@b.double())).sum())*scale**2
        assert energy>0 and math.isclose(energy,gram,rel_tol=1e-9)
        slots[i]=(a,a.clone(),b,scale,energy)
        layers.append(dict(index=i,path=name,scale=scale,norm_sq=energy))
    assert sorted(slots)==list(range(16)) and model.encoder.config.num_hidden_layers==16
    other=[(p,p._version) for p in model.parameters() if all(p is not s[0] for s in slots.values())]
    total=math.fsum(s[-1] for s in slots.values())
    errors=[]
    full={}
    for task,(xs,y) in data.items():
        src=OLD/f"C_{order}_43_{task}_100.npz"
        assert e.c.sha(src)==pins[src.name]
        with np.load(src,allow_pickle=False) as z:
            assert np.array_equal(z["labels"],y.numpy())
            full[task]=torch.from_numpy(z["logits"])
        errors.append(e.diag.check_logits(full[task][:8],model(task,**xs[0]).cpu()))
    e.c.write(OUT/f"{order}_layers.json",sorted(layers,key=lambda x:x["index"]))
    for block in range(4):
        ids=range(4*block,4*block+4)
        target=math.sqrt(math.fsum(slots[i][-1] for i in ids))
        gamma=1-target/math.sqrt(total)
        assert 0<gamma<1
        for mode in ("block","uniform"):
            try:
                for i,(a,orig,b,scale,w) in slots.items():
                    if mode=="uniform":
                        a.copy_(orig*gamma)
                    elif i in ids:
                        a.zero_()
                removed=math.sqrt(math.fsum(norm2(orig.double()-a.double(),b,scale)
                                             for a,orig,b,scale,w in slots.values()))
                assert math.isclose(removed,target,rel_tol=1e-6)
                for task,(_,y) in data.items():
                    t=time.monotonic()
                    x=e.predict(model,task,data)
                    m=e.diag.metrics(x,y,full[task])
                    assert m["n"]==1000 and all(np.isfinite(v) for v in m.values())
                    dst=OUT/f"{order}_43_L{block+1}_{mode}_{task}.npz"
                    e.diag.pack(dst,logits=x,labels=y)
                    rows.append(dict(seed=43,order=order,block=block+1,mode=mode,task=task,
                                     gamma=gamma,target=target,removed=removed,**m,file=dst.name,
                                     sha256=e.c.sha(dst),seconds=time.monotonic()-t))
                    e.c.save_table(OUT/"metrics.csv",rows)
                    print("saved",len(rows),order,block+1,mode,task,m["delta_pp"],flush=True)
            finally:
                for a,orig,b,scale,w in slots.values():
                    a.copy_(orig)
            assert all(torch.equal(s[0],s[1]) for s in slots.values())
            assert all(p._version==v for p,v in other)
            for task,(xs,y) in data.items():
                errors.append(e.diag.check_logits(full[task][:8],model(task,**xs[0]).cpu()))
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
        for o in ("O1","O2"):
            state["runs"][o]=evaluate(o,data,pins,rows)
            e.c.write(OUT/"end.json",state)
        expected={(o,i,m,t) for o in ("O1","O2") for i in range(1,5) for m in ("block","uniform") for t in data}
        assert len(rows)==32 and {(r["order"],r["block"],r["mode"],r["task"]) for r in rows}==expected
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
