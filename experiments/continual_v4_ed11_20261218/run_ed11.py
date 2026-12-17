"""Two pre-QQP MNLI evaluations, using the archived E-C post-QQP baselines."""
from pathlib import Path
import sys
import fcntl
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parent/"continual_v4_ec_20261218"
sys.path.insert(0,str(PRIOR))
from run_ec import e,ec,torch,OUT as OLD

OUT=e.ROOT/"outputs"/HERE.name


@torch.no_grad()
def run(order,data,idx,pins,prev):
    start=time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    seq=e.c.ORDERS[order]
    j=seq.index("qqp")
    assert j=={"O1":1,"O2":4}[order] and seq[0]=="mnli"
    key=order,e.c.STACK,43
    ck=prev["inputs"]["checkpoints"][order+"_43"]
    assert e.diag.signature(*key,j)==ck["sha"]
    model=e.diag.load(*key,j-1)
    assert not model.training and model.active_adapters==seq[:j] and "qqp" not in model.active_adapters
    xs,y=data["mnli"]
    archive=OLD/f"C_{order}_43_mnli_100.npz"
    assert e.c.sha(archive)==pins[archive.name]
    with np.load(archive,allow_pickle=False) as z:
        assert np.array_equal(z["labels"],y.numpy())
        after=torch.from_numpy(z["logits"])
    before=e.predict(model,"mnli",data)
    assert before.shape==after.shape==(1000,3)
    replay=e.diag.check_logits(before[:8],model("mnli",**xs[0]).cpu())
    m=e.diag.metrics(after,y,before)
    b=e.diag.metrics(before,y,before)
    assert all(np.isfinite(v) for v in (*m.values(),*b.values()))
    f=OUT/f"{order}_43_before.npz"
    e.diag.pack(f,logits=before,labels=y,source_index=idx)
    row=dict(seed=43,order=order,stage_before=j,stage_after=j+1,
             before_pct=b["accuracy_pct"],before_nll=b["nll"],forgetting_pp=-m["delta_pp"],
             **m,file=f.name,sha256=e.c.sha(f))
    state=dict(before_adapters=list(model.active_adapters),checkpoint=ck,replay_error=replay,
               seconds=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    return row,state


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock=(e.OUT/"pilot.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pins={Path(p).name:h for h,p in (l.split() for l in (HERE/"prior.sha256").read_text().splitlines())}
    assert e.c.sha(OLD/"end.json")==pins["end.json"]
    prev=e.read(OLD/"end.json")
    assert prev["status"]=="complete" and e.c.sha(PRIOR/"run_ec.py")==prev["code"]
    assert e.c.sha(Path(ec.__file__))==prev["evaluator"]
    OUT.mkdir(exist_ok=False)
    rows=[]
    state=dict(started=e.c.utc(),status="running",prior=pins,runs={},
               code=e.c.sha(Path(__file__)),plan=e.c.sha(HERE/"PROTOCOL.md"))
    e.c.write(OUT/"end.json",state)
    try:
        e.diag.formal.settings()
        e.diag.formal.run.seed_everything(42)  # Fixed evaluation RNG, training seed is 43.
        assert e.verify()==prev["inputs"]
        state.update(splits=prev["inputs"]["splits"],device=torch.cuda.get_device_name())
        manifest=e.read(e.OUT/"splits.json")
        idx=np.array([r["source_index"] for r in manifest["tasks"]["mnli"]["dev"]])
        assert len(np.unique(idx))==len(idx)==1000
        tok=e.AutoTokenizer.from_pretrained(e.c.score.BASE,local_files_only=True)
        tok.pad_token,tok.padding_side=tok.eos_token,"right"
        data={"mnli":e.batches(e.dev_rows(manifest,"mnli"),tok)}
        for order in ("O1","O2"):
            row,state["runs"][order]=run(order,data,idx,pins,prev)
            rows.append(row)
            e.c.save_table(OUT/"metrics.csv",rows)
            e.c.write(OUT/"end.json",state)
            print(row,flush=True)
        assert len(rows)==2 and all(e.c.sha(OUT / r["file"])==r["sha256"] for r in rows)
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
