"""Run the frozen E-C evaluator independently of the archived E-B run."""
import fcntl
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "continual_v4_ebc_20261218"
sys.path.insert(0, str(PRIOR))
import run_ebc as ec
from run_ebc import e, vs, torch

OUT = e.ROOT / "outputs" / HERE.name


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock = (e.OUT / "pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = ec.OUT / "end.json"
    assert e.c.sha(old) == "facd282b167173fe5d3c9728ff174df4cd434f0b847965b7d2e49ecfaaf619e8"
    prior = e.read(old)
    assert prior["code"] == e.c.sha(Path(ec.__file__))
    assert prior["plan"] == e.c.sha(PRIOR / "PROTOCOL.md")
    ec.OUT = OUT
    OUT.mkdir(exist_ok=False)
    state = dict(started=e.c.utc(),status="running",runs={},code=e.c.sha(Path(__file__)),
                 plan=e.c.sha(HERE / "PROTOCOL.md"),evaluator=prior["code"],prior=e.c.sha(old))
    rows = []
    e.c.write(OUT / "end.json",state)
    try:
        e.diag.formal.settings()
        e.diag.formal.run.seed_everything(42)
        prev = e.read(vs.OUT / "end.json")
        assert prev["status"]=="complete" and prev["script_sha"]==e.c.sha(Path(vs.__file__))
        pins = e.verify()
        assert pins==prev["inputs"]==prior["inputs"]
        state.update(inputs=pins,device=torch.cuda.get_device_name(),references=vs.REF)
        tok=e.AutoTokenizer.from_pretrained(e.c.score.BASE,local_files_only=True)
        tok.pad_token,tok.padding_side=tok.eos_token,"right"
        data,hist=ec.get_data(tok,"C")
        assert not hist and set(data)=={"mnli","qqp"} and all(len(y)==1000 for _,y in data.values())
        print("Verified E-C checkpoints, dev examples and labels",e.c.utc(),flush=True)
        for seed in (43,44):
            for order in ("O1","O2"):
                k=f"C_{order}_{seed}"
                state["runs"][k]=ec.evaluate("C",order,seed,data,hist,rows)
                assert len(rows)==6*len(state["runs"])
                for r in rows[-6:]:
                    assert r["n"]==1000 and e.c.sha(OUT / r["file"])==r["sha256"]
                e.c.write(OUT / "end.json",state)
                print("Restored and verified",k,e.c.utc(),flush=True)
        expected={(s,o,t,p) for s in (43,44) for o in ("O1","O2") for t in data for p in ec.LEVELS}
        assert len(rows)==24 and {(r["seed"],r["order"],r["task"],r["keep_pct"]) for r in rows}==expected
        assert e.c.sha(old)==state["prior"]
        state.update(status="complete")
    except BaseException:
        state.update(status="failed",error=traceback.format_exc())
        raise
    finally:
        state.update(finished=e.c.utc(),task_rows=len(rows))
        e.c.write(OUT / "end.json",state)
        print(state["status"],len(rows),flush=True)


if __name__=="__main__":
    main()
