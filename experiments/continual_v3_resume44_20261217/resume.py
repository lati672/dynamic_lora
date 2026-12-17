"""Resume frozen experiment D after the audited O1/43 SIQA-to-MNLI discrepancy."""
import fcntl
import gc
import json
import os
import shutil
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"continual_v3_20261217"))
import common as c
import diagnose as d
import overnight as q
import report
from common import read, write, sha, utc

SOURCE = c.OUT
DEST = c.ROOT/"outputs"/HERE.name
EVIDENCE = c.ROOT/"outputs/diagnose_mnli_20261217"
CELL = ("O1","stacked_no_orth",43,3,"mnli")
PREFIX = 43
PINS = {
    SOURCE/"inputs.json":"2b3c5b0e8bcc5dfe58154ce58c53ca5ae6522d9d2a61db56e242e68e9daab065",
    SOURCE/"plan.json":"d94c4d25831f15a100e4bae907d9a9b2dca1290e7e0c1cde79e66255c5b2d8d9",
    SOURCE/"progress.json":"ea3c9ae9f6c5ee1111135a4c10dbb1864cf2ae7ecd8ff885cd339e9cb427df5f",
    EVIDENCE/"isolation.json":"903f86fbbd2ee40fc322509be42f4e0090d02662d50e37ecad24f4809600a170",
    EVIDENCE/"crosscheck.npz":"5136f46faa366ed80cfb30f53d16db9b4b7cdc9333bd90824ee065289032f689",
}
# Redirect only result locations. Leave the source directory and its signed code intact.
c.OUT = d.OUT = q.OUT = report.OUT = DEST

class ReplayInputs(d.Inputs):
    def __init__(self):
        super().__init__()
        iso=read(EVIDENCE/"isolation.json")
        order,b,seed,j,task=CELL
        assert tuple(iso["key"])==CELL and iso["controlled_flip_passed"]
        assert sha(c.ck_path(order,b,seed,j)/"model.pt")==iso["checkpoint"]
        history=read(c.branch_dir(order,b,seed)/"evaluation_resources.json")
        assert [r for r in history if (r["after_task"],r["eval_task"])==("siqa",task)]==[iso["ref"]]
        assert iso["ref"]["accuracy"]==0.794 and iso["ref"]["examples"]==1000
        with np.load(EVIDENCE/"crosscheck.npz",allow_pickle=False) as z:
            self.reference=torch.from_numpy(z["canonical"])
            assert torch.equal(self.reference,torch.from_numpy(z["prefix"]))
            assert torch.equal(self.y[task],torch.from_numpy(z["labels"]))
            assert np.array_equal(self.index[task],z["source_index"])
            other=torch.from_numpy(z["serial"])
        torch.testing.assert_close(self.reference,other,rtol=1e-4,atol=1e-4)
        assert (self.reference.argmax(1)!=other.argmax(1)).nonzero().flatten().tolist()==[931]
        assert int(self.index[task][931])==5900
        assert [int((x.argmax(1)==self.y[task]).sum()) for x in (self.reference,other)]==[795,794]
        self.expected_nll=iso["canonical"]["nll"]
        self.history=iso["ref"]
        self.logged=False

    def confirm(self,order,b,seed,j,task,logits):
        if (order,b,seed,j,task)!=CELL:
            return super().confirm(order,b,seed,j,task,logits)
        assert logits.dtype==self.reference.dtype and torch.equal(logits,self.reference), "Audited logits changed"
        actual=d.metrics(logits,self.y[task],logits)
        assert actual["n"]==1000 and actual["accuracy_pct"]==79.5
        assert abs(actual["nll"]-self.expected_nll)<1e-10 and abs(actual["nll"]-self.history["loss"])<1e-6
        if not self.logged:
            audit=dict(utc=utc(),cell=CELL,original=self.history,reloaded=actual,
                       identical_logits=True,source_index=5900,evidence_sha=PINS[EVIDENCE/"crosscheck.npz"])
            write(DEST/"audited_cell.json",audit)
            print("ACCEPTED EXACT REPLAY",json.dumps(audit),flush=True)
            self.logged=True
        return actual["accuracy_pct"]

def restore_inputs(jobs):
    for p,h in PINS.items():
        assert sha(p)==h,p
    old=read(SOURCE/"progress.json")
    assert old["state"]=="failed" and old["done"]==PREFIX and old["seconds"]==3079
    assert tuple(old["job"][2])==CELL and old["job"]==list_json(jobs[PREFIX])
    plan=read(SOURCE/"plan.json")
    assert plan["jobs"]==list_json(jobs) and plan["core_jobs"]==326
    assert plan["target_h"]*3600==q.TARGET and plan["limit_h"]*3600==q.LIMIT
    events=[json.loads(line) for line in (SOURCE/"events.jsonl").read_text().splitlines()]
    assert [r["job"] for r in events if r["state"]=="saved"]==plan["jobs"][:PREFIX]
    manifest=dict(parent=str(SOURCE),prefix=PREFIX,previous_seconds=old["seconds"],
                  input_pins={str(p):h for p,h in PINS.items()},resume_code=sha(Path(__file__)),
                  allowed_cell=CELL,job_count=len(jobs))
    if (DEST/"resume.json").exists():
        assert read(DEST/"resume.json")==list_json(manifest)
    else:
        # Copy only prior validated results, not the isolated diagnostic event or failed clock.
        for name in ["D1","D2","baseline"]:
            src=SOURCE/name
            assert not any(p.is_symlink() for p in src.rglob("*"))
            shutil.copytree(src,DEST/name,dirs_exist_ok=True)
        for name in ("inputs.json","plan.json"):
            shutil.copy2(SOURCE/name,DEST/name)
        assert not (d.location(CELL)/"core.json").exists()
        assert not (DEST/"baseline/O1/stacked_no_orth/43/3_mnli.npz").exists()
        write(DEST/"resume.json",manifest)
    assert sha(DEST/"inputs.json")==PINS[SOURCE/"inputs.json"]
    assert sha(DEST/"plan.json")==PINS[SOURCE/"plan.json"]

def list_json(obj):
    return json.loads(json.dumps(obj))

class Continuation(q.Queue):
    def __init__(self):
        super().__init__()
        self.before+=3079.0
        self.n=PREFIX
        self.phase="audit_prefix"

    def run(self):
        self.status("checking")
        if self.elapsed()>=q.LIMIT-180:
            raise q.BudgetStop("remaining budget exhausted")
        signal.signal(signal.SIGTERM,q.alarm)
        signal.signal(signal.SIGALRM,q.alarm)
        signal.alarm(max(1,int(q.LIMIT-self.elapsed())))
        jobs=list(q.plan(16))
        self.total=len(jobs)
        assert self.total==len(set(jobs))==946
        restore_inputs(jobs)
        docs,fp=c.verify()
        for order in c.ORDERS:
            for branch in c.BRANCHES+([c.ORTH] if order=="O1" else []):
                for seed in c.SEEDS:
                    for j in range(6):
                        c.checkpoint(order,branch,seed,j)
        data=ReplayInputs()
        for phase,kind,key,tag,group,draw in jobs[:PREFIX]:
            if kind=="pair":
                rec=d.read_item(key,tag)
                assert rec["group"]==group and rec["draw"]==draw and rec["tag"]==tag
                assert len(rec.pop("geometry"))==128 and len(rec["modes"])==7
                self.records.append(rec)
            else:
                order,b,seed,j=key
                p=DEST/"D2"/order/"per_document_nll"/f"{b}_{seed}_{c.ORDERS[order][j]}.json"
                assert p.is_file() and sha(p)==sha(SOURCE/p.relative_to(DEST))
                self.ppls.append(c.ppl(*key,docs,fp,regress=phase=="D2_regression"))
        assert len(self.records)==33 and len(self.ppls)==10
        self.summary()
        coverage=read(DEST/"summary/coverage.json")
        expected=read(SOURCE/"summary/coverage.json")
        assert all(coverage[k]==v for k,v in expected.items() if k!="utc")
        write(DEST/"prefix_verified.json",dict(utc=utc(),verified=PREFIX,coverage=coverage,next_job=jobs[PREFIX]))
        print("PREFIX VERIFIED: 33 D1 + 10 D2, starting item 44",flush=True)
        for idx in range(PREFIX,len(jobs)):
            job=jobs[idx]
            phase,kind,key,tag,group,draw=job
            prev_phase=self.phase
            if prev_phase!=phase and idx>PREFIX:
                self.summary()
            self.job,self.phase=job,phase
            elapsed=self.elapsed()
            if elapsed>=q.LIMIT-180:
                raise q.BudgetStop("reserve for final report")
            if idx>=self.goal and elapsed>=q.TARGET and (phase!=prev_phase or
                    kind=="ppl" or (key[2]==42 and (key[:2]==q.STACKS[0] or key in q.CONTROL))):
                raise q.BudgetStop("target reached")
            c.budget_disk()
            self.status("running",item=idx+1)
            start=time.monotonic()
            if kind=="ppl":
                self.ppls.append(c.ppl(*key,docs,fp))
            else:
                rec=d.evaluate_pair(data,key,tag,group,draw)
                saved=d.read_item(key,tag)
                assert saved["sha"]==rec["sha"] and saved["group"]==group and saved["draw"]==draw
                if idx==PREFIX:
                    assert (DEST/"audited_cell.json").is_file()
                    assert len(saved["geometry"])==128 and len(saved["modes"])==7
                    assert saved["modes"]["full"]["old"]["accuracy_pct"]==79.5
                    assert saved["modes"]["off"]["old"]["changed"]==0
                saved.pop("geometry",None)
                self.records.append(saved)
            self.n=idx+1
            spent=time.monotonic()-start
            self.times.setdefault(phase,[]).append(spent)
            if self.n%12==0 or self.n in (44,45,self.goal):
                self.summary()
            self.status("saved",last_seconds=round(spent,2))
            if self.n%10==0:
                gc.collect()
                torch.cuda.empty_cache()
        self.finish("complete","all planned checks complete")

if __name__=="__main__":
    assert __debug__
    # Use the existing single-writer lock, failure handler and final reporting.
    q.Queue=Continuation
    q.main()
