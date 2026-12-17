"""Budgeted, resumable D1/D2 queue. Only one process may write a run."""
import fcntl
import gc
import json
import os
import shutil
import signal
import time
import traceback
from common import (OUT, HERE, ORDERS, SEEDS, BRANCHES, STACK, ORTH, torch, verify, checkpoint,
                    utc, write, read, ppl, budget_disk, sha, save_table)
from diagnose import Inputs, smoke, evaluate_pair, location, read_item
from report import summarize

TARGET = 10.25*3600
LIMIT = 11.5*3600
STACKS = [("O1",STACK),("O2",STACK),("O1",ORTH)]
PRIMARY = [(o,b,s,ORDERS[o].index("qqp"),"mnli") for s in SEEDS for o,b in STACKS]
CONTROL = [("O2",STACK,s,1,"mnli") for s in SEEDS]
LATE = [(o,b,s,5,"mnli") for s in SEEDS for o,b in STACKS]

def core_jobs():
    leading = PRIMARY+CONTROL
    yield from leading
    for j in range(1,6):
        for i in range(j):
            for s in SEEDS:
                for o,b in STACKS:
                    k=(o,b,s,j,ORDERS[o][i])
                    if k not in leading:
                        yield k

def shared_jobs():
    # Reuse every incoming stage's logits as next stage's pre-update logits.
    for s in SEEDS:
        for o in ORDERS:
            for b in ("single","single192"):
                for j in range(1,6):
                    for old in ORDERS[o][:j]:
                        yield o,b,s,j,old

def plan(depth):
    def cls(phase,key,tag="core",group="all",draw=0):
        return (phase,"pair",key,tag,group,draw)
    def lm(phase,o,b,s,j):
        return (phase,"ppl",(o,b,s,j),"ppl","all",0)
    core=list(core_jobs())
    single=list(shared_jobs())
    assert len(core)==len(set(core))==135 and len(single)==len(set(single))==180
    yield cls("D1_first",core[0])
    yield lm("D2_regression","O1",STACK,42,5)
    for s in SEEDS:
        for b in BRANCHES:
            yield lm("D2_final","O2",b,s,5)
    for k in core[1:12]:
        yield cls("D1_primary",k)
    for k in core[12:]:
        yield cls("D1_all",k)
    for k in single:
        yield cls("D1_shared",k)
    # Additional checks in a fixed order, never chosen using the effect sign.
    for j in range(5):
        for s in SEEDS:
            yield lm("D2_stages","O1","single192",s,j)
            for b in BRANCHES:
                yield lm("D2_stages","O2",b,s,j)
    for draw in [1,2]:
        for k in PRIMARY+CONTROL:
            yield cls("D1_direction",k,f"draw{draw}",draw=draw)
    for group in ["band0","band1","band2","q_proj","v_proj","up_proj","down_proj"]:
        for k in PRIMARY+CONTROL+LATE:
            yield cls("D1_groups",k,group,group)
    for layer in range(depth):
        for k in PRIMARY:
            yield cls("D1_layers",k,f"layer{layer}",f"layer{layer}")
    for draw in [1,2]:
        for k in core[12:]:
            yield cls("D1_direction_all",k,f"draw{draw}",draw=draw)

class BudgetStop(Exception):
    pass

def alarm(signum,frame):
    raise BudgetStop("wall-clock limit" if signum==signal.SIGALRM else "external stop")

class Queue:
    def __init__(self):
        self.start=time.monotonic()
        self.phase="setup"
        self.records,self.ppls=[],[]
        self.job=None
        self.n=0
        self.total=None
        self.goal=326
        self.times={}
        self.errors=[]
        self.session=utc()
        self.baseline_clock=OUT/"clock.json"
        if not self.baseline_clock.exists():
            write(self.baseline_clock,dict(epoch=time.time(),started=self.session))
        self.clock=read(self.baseline_clock)
        self.before=max(0,time.time()-self.clock["epoch"])

    def elapsed(self):
        return self.before + time.monotonic()-self.start

    def status(self,state,**kwargs):
        t=self.elapsed()
        row=dict(state=state,utc=utc(),started=self.clock["started"],phase=self.phase,job=self.job,
                 done=self.n,core_jobs=self.goal,max_jobs=self.total,seconds=round(t,1),
                 remaining_to_target_h=round(max(0,TARGET-t)/3600,3),
                 remaining_to_limit_h=round(max(0,LIMIT-t)/3600,3),
                 free_gib=round(shutil.disk_usage(OUT).free/2**30,3),**kwargs)
        write(OUT/"progress.json",row)
        with (OUT/"events.jsonl").open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        print("QUEUE",json.dumps(row),flush=True)

    def summary(self):
        summarize(self.records,self.ppls)

    def run(self):
        self.status("checking")
        if self.before >= LIMIT-180:
            raise BudgetStop("original budget exhausted")
        signal.signal(signal.SIGALRM,alarm)
        signal.signal(signal.SIGTERM,alarm)
        signal.alarm(max(1,int(LIMIT-self.before)))
        docs,fp=verify()
        for o in ORDERS:
            for b in BRANCHES+([ORTH] if o=="O1" else []):
                for s in SEEDS:
                    for i in range(6):
                        checkpoint(o,b,s,i)
        data=Inputs()
        self.phase="D1_smoke"
        self.status("running")
        check=smoke(data)
        write(OUT/"smoke.json",check)
        deltas=check["layers"]
        assert deltas%4==0
        gc.collect()
        torch.cuda.empty_cache()
        jobs=list(plan(deltas//4))
        self.total=len(jobs)
        assert len(set(jobs))==len(jobs)
        write(OUT/"plan.json",dict(target_h=TARGET/3600,limit_h=LIMIT/3600,core_jobs=self.goal,jobs=jobs))
        for idx,job in enumerate(jobs):
            phase,kind,key,tag,group,draw=job
            previous=self.phase
            if phase!=previous:
                self.summary()
            self.phase=phase
            self.job=job
            elapsed=self.elapsed()
            if elapsed>=LIMIT-180:
                raise BudgetStop("reserve for final report")
            # Stop secondary work at a paired block boundary when possible.
            if idx>=self.goal and elapsed>=TARGET and (phase!=previous or
                    kind=="ppl" or (key[2]==42 and (key[0:2]==STACKS[0] or key in CONTROL))):
                raise BudgetStop("target reached")
            budget_disk()
            self.status("running")
            t=time.monotonic()
            if kind=="ppl":
                result=ppl(*key,docs,fp,regress=phase=="D2_regression")
                self.ppls.append(result)
            else:
                rec=evaluate_pair(data,key,tag,group,draw)
                # Check integrity before marking an event complete, retain compact metrics in memory.
                checkrec=read_item(key,tag)
                assert checkrec["sha"]==rec["sha"]
                checkrec.pop("geometry",None)
                self.records.append(checkrec)
            self.n+=1
            spent=time.monotonic()-t
            self.times.setdefault(phase,[]).append(spent)
            self.status("saved",last_seconds=round(spent,2))
            if self.n%12==0 or self.n in (1,2,11,self.goal):
                self.summary()
            if self.n%10==0:
                gc.collect()
                torch.cuda.empty_cache()
        self.finish("complete","all planned checks complete")

    def finish(self,state,reason):
        signal.alarm(0)
        self.summary()
        coverage=read(OUT/"summary/coverage.json")
        complete=(coverage["core_stacked"]==135 and coverage["single"]==180
                  and coverage["o2_finals"]==9 and coverage["advance_screen"] is not None)
        if state=="complete":
            assert complete
        self.status(state,reason=reason,core_complete=complete)
        write(OUT/"end.json",dict(status=state,reason=reason,core_complete=complete,
              coverage=coverage,utc=utc(),seconds=self.elapsed(),completed_jobs=self.n,
              phase_seconds={p:sum(v) for p,v in self.times.items()}))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run=Queue()
        try:
            run.run()
        except BudgetStop as ex:
            run.finish("stopped",str(ex))
        except Exception:
            signal.alarm(0)
            exc=traceback.format_exc()
            run.status("failed",error=exc)
            write(OUT/f"failure_{int(time.time())}.json",dict(job=run.job,error=exc,utc=utc()))
            try:
                run.summary()
            except Exception:
                traceback.print_exc()
            raise

if __name__=="__main__":
    main()
