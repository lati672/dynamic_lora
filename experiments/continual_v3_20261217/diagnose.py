"""D1: paired classification and layer diagnostics, no optimizer or saved model."""
import gc
import math
import time
from contextlib import contextmanager
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from common import (ORDERS, OUT, STACK, V1, branch_dir, ck_path, read, score, sha, write)
from geometry import Intervention
import formal
from dynamic_lora.run_intruder_experiment import make_loader

MODES = ["remove_residual","remove_inside","scale","random","random_matched"]

def pack(path, **values):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f,**{k:v.numpy() if torch.is_tensor(v) else v for k,v in values.items()})
    temp.replace(path)

def metrics(logits,y,ref):
    assert torch.isfinite(logits).all() and logits.shape==ref.shape
    prob = F.log_softmax(logits.double(),dim=-1)
    prev = F.log_softmax(ref.double(),dim=-1)
    loss,base_loss = (F.nll_loss(t,y).item() for t in (prob,prev))
    ok = logits.argmax(-1)==y
    was = ref.argmax(-1)==y
    return dict(n=len(y),nll=loss,delta_nll=loss-base_loss,
        kl=float((prev.exp()*(prev-prob)).sum(-1).mean()),
        accuracy_pct=100*int(ok.sum())/len(y),
        delta_pp=100*(int(ok.sum())-int(was.sum()))/len(y),
        lost=int((was & ~ok).sum()),gained=int((~was & ok).sum()),
        changed=int((logits.argmax(-1)!=ref.argmax(-1)).sum()))

@contextmanager
def without_new(model):
    active = list(model.active_adapters)
    try:
        model.set_active_adapters(active[:-1])
        yield
    finally:
        model.set_active_adapters(active)

@lru_cache(None)
def digest(path):
    return [sha(path/"metadata.json"),sha(path/"model.pt")]

def signature(order,b,seed,j):
    return [digest(ck_path(order,b,seed,i)) for i in [j-1,j]]

def verify_frozen(oldpath,newpath,oldnames):
    def state(p):
        return torch.load(p/"model.pt",map_location="cpu",weights_only=True)
    x,y = state(oldpath),state(newpath)
    keys = [k for k in x if ".adapters." in k or any(k.startswith(f"heads.{t}.") for t in oldnames)]
    assert keys and all(torch.equal(x[k],y[k]) for k in keys)
    return len(keys)

def load(order,b,seed,i):
    path = ck_path(order,b,seed,i)
    model,meta = score.ContinualClassifier.load_checkpoint(path)
    model.set_active_adapters(meta["adapters"])
    return model.to("cuda").float().eval()

class Inputs:
    def __init__(self):
        tok = AutoTokenizer.from_pretrained(score.BASE,local_files_only=True)
        tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        self.batches,self.y,self.index,self.nt = {},{},{},{}
        args = SimpleNamespace(batch_size=8,max_length=256,num_workers=0)
        for task,(train,ev) in formal.load_data().items():
            for split,ds in [("cal",train.select(range(64))),("eval",ev)]:
                batches,ys = [],[]
                for row in make_loader(ds,tok,args,False,42):
                    ys.append(row.pop("labels"))
                    batches.append({k:v.to("cuda") for k,v in row.items()})
                self.batches[task,split] = batches
                if split=="eval":
                    self.y[task] = torch.cat(ys)
                    self.index[task] = np.asarray(ds["source_index"],dtype=np.int64)
                    self.nt[task] = int(sum(t["attention_mask"].sum() for t in batches))
                    assert len(ds) == (872 if task=="sst2" else 1000)

    def run(self,model,task,split="eval",probe=None,limit=None):
        logits = []
        for inputs in self.batches[task,split][:limit]:
            if probe is not None:
                probe.mask = inputs["attention_mask"]
            logits.append(model(task,**inputs))
        result = torch.cat(logits).cpu()
        assert torch.isfinite(result).all()
        return result

    def confirm(self,order,b,seed,j,task,logits):
        ref = next(r for r in read(branch_dir(order,b,seed)/"evaluation_resources.json")
                   if r["after_task"]==ORDERS[order][j] and r["eval_task"]==task)
        y = self.y[task]
        m = metrics(logits,y,logits)
        assert m["n"] == ref["examples"] and abs(m["accuracy_pct"]-ref["accuracy"]*100)<1e-6, (task,j,m,ref)
        assert abs(m["nll"]-ref["loss"])<1e-4, (task,j,m,ref)
        return m["accuracy_pct"]

    def baseline(self,order,b,seed,j,task,model=None):
        path = ck_path(order,b,seed,j)
        dst = OUT/"baseline"/order/b/str(seed)/f"{j}_{task}.npz"
        dst.parent.mkdir(exist_ok=True,parents=True)
        if dst.exists():
            with np.load(dst,allow_pickle=False) as z:
                assert z["sha"].tolist()==digest(path) and np.array_equal(z["idx"],self.index[task])
                result = torch.from_numpy(z["logits"])
        else:
            if model is None:
                model = load(order,b,seed,j)
            result = self.run(model,task)
            self.confirm(order,b,seed,j,task,result)
            pack(dst,logits=result,sha=digest(path),idx=self.index[task],labels=self.y[task])
        self.confirm(order,b,seed,j,task,result)
        return result

def check_logits(lhs,rhs):
    torch.testing.assert_close(lhs,rhs,rtol=1e-4,atol=1e-4)
    assert torch.equal(lhs.argmax(1),rhs.argmax(1))
    return float((lhs-rhs).abs().max())

@torch.inference_mode()
def smoke(data):
    t = time.monotonic()
    run = ("O1",STACK,42)
    paths = [ck_path(*run,j) for j in (0,1)]
    count = verify_frozen(*paths,["mnli"])
    m0 = load(*run,0)
    m1 = load(*run,1)
    probe = Intervention(m1,"mnli","qqp")
    probe.check()
    prev64 = data.run(m0,"mnli",limit=8)
    base64 = data.run(m1,"mnli",limit=8)
    with without_new(m1):
        with probe.observe(True):
            data.run(m1,"mnli","cal",probe)
        with probe.observe(False):
            off64 = data.run(m1,"mnli",probe=probe,limit=8)
        check_logits(off64,prev64)
    probe.calibrate()
    tokens = int(sum(x["attention_mask"].sum() for x in data.batches["mnli","eval"][:8]))
    assert len(probe.export(tokens,64)) == len(probe.layers)*2
    changes = {}
    for mode in MODES:
        with probe.apply(mode):
            changed = data.run(m1,"mnli",limit=8)
            changes[mode] = float((changed-base64).abs().max())
            assert changes[mode]>0
    check_logits(data.run(m1,"mnli",limit=8),base64)
    print("SMOKE 64 PASS",changes,flush=True)
    a = data.baseline(*run,0,"mnli",m0)
    b = data.baseline(*run,1,"mnli",m1)
    with without_new(m1):
        off = data.run(m1,"mnli")
    diff = check_logits(a,off)
    acc = [data.confirm(*run,i,"mnli",v) for i,v in enumerate((a,b))]
    assert acc==[84.1,77.6],acc
    info = dict(reference=acc,max_off_error=diff,frozen_keys=count,examples=len(a),
                layers=len(probe.layers),changes_64=changes,seconds=time.monotonic()-t,
                peak_gib=torch.cuda.max_memory_allocated()/2**30,inputs=signature(*run,1))
    print("SMOKE 1000 PASS",info,flush=True)
    return info

def location(key):
    order,b,seed,j,old = key
    return OUT/"D1"/order/b/str(seed)/f"{j}_{old}_to_{ORDERS[order][j]}"

def read_item(key,tag):
    d = location(key)
    obj = read(d/f"{tag}.json")
    assert obj["key"]==list(key) and obj["inputs"]==signature(*key[:4])
    assert obj["sha"]==sha(d/f"{tag}.npz")
    return obj

@torch.inference_mode()
def evaluate_pair(data,key,tag="core",group="all",draw=0):
    order,b,seed,j,old = key
    run = (order,b,seed)
    seq = ORDERS[order]
    new = seq[j]
    assert old in seq[:j]
    dest = location(key)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/f"{tag}.json").exists():
        return read_item(key,tag)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    core = tag=="core"
    stacked = b.startswith("stacked")
    prev = data.baseline(*run,j-1,old)
    model = load(*run,j)
    after = data.baseline(*run,j,old,model)
    acq = data.baseline(*run,j,new,model)
    rec = dict(key=list(key), inputs=signature(*run,j),group=group,draw=draw,tag=tag,
               old=old,new=new,old_before=metrics(prev,data.y[old],prev),
               new_full=metrics(acq,data.y[new],acq),modes={})
    arrays = dict(old_idx=data.index[old],new_idx=data.index[new],
                  old_y=data.y[old],new_y=data.y[new],old_before=prev,new_full=acq)
    def record(mode,a,c):
        rec["modes"][mode] = dict(old=metrics(a,data.y[old],prev),new=metrics(c,data.y[new],acq))
        arrays["old_"+mode],arrays["new_"+mode] = a,c
    record("full",after,acq)
    if stacked:
        probe = Intervention(model,old,new,draw)
        with without_new(model):
            with probe.observe(True):
                data.run(model,old,"cal",probe)
            probe.calibrate()
            if core:
                rec["frozen_keys"] = verify_frozen(ck_path(*run,j-1),ck_path(*run,j),seq[:j])
                with probe.observe(False):
                    off = data.run(model,old,probe=probe)
                rec["off_max_error"] = check_logits(prev,off)
                rec["geometry"] = probe.export(data.nt[old],len(prev))
                record("off",off,data.run(model,new))
        if core:
            modes = MODES
        elif draw:
            modes = ["random","random_matched"]
        else:
            modes = ["remove_residual","scale","random_matched"]
        for mode in modes:
            with probe.apply(mode,group):
                a = data.run(model,old)
                c = data.run(model,new)
                record(mode,a,c)
        check_logits(data.run(model,old,limit=1),after[:8])
    rec.update(seconds=time.monotonic()-started,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    pack(dest/f"{tag}.npz",**arrays)
    rec["sha"] = sha(dest/f"{tag}.npz")
    write(dest/f"{tag}.json",rec)
    return rec
