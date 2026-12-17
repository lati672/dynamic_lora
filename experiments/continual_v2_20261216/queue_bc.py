"""Ordered v2 queue. Reuse v1 trainers and data without modifying v1 code."""
import contextlib
import csv
import gc
import json
import math
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

from probe_cache import D, DATA, MODEL, ROOT, V1, OUT, read, sha, write
import score
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"continual_v1_20261215"))
import formal as f
from disk_budget import ensure_free

O1 = list(score.TASKS)
O2 = ["mnli","winogrande","sst2","siqa","qqp","fever"]
SEEDS = (42,43,44)
config_v1 = f.config
classifier = f.ContinualClassifier
f.METHODS["single192"] = "single_lora"
TEMPLATE = read(V1/"formal_seed42/planned_configs.json")
LOCK = read(V1/"source_lock.json")


def status(phase, **kwargs):
    event = dict(phase=phase, utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                 free_gib=shutil.disk_usage(ROOT).free/2**30, **kwargs)
    write(OUT/"queue.json", event)
    print("QUEUE", json.dumps(event), flush=True)


def verify_a():
    gate = read(D/"complete.json")
    assert gate["cache"] == sha(D/"cache_manifest.json") and gate["csv"] == sha(D/"per_checkpoint.csv")
    rows = list(csv.DictReader((D/"per_checkpoint.csv").open()))
    assert gate["count"]==len(rows)==len({r["expected_path"] for r in rows})==73
    assert all(int(r["tokens"])==gate["N"] and math.isfinite(float(r["nll"])) for r in rows)
    assert gate["N"]==read(D/"cache_manifest.json")["N"]
    manifest = read(V1/"formal_seed42/run_manifest.json")
    assert sha(V1/"data_manifest.json") == DATA and manifest["source_lock"]==LOCK
    assert LOCK["model"]["revision"]==MODEL
    for k in ("intruder_experiment/modeling.py","run_intruder_experiment.py"):
        assert sha(ROOT/k)==manifest["code_sha256"][k]
    assert sha(Path(f.__file__)) == sha(V1/"repeat_seeds43_44/code_snapshot/formal.py")


def config(branch, model_path, output, seed=42):
    a = config_v1(branch,model_path,output,seed)
    if branch=="single192":
        a.rank = a.lora_alpha = 192
    expected = dict(TEMPLATE["single" if branch=="single192" else branch])
    expected.update(task_sequence=list(f.TASKS),seed=seed,output_dir=str(output))
    if branch=="single192":
        expected.update(rank=192,lora_alpha=192)
    assert f.run.config_dict(a)==expected
    return a


def ordered_classifier(model_name, task_labels):
    return classifier(model_name,{k:task_labels[k] for k in O1})


def reference(seed, branch):
    return (OUT/"B" if branch=="single192" else V1)/f"formal_seed{seed}"/branch


def scores(folder):
    rows=read(folder/"evaluation_resources.json")
    return {(r["after_task"],r["eval_task"]):100*r["accuracy"] for r in rows}


def check_branch(folder,order,branch,seed,smoke=False):
    c=read(folder/"completed.json")
    assert c["passed"]
    if folder.parent == V1/"formal_seed42":
        assert seed==42 and read(folder.parent/"run_manifest.json")["seed"]==42
    else:
        assert c["seed"]==seed and c["data_seed"]==42
    train=read(folder/"training_resources.json")
    ev=read(folder/"evaluation_resources.json")
    record=read(folder/"checkpoint_records.json")
    assert len(train)==len(record)==6 and len(ev)==21
    for i,(tr,cp) in enumerate(zip(train,record)):
        assert tr["task"]==cp["task"]==order[i] and tr["frozen_parameters_unchanged"]
        assert tr["optimizer_steps"]==(2 if smoke else 4000)
        assert tr["adapter_parameters"]==13893632*(6 if branch=="single192" else i+1 if branch=="stacked_no_orth" else 1)
        assert tr["encoder_dtype"]=="torch.bfloat16"
        path = Path(cp["checkpoint"])
        assert path.is_relative_to(folder) and cp["reload_predictions_exact"] and (path/"model.pt").stat().st_size>0
        meta=read(path/"metadata.json")
        assert meta["seed"]==seed and meta["data_seed"]==42
        assert meta["data_manifest_sha256"]==DATA and meta["model_revision"]==MODEL
        assert meta["task_sequence"]==order and meta["stage_index"]==i
        assert meta["lora_rank"]==meta["lora_alpha"]==(192 if branch=="single192" else 32)
        assert meta["adapters"]==(order[:i+1] if branch=="stacked_no_orth" else ["shared"])
    for r in ev:
        assert r["examples"]==(16 if smoke else 872 if r["eval_task"]=="sst2" else 1000)
        assert r["dtype"]=="float32" and math.isfinite(r["loss"]) and 0<=r["accuracy"]<=1
        assert r["active_adapters"]==(order[:order.index(r["after_task"])+1] if branch=="stacked_no_orth" else ["shared"])
    s=scores(folder)
    assert set(s)=={(t,u) for i,t in enumerate(order) for u in order[:i+1]}
    if order==O2 and not smoke:
        assert s["mnli","mnli"]==scores(reference(seed,branch))["mnli","mnli"]
    final=statistics.mean(s["fever",t] for t in order)
    acq=statistics.mean(s[t,t] for t in order)
    forget=statistics.mean(s[t,t]-s["fever",t] for t in order[:-1])
    best=statistics.mean(max(s[u,t] for u in order[i:])-s["fever",t] for i,t in enumerate(order[:-1]))
    for key,x in [("final_average_accuracy",final),("forgetting_acquired",forget),("forgetting_best",best),("bwt",-forget)]:
        assert abs(c[key]*100-x)<1e-7
    return dict(seed=seed,branch=branch,accuracy=final,acquisition=acq,forgetting=forget,best=best,bwt=-forget,
                wino_acq=s["winogrande","winogrande"],wino_final=s["fever","winogrande"],
                wino_drop1=s["winogrande","winogrande"]-s[order[order.index("winogrande")+1],"winogrande"],
                minutes=c["seconds"]/60,peak_gib=max(r["peak_allocated_gib"] for r in train),
                checkpoint_gib=sum(cp["bytes"] for cp in record)/2**30)


def preflight(data,branch,phase):
    status(phase+"_preflight",branch=branch)
    seed = 42
    order = f.TASKS
    gate = OUT/phase/(branch+"_gate.json")
    if gate.exists():
        saved=read(gate)
        assert saved["passed"] and saved["order"]==order and saved["code"]==sha(Path(__file__))
        return saved["disk"]
    ensure_free(9.2,"v2 temporary integration and reload")
    f.TRAINING_SEED=seed
    a=config(branch,LOCK["model"]["local_path"],OUT/phase/"tmp",seed)
    if phase=="B":
        f.run.seed_everything(seed)
        model=ordered_classifier(a.model_name,{t:f.run.TASK_SPECS[t].num_labels for t in O1})
        model.install_lora(a.target_modules,a.rank,a.lora_alpha,a.lora_dropout)
        model.add_adapter("shared")
        model.set_trainable("fever","shared")
        model.to("cuda").train()
        params=[p for p in model.parameters() if p.requires_grad]
        assert sum(p.numel() for n,p in model.named_parameters() if ".adapters." in n and p.requires_grad)==83361792
        optim=torch.optim.AdamW(params,lr=a.learning_rate,weight_decay=a.weight_decay)
        tok=f.AutoTokenizer.from_pretrained(a.model_name,local_files_only=True)
        tok.pad_token=tok.eos_token
        tok.padding_side="right"
        torch.cuda.reset_peak_memory_stats()
        elapsed=[]
        for step in range(8):
            examples=data["fever"][0][8*step:8*step+8]
            inputs=tok([(text+" ")*256 for text in examples["text"]],padding="max_length",truncation=True,max_length=256,return_tensors="pt").to("cuda")
            assert inputs.attention_mask.sum().item()==2048
            labels=torch.tensor(examples["label"],device="cuda")
            torch.cuda.synchronize()
            start=time.monotonic()
            optim.zero_grad(set_to_none=True)
            loss=torch.nn.functional.cross_entropy(model("fever",**inputs),labels)
            assert torch.isfinite(loss).item()
            loss.backward()
            optim.step()
            torch.cuda.synchronize()
            elapsed.append(time.monotonic()-start)
        assert optim.state and all(torch.isfinite(p).all() for p in params)
        peak=torch.cuda.max_memory_allocated()/2**30
        with torch.no_grad(), f.fp32(model):
            assert torch.isfinite(model.eval()("fever",**inputs)).all()
        write(OUT/phase/"batch8.json",dict(peak_train_gib=peak,trainable=sum(p.numel() for p in params),
                                        mean_step_s=statistics.mean(elapsed[2:]),tokens_per_s=12288/sum(elapsed[2:])))
        del model,params,optim,loss,inputs,labels
        gc.collect()
        torch.cuda.empty_cache()
    small={t:tuple(ds.select(range(16)) for ds in data[t]) for t in O1}
    def tiny(*args,**kwargs):
        a=config(*args,**kwargs)
        a.train_samples_per_task=a.eval_samples_per_task=16
        a.epochs=1
        return a
    with tempfile.TemporaryDirectory(dir=OUT/phase) as work:
        f.OUT=Path(work)
        f.config=tiny
        try:
            f.formal_branch(branch,small,LOCK)
            test=check_branch(f.OUT/branch,order,branch,seed,True)
        finally:
            f.config=config
    info=dict(code=sha(Path(__file__)),order=order,passed=True,disk=test["checkpoint_gib"],smoke=test)
    write(gate,info)
    return info["disk"]


def train(data,phase,branch,seed,disk):
    status(phase,branch=branch,seed=seed)
    f.OUT=OUT/phase/f"formal_seed{seed}"
    f.OUT.mkdir(exist_ok=True,parents=True)
    f.TRAINING_SEED=seed
    folder=f.OUT/branch
    if not (folder/"completed.json").exists():
        if folder.exists():
            raise RuntimeError(f"Preserving partial run {folder}")
        ensure_free(8.08+disk,f"v2 {phase} {branch} seed {seed}")
        with (f.OUT/(branch+".log")).open("a", buffering=1) as log:
            with contextlib.redirect_stdout(f.Tee(sys.stdout,log)), contextlib.redirect_stderr(f.Tee(sys.stderr,log)):
                f.formal_branch(branch,data,LOCK)
    result=check_branch(folder,f.TASKS,branch,seed)
    print("VALIDATED",phase,result,flush=True)
    return result


def b_eval(rows):
    docs,fp=score.setup()
    baseline=list(csv.DictReader((D/"per_checkpoint.csv").open()))
    assert read(D/"complete.json")["cache"]==fp["cache"]
    for r in rows:
        seed=r["seed"]
        p=reference(seed,"single192")/"single_lora/single_lora_after_fever"
        plan=dict(phase="B",branch="single192",seed=str(seed),stage_index="5",stage="fever",
                  expected_adapters="shared",expected_path=str(p))
        score.validate(plan)
        lm=score.measure(plan,docs,fp)
        assert lm["tokens"]==int(baseline[0]["tokens"])
        r.update(nll=lm["nll"],ppl=lm["ppl"])
        for b in ("single","stacked_no_orth"):
            ref=read(reference(seed,b)/"completed.json")
            other=next(v for v in baseline if v["seed"]==str(seed) and v["branch"]==b and v["stage"]=="fever")
            r["delta_nll_vs_"+b]=r["nll"]-float(other["nll"])
            r["delta_acc_vs_"+b]=r["accuracy"]-100*ref["final_average_accuracy"]
            r["delta_f_vs_"+b]=r["forgetting"]-100*ref["forgetting_acquired"]
    score.save_csv(OUT/"B/results.csv",rows)
    gaps=[r["delta_f_vs_stacked_no_orth"] for r in rows]
    adv=statistics.mean(r["delta_acc_vs_stacked_no_orth"] for r in rows)
    add=statistics.mean(gaps)>=1 and min(gaps)>0 and adv<=0
    decision=dict(gaps_pp=gaps,mean_gap=statistics.mean(gaps),sd_gap=statistics.stdev(gaps),
                  mean_single192_minus_stacked_acc=adv,include_192_in_C=add)
    write(OUT/"B/decision.json",decision)
    return add


def c_summary(rows,branches):
    score.save_csv(OUT/"C/results.csv",rows)
    effects=[]
    for seed in SEEDS:
        for b in branches:
            if b=="stacked_no_orth":
                continue
            effect=dict(seed=seed,control=b)
            for order in ("O1","O2"):
                get=lambda k:reference(seed,k) if order=="O1" else OUT/"C"/f"formal_seed{seed}"/k
                def gap(k):
                    s=scores(get(k))
                    return 100*read(get(k)/"completed.json")["forgetting_acquired"],s["winogrande","winogrande"]
                (f1,w1),(f2,w2)=gap(b),gap("stacked_no_orth")
                effect[order+"_F_control_minus_stack"]=f1-f2
                effect[order+"_Wino_stack_minus_control"]=w2-w1
            for k in ("F_control_minus_stack","Wino_stack_minus_control"):
                effect["change_"+k]=effect["O2_"+k]-effect["O1_"+k]
            effects.append(effect)
    score.save_csv(OUT/"C/paired_order.csv",effects)


def main():
    assert __debug__
    if not (D/"complete.json").exists():
        status("waiting_for_A")
        while not (D/"complete.json").exists():
            import subprocess
            state=subprocess.run(["supervisorctl","status","continual_v2_a"],capture_output=True,text=True)
            if "RUNNING" not in state.stdout and not (D/"complete.json").exists():
                raise RuntimeError("A service stopped without completing: "+state.stdout)
            time.sleep(30)
    verify_a()
    status("A_verified")
    f.settings()
    assert torch.cuda.is_available()
    manifest=dict(data=DATA,lock=LOCK,code={p.name:sha(p) for p in (Path(__file__),Path(score.__file__),Path(f.__file__),HERE/"probe_cache.py")},
                  gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                  order_B=O1,order_C=O2,seeds=SEEDS,A=read(D/"complete.json"))
    if (OUT/"manifest.json").exists():
        assert read(OUT/"manifest.json")==json.loads(json.dumps(manifest))
    else:
        write(OUT/"manifest.json",manifest)
    f.config=config
    f.run.ContinualClassifier=ordered_classifier
    data=f.load_data()
    (OUT/"B").mkdir(exist_ok=True)
    f.TASKS=O1
    disk=preflight(data,"single192","B")
    rows=[train(data,"B","single192",s,disk) for s in SEEDS]
    status("B_dolma")
    add=b_eval(rows)
    gc.collect()
    torch.cuda.empty_cache()
    branches=["single","stacked_no_orth"]+(["single192"] if add else [])
    (OUT/"C").mkdir(exist_ok=True)
    f.TASKS=O2
    costs={b:preflight(data,b,"C") for b in branches}
    results=[train(data,"C",b,s,costs[b]) for s in SEEDS for b in branches]
    c_summary(results,branches)
    status("completed",A=73,B=3,C=len(results),branches_C=branches)


if __name__=="__main__":
    try:
        main()
    except Exception as error:
        prev=read(OUT/"queue.json") if (OUT/"queue.json").exists() else {}
        status("failed",reason=str(error),previous=prev.get("phase"))
        raise
