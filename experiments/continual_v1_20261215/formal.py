"""Batch-8 preflight gate and frozen-data formal experiment queue."""
import argparse
import contextlib
import csv
import gc
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from datasets import load_from_disk
from transformers import AutoTokenizer

from dynamic_lora import run_intruder_experiment as run
from dynamic_lora.intruder_experiment.modeling import ContinualClassifier
from disk_budget import ensure_free

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/continual_v1_20261215"
OUT = BASE / "formal_seed42"
TRAINING_SEED = 42
TASKS = ["mnli", "qqp", "sst2", "siqa", "winogrande", "fever"]
BRANCHES = ["full", "single", "stacked_no_orth", "stacked_orth"]
METHODS = dict(zip(BRANCHES, ["full", "single_lora", "stacked_lora", "stacked_lora"]))


class Tee:
    def __init__(self, original, logfile):
        self.original, self.logfile = original, logfile

    def write(self, value):
        self.original.write(value)
        self.logfile.write(value)
        self.flush()

    def flush(self):
        self.original.flush()
        self.logfile.flush()

    def isatty(self):
        return False


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def settings():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False


@contextlib.contextmanager
def fp32(model):
    dtypes = [(p, p.dtype) for p in model.parameters()]
    try:
        model.float()
        yield
    finally:
        for p, dtype in dtypes:
            p.data = p.data.to(dtype=dtype)


def load_data():
    manifest = json.loads((BASE / "data_manifest.json").read_text())
    data = {}
    for task in TASKS:
        pair = []
        for split in ["train", "eval"]:
            ds = load_from_disk(str(BASE / "frozen_data" / task / split))
            records = manifest["tasks"][task]["splits"][split]["rows"]
            assert len(ds) == len(records)
            for row, expected in zip(ds, records):
                assert row["source_index"] == expected["source_index"]
                assert row["label"] == expected["label"]
                assert hashlib.sha256(row["text"].encode()).hexdigest() == expected["text_sha256"] == row["text_sha256"]
            pair.append(ds)
        assert not (set(pair[0]["text_sha256"]) & set(pair[1]["text_sha256"]))
        data[task] = tuple(pair)
    return data


def config(branch, model_path, output, seed=42):
    return SimpleNamespace(model_name=model_path, output_dir=output,
        train_samples_per_task=8000, eval_samples_per_task=1000, task_sequence=TASKS,
        methods=[METHODS[branch]], adapter_eval_mode="all", rank=32, lora_alpha=32,
        lora_dropout=0.05, orthogonal_penalty_weight=0.03 if branch == "stacked_orth" else 0.0,
        orthogonal_penalty_type="effective_update", orthogonal_schedule="linear", orthogonal_delay_epochs=1,
        target_modules=["q_proj", "v_proj", "up_proj", "down_proj"], epochs=2 if branch == "full" else 4,
        batch_size=8, learning_rate=2e-5 if branch == "full" else 5e-5, weight_decay=0.01,
        warmup_ratio=0.06, max_length=256, seed=seed, num_workers=0, save_checkpoints=True,
        data_seed=42, evaluation_dtype="float32", training_encoder_dtype="bfloat16", attention_backend="math_sdpa")


def paths(branch):
    method = METHODS[branch]
    folder = "full_finetune" if method == "full" else method
    return folder, method


def preflight(data, lock):
    results = {}
    tokenizer = AutoTokenizer.from_pretrained(lock["model"]["local_path"], local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    for branch in BRANCHES:
        print("[preflight:start]", branch, flush=True)
        folder, method = paths(branch)
        path = BASE / "smoke" / branch / folder / f"{method}_after_fever"
        model, metadata = ContinualClassifier.load_checkpoint(path)
        model.set_active_adapters(metadata["adapters"])
        model.set_trainable("fever", "fever" if method == "stacked_lora" else "shared" if method == "single_lora" else None)
        model.to("cuda").train()
        args = config(branch, lock["model"]["local_path"], OUT / branch)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.learning_rate, weight_decay=args.weight_decay)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        elapsed, peaks = [], {}
        # All eight examples have 256 valid tokens: conservative attention and
        # activation memory test; uses frozen text, repeated before truncation.
        text = [data["fever"][0][i]["text"] for i in range(64)]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for step in range(8):
            tokens = tokenizer([(s + " ") * 64 for s in text[step*8:(step+1)*8]], padding="max_length", truncation=True,
                               max_length=256, return_tensors="pt")
            assert tokens["attention_mask"].sum().item() == 8*256
            tokens = {k:v.to("cuda") for k,v in tokens.items()}
            labels = torch.tensor(data["fever"][0][step*8:(step+1)*8]["label"],device="cuda")
            torch.cuda.synchronize(); started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model("fever", **tokens), labels)
            if branch.startswith("stacked"):
                penalty = model.orthogonal_penalty_effective("fever", TASKS[:-1])
                loss = loss + args.orthogonal_penalty_weight * penalty
            assert torch.isfinite(loss).item()
            loss.backward(); optimizer.step()
            torch.cuda.synchronize(); elapsed.append(time.monotonic()-started)
        peaks["train_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
        peaks["train_reserved_gib"] = torch.cuda.max_memory_reserved()/2**30
        del optimizer
        gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        with fp32(model), torch.no_grad():
            model.eval()
            torch.cuda.synchronize(); started=time.monotonic()
            output = model("fever", **tokens)
            assert torch.isfinite(output).all().item()
            torch.cuda.synchronize(); eval_seconds=time.monotonic()-started
        peaks["eval_allocated_gib"] = torch.cuda.max_memory_allocated()/2**30
        peaks["eval_reserved_gib"] = torch.cuda.max_memory_reserved()/2**30
        # Verify compact LoRA serialization with the exact formal loader.
        target = BASE / "batch8_preflight_checkpoints" / branch
        if method != "full":
            metadata.update(checkpoint_format="adapter_only_v1", evaluation_dtype="float32")
            model.save_checkpoint(target, metadata)
            with fp32(model),torch.no_grad():
                expected=model("fever",**tokens).cpu()
            restored, meta=ContinualClassifier.load_checkpoint(target)
            restored.set_active_adapters(meta["adapters"])
            restored.to("cuda").float().eval()
            with torch.no_grad(): actual=restored("fever",**tokens).cpu()
            torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
            assert torch.equal(actual.argmax(-1),expected.argmax(-1))
            del restored
        results[branch] = {"passed": True, "batch_size":8, "valid_sequence_length":256,
             "warmup_steps":2,"measured_steps":6,"mean_step_seconds":sum(elapsed[2:])/6,
             "examples_per_second":48/sum(elapsed[2:]),"tokens_per_second":48*256/sum(elapsed[2:]),
             "fp32_eval_step_seconds":eval_seconds,"trainable_parameters":trainable,**peaks}
        print("[preflight:passed]",branch,json.dumps(results[branch]),flush=True)
        write(BASE/"batch8_preflight.json",{"branches":results,"all_passed":len(results)==4})
        del model, tokens, loss, output
        gc.collect(); torch.cuda.empty_cache()
    return results


def formal_branch(branch,data,lock):
    directory=OUT/branch
    if (directory/"completed.json").exists():
        print("[queue:completed_skip]",branch,flush=True); return
    if directory.exists():
        raise RuntimeError(f"Partial branch exists: {directory}; refusing silent retraining")
    directory.mkdir(parents=True)
    args=config(branch,lock["model"]["local_path"],directory,seed=TRAINING_SEED)
    run.write_config(directory/"config.json",args)
    train_records,eval_records,save_records=[],[],[]
    original_train,original_eval,original_save=run.train_stage,run.evaluate,ContinualClassifier.save_checkpoint

    def train(model,task,dataset,tokenizer,args,device,seed,adapter=None,previous_a=None,previous_adapters=None):
        frozen=[(p,p._version) for p in model.parameters() if not p.requires_grad]
        if METHODS[branch]=="stacked_lora": assert model.active_adapters==TASKS[:TASKS.index(task)+1]
        params=[p for p in model.parameters() if p.requires_grad]
        head_before=model.heads[task].weight.detach().clone()
        loader=run.make_loader(dataset,tokenizer,args,True,seed)
        optimizer=torch.optim.AdamW(params,lr=args.learning_rate,weight_decay=args.weight_decay)
        steps=len(loader)*args.epochs
        scheduler=run.get_linear_schedule_with_warmup(optimizer,int(steps*args.warmup_ratio),steps)
        torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.monotonic();total=seen=tokens_seen=0;model.train()
        print(f"[train:start] branch={branch} task={task} epochs={args.epochs} batches={len(loader)} dtype={next(model.parameters()).dtype}",flush=True)
        for epoch in range(args.epochs):
            epoch_start=time.monotonic()
            for batch_index,batch in enumerate(loader):
                labels=batch.pop("labels").to(device);inputs={k:v.to(device) for k,v in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                ce=torch.nn.functional.cross_entropy(model(task,**inputs),labels)
                penalty=model.orthogonal_penalty_effective(adapter,previous_adapters or []) if adapter else ce.new_zeros(())
                weight=run.scheduled_orthogonal_weight(args,epoch,batch_index,len(loader)) if adapter else 0.0
                loss=ce+weight*penalty
                loss_value=loss.item()
                if not math.isfinite(loss_value): raise RuntimeError("Nonfinite loss")
                loss.backward();optimizer.step();scheduler.step()
                total+=loss_value*labels.numel();seen+=labels.numel();tokens_seen+=inputs["attention_mask"].sum().item()
                if (batch_index+1)%50==0:
                    print(f"[train:step] branch={branch} task={task} epoch={epoch+1}/{args.epochs} batch={batch_index+1}/{len(loader)} loss={loss_value:.6f} ce={ce.item():.6f} orth={penalty.item():.6f} weight={weight:.6f}",flush=True)
                    write(directory/"progress.json",{"branch":branch,"task":task,"epoch":epoch+1,"batch":batch_index+1,"batches_per_epoch":len(loader),"elapsed_stage_seconds":time.monotonic()-started,"loss":loss_value})
            print(f"[train:epoch] branch={branch} task={task} epoch={epoch+1}/{args.epochs} seconds={time.monotonic()-epoch_start:.2f} cumulative_loss={total/seen:.6f}",flush=True)
        torch.cuda.synchronize();seconds=time.monotonic()-started
        assert all(p._version==v for p,v in frozen),"Frozen parameters changed"
        assert not torch.equal(head_before,model.heads[task].weight),"No classifier update"
        train_records.append({"task":task,"seconds":seconds,"examples":seen,"tokens":tokens_seen,"optimizer_steps":steps,
             "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
             "trainable_parameters":sum(p.numel() for p in params),"total_parameters":sum(p.numel() for p in model.parameters()),
             "adapter_parameters":sum(p.numel() for n,p in model.named_parameters() if ".adapters." in n),
             "encoder_dtype":str(next(model.encoder.parameters()).dtype),"frozen_parameters_unchanged":True})
        write(directory/"training_resources.json",train_records)
        return total/seen

    def evaluate(model,task,dataset,tokenizer,args,device):
        if METHODS[branch]=="stacked_lora": assert len(model.active_adapters)==len(train_records)
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        started=time.monotonic()
        with fp32(model): result=original_eval(model,task,dataset,tokenizer,args,device)
        torch.cuda.synchronize()
        assert all(math.isfinite(v) for v in result)
        eval_records.append({"after_task":train_records[-1]["task"],"eval_task":task,"examples":len(dataset),
            "accuracy":result[0],"loss":result[1],"dtype":"float32","seconds":time.monotonic()-started,
            "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,"peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,
            "active_adapters":list(model.active_adapters)})
        write(directory/"evaluation_resources.json",eval_records)
        return result

    def save_checkpoint(model,path,metadata):
        ensure_free(8, f"seed={args.seed}, checkpoint={path.name}: retain disk headroom")
        metadata.update(evaluation_dtype="float32",training_encoder_dtype="bfloat16",attention_backend="math_sdpa",
            model_repo=lock["model"]["repo"],model_revision=lock["model"]["revision"],data_manifest_sha256=sha(BASE/"data_manifest.json"),data_seed=42)
        if METHODS[branch]!="full": metadata["checkpoint_format"]="adapter_only_v1"
        started=time.monotonic();original_save(model,path,metadata)
        task=metadata["stage"]
        tokens=tokenizer([data[task][1][i]["text"] for i in range(8)],padding=True,truncation=True,max_length=256,return_tensors="pt")
        tokens={k:v.to("cuda") for k,v in tokens.items()}
        with fp32(model),torch.no_grad():
            model.eval();expected=model(task,**tokens).cpu()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            loaded,meta=ContinualClassifier.load_checkpoint(path)
            loaded.set_active_adapters(meta["adapters"]);loaded.to("cuda").float().eval()
            with torch.no_grad():actual=loaded(task,**tokens).cpu()
        torch.testing.assert_close(actual,expected,rtol=1e-4,atol=1e-4)
        assert torch.equal(actual.argmax(-1),expected.argmax(-1))
        del loaded;gc.collect();torch.cuda.empty_cache()
        save_records.append({"task":task,"checkpoint":str(path),"bytes":sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
            "seconds_including_reload":time.monotonic()-started,"reload_predictions_exact":True,"reload_max_logit_difference":(actual-expected).abs().max().item()})
        write(directory/"checkpoint_records.json",save_records)

    tokenizer=AutoTokenizer.from_pretrained(args.model_name,local_files_only=True)
    tokenizer.pad_token=tokenizer.eos_token;tokenizer.padding_side="right"
    run.train_stage=train;run.evaluate=evaluate;ContinualClassifier.save_checkpoint=save_checkpoint
    started=time.monotonic();run.seed_everything(args.seed)
    try:
        run.run_method(METHODS[branch],data,tokenizer,args,torch.device("cuda"))
        folder,_=paths(branch)
        rows=list(csv.DictReader((directory/folder/"results.csv").open()))
        assert len(rows)==21 and len(train_records)==6 and len(save_records)==6
        scores={(r["stage"],r["eval_task"]):float(r["accuracy"]) for r in rows}
        final=[scores[(TASKS[-1],t)] for t in TASKS]
        acquired=[scores[(t,t)]-scores[(TASKS[-1],t)] for t in TASKS[:-1]]
        best=[max(scores[(s,t)] for s in TASKS[i:])-scores[(TASKS[-1],t)] for i,t in enumerate(TASKS[:-1])]
        write(directory/"completed.json",{"passed":True,"seed":args.seed,"data_seed":42,"seconds":time.monotonic()-started,"final_accuracy":dict(zip(TASKS,final)),
             "final_average_accuracy":sum(final)/6,"forgetting_acquired":sum(acquired)/5,"forgetting_best":sum(best)/5,"bwt":-sum(acquired)/5})
        print("[branch:completed]",branch,flush=True)
    finally:
        run.train_stage=original_train;run.evaluate=original_eval;ContinualClassifier.save_checkpoint=original_save
        gc.collect();torch.cuda.empty_cache()


def main():
    global OUT, TRAINING_SEED
    parser=argparse.ArgumentParser();parser.add_argument("--mode",choices=["preflight","integration","formal"],required=True)
    parser.add_argument("--seed",type=int,choices=[42,43,44],default=42)
    cli=parser.parse_args();settings();assert torch.cuda.is_available()
    TRAINING_SEED=cli.seed
    OUT=BASE/f"formal_seed{TRAINING_SEED}"
    lock=json.loads((BASE/"source_lock.json").read_text())
    assert Path(lock["model"]["local_path"]).name==lock["model"]["revision"]
    if cli.mode=="formal":
        baseline=json.loads((BASE/"formal_seed42/run_manifest.json").read_text())
        assert sha(BASE/"data_manifest.json")==baseline["data_manifest_sha256"],"Frozen data manifest changed"
        assert lock==baseline["source_lock"],"Frozen source revisions changed"
        for relative in ["run_intruder_experiment.py","intruder_experiment/modeling.py"]:
            assert sha(ROOT/relative)==baseline["code_sha256"][relative],"Training/evaluation algorithm changed"
    data=load_data()
    if cli.mode=="preflight": preflight(data,lock);return
    gate=json.loads((BASE/"batch8_preflight.json").read_text())
    assert gate["all_passed"] and set(gate["branches"])==set(BRANCHES)
    if cli.mode=="integration":
        original_config=config

        def small_config(*args,**kwargs):
            result=original_config(*args,**kwargs)
            result.epochs=1;result.train_samples_per_task=16;result.eval_samples_per_task=16
            return result

        globals()["config"]=small_config
        small_data={t:tuple(ds.select(range(16)) for ds in pair) for t,pair in data.items()}
        report={}
        for branch in BRANCHES:
            with tempfile.TemporaryDirectory(prefix="formal-integration-",dir="/tmp") as temporary:
                OUT=Path(temporary)
                formal_branch(branch,small_data,lock)
                folder=OUT/branch
                completed=json.loads((folder/"completed.json").read_text())
                checkpoints=json.loads((folder/"checkpoint_records.json").read_text())
                assert completed["passed"] and len(checkpoints)==6
                report[branch]={"passed":True,"stages":6,"checkpoint_reload_checks":6,
                    "max_reload_logit_difference":max(r["reload_max_logit_difference"] for r in checkpoints)}
                suffix="" if TRAINING_SEED==42 else f"_seed{TRAINING_SEED}"
                write(BASE/f"formal_runner_integration{suffix}.json",report)
        print("[integration:passed]",json.dumps(report),flush=True)
        return
    integration=json.loads((BASE/"formal_runner_integration.json").read_text())
    assert set(integration)==set(BRANCHES) and all(r["passed"] for r in integration.values())
    if OUT.exists():
        raise RuntimeError(f"Existing run directory preserved: {OUT}")
    ensure_free(23.5,f"seed={TRAINING_SEED}: disk budget before starting four branches")
    OUT.mkdir()
    planned={b:run.config_dict(config(b,lock["model"]["local_path"],OUT/b,seed=TRAINING_SEED)) for b in BRANCHES}
    baseline_configs=json.loads((BASE/"formal_seed42/planned_configs.json").read_text())
    for branch in BRANCHES:
        changed={key for key in planned[branch] if planned[branch][key]!=baseline_configs[branch][key]}
        assert changed<= {"seed","output_dir"},f"Unexpected protocol changes: {changed}"
    differences={k for k in planned["stacked_no_orth"] if planned["stacked_no_orth"][k]!=planned["stacked_orth"][k]}
    assert differences=={"output_dir","orthogonal_penalty_weight"}
    write(OUT/"planned_configs.json",planned)
    manifest={"data_manifest_sha256":sha(BASE/"data_manifest.json"),"source_lock":lock,"seed":TRAINING_SEED,"data_seed":42,
        "git_commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "code_sha256":{str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),Path(__file__).with_name("disk_budget.py"),ROOT/"run_intruder_experiment.py",ROOT/"intruder_experiment/modeling.py"]},
        "branches":BRANCHES,"gpu":torch.cuda.get_device_name(0),"torch":torch.__version__,"cuda":torch.version.cuda,
        "preflight_sha256":sha(BASE/"batch8_preflight.json"),
        "integration_sha256":sha(BASE/"formal_runner_integration.json")}
    write(OUT/"run_manifest.json",manifest)
    snapshot=OUT/"code_snapshot"
    snapshot.mkdir(exist_ok=True)
    for relative in manifest["code_sha256"]:
        source=ROOT/relative
        shutil.copy2(source,snapshot/source.name)
    for branch in BRANCHES:
        write(OUT/"queue_status.json",{"current_branch":branch,"status":"running","order":BRANCHES})
        try:
            with (OUT/f"{branch}.log").open("a",buffering=1) as log:
                with contextlib.redirect_stdout(Tee(sys.stdout,log)),contextlib.redirect_stderr(Tee(sys.stderr,log)):
                    formal_branch(branch,data,lock)
        except Exception as error:
            write(OUT/"queue_status.json",{"current_branch":branch,"status":"failed","error":str(error),"order":BRANCHES})
            raise
    write(OUT/"queue_status.json",{"status":"completed","order":BRANCHES})
    print("[queue:completed]",flush=True)


if __name__=="__main__":
    main()
