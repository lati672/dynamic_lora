"""Run seeds 43 and 44 sequentially, preserving seed-42 data and results."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from disk_budget import ensure_free

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"outputs/continual_v1_20261215"
OUT=BASE/"repeat_seeds43_44"
SEEDS=[43,44]


def write(name,value):
    target=OUT/name
    temporary=target.with_suffix(target.suffix+".tmp")
    temporary.write_text(json.dumps(value,indent=2)+"\n")
    temporary.replace(target)


def main():
    if OUT.exists() or any((BASE/f"formal_seed{seed}").exists() for seed in SEEDS):
        raise RuntimeError("Existing repeat-run outputs preserved; inspect before restarting")
    baseline=json.loads((BASE/"formal_seed42/run_manifest.json").read_text())
    data_hash=hashlib.sha256((BASE/"data_manifest.json").read_bytes()).hexdigest()
    assert data_hash==baseline["data_manifest_sha256"]
    expected=sum(float(row["all_stage_checkpoint_gib"]) for row in csv.DictReader((BASE/"formal_seed42/summary.csv").open()))
    OUT.mkdir()
    write("plan.json",{"seeds":SEEDS,"data_seed":42,"data_manifest_sha256":data_hash,
          "expected_checkpoint_gib_per_seed":expected,"reserved_free_gib":8,
          "branches":["full","single","stacked_no_orth","stacked_orth"],
          "baseline_source_lock":baseline["source_lock"],"started_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
    template=json.loads((BASE/"formal_seed42/planned_configs.json").read_text())
    write("planned_configs.json",{str(seed):{branch:dict(values,seed=seed,output_dir=str(BASE/f"formal_seed{seed}"/branch))
          for branch,values in template.items()} for seed in SEEDS})
    snapshot=OUT/"code_snapshot"
    snapshot.mkdir()
    for path in [Path(__file__),Path(__file__).with_name("disk_budget.py"),Path(__file__).with_name("formal.py")]:
        (snapshot/path.name).write_bytes(path.read_bytes())
    completed=[]
    current=None
    try:
        write("disk_budget.json",ensure_free(max(40,2*expected+8),"two-seed queue: reserve checkpoints and 8 GiB headroom"))
        for index,seed in enumerate(SEEDS):
            current=seed
            ensure_free(max(23.5,(len(SEEDS)-index)*expected+8),f"before training seed {seed}")
            write("queue_status.json",{"status":"running","current_seed":seed,
                  "completed_seeds":completed,"queued_seeds":SEEDS[index+1:]})
            print(f"[seed:start] seed={seed} data_seed=42",flush=True)
            command=[str(ROOT/".venv/bin/python"),str(Path(__file__).with_name("formal.py")),"--mode","formal","--seed",str(seed)]
            environment=dict(os.environ,PYTHONUNBUFFERED="1")
            started=time.monotonic()
            started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())
            with (OUT/f"seed{seed}.log").open("x",buffering=1) as log:
                process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                for line in process.stdout:
                    print(line,end="",flush=True)
                    log.write(line)
                code=process.wait()
            write(f"seed{seed}_execution.json",{"seed":seed,"exit_code":code,"started_utc":started_utc,
                  "finished_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"wall_seconds":time.monotonic()-started})
            if code:
                raise RuntimeError(f"seed {seed} exited with code {code}; see seed{seed}.log")
            folder=BASE/f"formal_seed{seed}"
            manifest=json.loads((folder/"run_manifest.json").read_text())
            assert manifest["seed"]==seed and manifest["data_seed"]==42
            assert manifest["data_manifest_sha256"]==data_hash
            assert json.loads((folder/"queue_status.json").read_text())["status"]=="completed"
            for branch in baseline["branches"]:
                result=json.loads((folder/branch/"completed.json").read_text())
                assert result["passed"] and result["seed"]==seed
            completed.append(seed)
            print(f"[seed:completed] seed={seed}",flush=True)
        write("queue_status.json",{"status":"completed","completed_seeds":completed,"queued_seeds":[]})
        print("[repeat:completed] seeds=43,44",flush=True)
    except Exception as error:
        write("queue_status.json",{"status":"failed","current_seed":current,"completed_seeds":completed,"error":str(error)})
        raise


if __name__=="__main__":
    main()
