"""Server-side dependent reporting step; survives client/SSH disconnection."""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"outputs/continual_v1_20261215"
OUT=BASE/"three_seed_summary"
OUT.mkdir(exist_ok=True)


def status(state,**fields):
    record={"status":state,"updated_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),**fields}
    path=OUT/"finalization_status.json"
    temporary=path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record,indent=2)+"\n")
    temporary.replace(path)


status("waiting",report=str(OUT/"SUMMARY.md"))
print("[report:waiting] waiting for both seeds and successful supervisor exit",flush=True)
while True:
    queue=json.loads((BASE/"repeat_seeds43_44/queue_status.json").read_text())
    if queue.get("status")=="failed":
        status("failed",reason="training_queue_failed",queue=queue)
        raise SystemExit(1)
    if queue.get("status")=="completed":
        process=subprocess.run(["supervisorctl","status","continual_seed43_44"],capture_output=True,text=True).stdout
        if "RUNNING" not in process and "STARTING" not in process:
            break
    status("waiting",current_seed=queue.get("current_seed"),completed_seeds=queue.get("completed_seeds",[]),report=str(OUT/"SUMMARY.md"))
    time.sleep(45)
status("auditing")
code=subprocess.call([str(ROOT/".venv/bin/python"),str(Path(__file__).with_name("aggregate_seeds.py"))],cwd=ROOT)
status("completed" if code==0 else "failed",exit_code=code,report=str(OUT/"SUMMARY.md"))
print(f"[report:finished] exit_code={code}",flush=True)
raise SystemExit(code)
