"""Monitor the two-seed supervisor queue without altering training state."""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"outputs/continual_v1_20261215"
QUEUE=BASE/"repeat_seeds43_44"


def read(path,default):
    return json.loads(path.read_text()) if path.exists() else default


while True:
    try:
        queue=read(QUEUE/"queue_status.json",{})
        seed=queue.get("current_seed")
        folder=BASE/f"formal_seed{seed}"
        child=read(folder/"queue_status.json",{})
        branch=child.get("current_branch")
        progress=read(folder/str(branch)/"progress.json",{})
        process=subprocess.run(["supervisorctl","status","continual_seed43_44"],capture_output=True,text=True).stdout.strip()
        gpu=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
        lines=Path("/var/log/portal/continual_seed43_44.log").read_text().splitlines()[-120:]
        errors=[line for line in lines if re.search(r"Traceback|RuntimeError|AssertionError|CUDA error|out of memory|nonfinite|Error:",line,re.I)]
        info={"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),"queue":queue,"seed":seed,
              "branch":branch,"progress":progress,"process":process,"gpu":gpu,
              "completed_runs":{str(s):[p.parent.name for p in (BASE/f"formal_seed{s}").glob("*/completed.json")] for s in [42,43,44]},
              "disk_free_gib":shutil.disk_usage(ROOT).free/2**30,"cleanup_count":len(read(BASE/"disk_cleanup.json",[])),"errors":errors}
        print(json.dumps(info),flush=True)
        if queue.get("status") in ["completed","failed"] or "RUNNING" not in process:
            break
    except Exception as error:
        print("WATCH_ERROR",repr(error),flush=True)
    if "--once" in sys.argv:
        break
    time.sleep(45)
