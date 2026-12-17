"""Read-only training monitoring, with user-authorized disposable-weight cleanup."""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/continual_v1_20261215"
RUN = BASE / "formal_seed42"
CLEANUP = BASE / "disk_cleanup.json"
DISPOSABLE = [BASE / name for name in ["smoke_fused_sdpa_diagnostic", "smoke_math_bf16_diagnostic", "smoke"]]


def cleanup_if_needed():
    if shutil.disk_usage(ROOT).free >= 20 * 2**30:
        return []
    history = json.loads(CLEANUP.read_text()) if CLEANUP.exists() else []
    deleted = []
    for directory in DISPOSABLE:
        for path in sorted(directory.rglob("model.pt")):
            if shutil.disk_usage(ROOT).free >= 24 * 2**30:
                break
            # Never follow symlinks out of the explicitly disposable folders.
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                continue
            record = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()), "path": str(path),
                      "bytes": path.stat().st_size, "reason": "free disk below 20 GiB; disposable validation weight"}
            path.unlink()
            deleted.append(record)
            history.append(record)
            CLEANUP.write_text(json.dumps(history,indent=2)+"\n")
        if shutil.disk_usage(ROOT).free >= 24 * 2**30:
            break
    return deleted


while True:
    try:
        deleted = cleanup_if_needed()
        queue = json.loads((RUN / "queue_status.json").read_text())
        branch = queue.get("current_branch")
        progress_file = RUN / str(branch) / "progress.json"
        process = subprocess.run(["supervisorctl","status","continual_seed42"],capture_output=True,text=True).stdout.strip()
        gpu = subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,memory.total","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
        log_lines = Path("/var/log/portal/continual_seed42.log").read_text().splitlines()[-60:]
        errors = [l for l in log_lines if re.search(r"Traceback|RuntimeError|AssertionError|CUDA error|out of memory|nonfinite|Error:",l,re.I)]
        info = {"utc":time.strftime("%H:%M:%S",time.gmtime()), "queue":queue,
                "completed":[p.parent.name for p in RUN.glob("*/completed.json")],
                "progress":json.loads(progress_file.read_text()) if progress_file.exists() else {},
                "process":process,"gpu":gpu,"disk_free_gib":shutil.disk_usage(ROOT).free/2**30,
                "deleted":deleted,"errors":errors}
        print(json.dumps(info),flush=True)
        if queue.get("status") in ["completed","failed"] or "RUNNING" not in process:
            print("WATCH_FINISHED",flush=True)
            break
    except Exception as error:
        print("WATCH_ERROR",repr(error),flush=True)
    if "--once" in sys.argv:
        break
    time.sleep(45)
