"""Reclaim only explicitly disposable validation weights, never formal results."""
import json
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/continual_v1_20261215"
DISPOSABLE = [BASE/name for name in (
    "smoke_fused_sdpa_diagnostic", "smoke_math_bf16_diagnostic",
    "batch8_preflight_checkpoints", "smoke")]


def ensure_free(required_gib, reason):
    history_file = BASE/"disk_cleanup.json"
    history = json.loads(history_file.read_text()) if history_file.exists() else []
    before = shutil.disk_usage(ROOT).free
    removed = []
    for directory in DISPOSABLE:
        if shutil.disk_usage(ROOT).free >= required_gib*2**30:
            break
        if directory.is_symlink() or not directory.resolve().is_relative_to(BASE.resolve()):
            continue
        for path in sorted(directory.rglob("model.pt")):
            if shutil.disk_usage(ROOT).free >= required_gib*2**30:
                break
            if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):
                continue
            record = {"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                      "path":str(path), "bytes":path.stat().st_size, "reason":reason}
            path.unlink()
            removed.append(record)
            history.append(record)
            temporary = history_file.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(history,indent=2)+"\n")
            temporary.replace(history_file)
            print("[disk:cleanup]",json.dumps(record),flush=True)
    after = shutil.disk_usage(ROOT).free
    if after < required_gib*2**30:
        raise RuntimeError(f"Need {required_gib:.2f} GiB free; only {after/2**30:.2f} GiB available after disposable cleanup")
    return {"required_gib":required_gib,"before_gib":before/2**30,"after_gib":after/2**30,
            "reclaimed_gib":sum(r["bytes"] for r in removed)/2**30,"removed":removed}
