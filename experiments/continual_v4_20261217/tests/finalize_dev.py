"""Recover only the V1 summarize import collision, with all research outputs on the host."""
import fcntl
import hashlib
import json
import runpy
import time
from verify_dev import HERE, read, verify

out = HERE.parents[1]/"outputs"/HERE.name
dev = out/"dev"


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    lock = (out/"pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    original = read(dev/"end.json")
    assert original["status"] == "failed" and "ImportError" in original["error"]
    assert "continual_v1_20261215/summarize.py" in original["error"]
    assert original["inputs"] == read(out/"preflight/end.json")["inputs"]
    assert all(original["orders"][o]["restored"] and original["orders"][o]["conditions"] == 41
               for o in ("O1","O2"))
    assert len(list(dev.glob("*.npz"))) == 82
    for name, checksum in original["inputs"]["code"].items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == checksum
    backup = dev/"end.import-error.json"
    if not backup.exists():
        backup.write_bytes((dev/"end.json").read_bytes())
    assert read(backup) == original
    (dev/"pilot.py.orig").write_bytes((HERE/"pilot.py").read_bytes())
    screen = runpy.run_path(str(HERE/"summarize.py"))["summarize"](dev)
    if (dev/"screen.json").exists():
        assert read(dev/"screen.json") == screen
    else:
        write(dev/"screen.json", screen)
    meta = {k:v for k,v in original.items() if k not in ("error","failed","status")}
    meta.update(status="complete", recovery=dict(original_status="failed",
                original_record=backup.name, failure_utc=original["failed"],
                action="Rebuild screen with explicit V4 module and audit saved predictions, no retraining"))
    audit = verify(dev, meta)
    write(dev/"verification.json", audit)
    meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    write(dev/"end.json", meta)
    print("Postprocessing and artifact verification complete")


if __name__ == "__main__":
    main()
