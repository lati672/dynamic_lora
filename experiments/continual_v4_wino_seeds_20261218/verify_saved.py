"""Independently finish the interrupted hash pass, preserving original status."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/"outputs"/HERE.name


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_saved():
    meta=json.loads((OUT/"end.json").read_text())
    fixed=(HERE/"run_wino.py").read_bytes()
    old=fixed.replace(b'OUT / r["file"]',b'OUT[r["file"]]')
    assert fixed!=old and sha(old)==meta["code"]
    assert meta["status"]=="failed" and meta["task_rows"]==12
    assert "OUT[r[" in meta["error"] and "TypeError: 'PosixPath' object is not subscriptable" in meta["error"]
    assert set(meta["runs"])=={"43","44"} and all(r["restored"] for r in meta["runs"].values())
    with (OUT/"metrics.csv").open() as f:
        rows=list(csv.DictReader(f))
    expected={f"O2_{s}_{o}_{p}.npz" for s in (43,44) for o in ("original","swapped") for p in (100,0,10)}
    assert len(rows)==12 and {r["file"] for r in rows}==expected
    assert {f.name for f in OUT.glob("*.npz")}==expected
    for r in rows:
        assert r["file"]==f'O2_{r["seed"]}_{r["order"]}_{r["keep_pct"]}.npz'
        assert int(r["n"])==1000 and sha((OUT / r["file"]).read_bytes())==r["sha256"]
    return dict(status="hashes_verified",verified_predictions=12000,files=len(rows),
                original_script=meta["code"],fixed_script=sha(fixed),
                original_status=sha((OUT/"end.json").read_bytes()),
                metrics=sha((OUT/"metrics.csv").read_bytes()))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    result=verify_saved()
    (OUT/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
