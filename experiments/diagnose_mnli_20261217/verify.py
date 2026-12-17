"""Verify the small copied diagnostic bundle offline using only NumPy."""
import hashlib
import json
from pathlib import Path

import numpy as np

d=Path(__file__).resolve().parent/"evidence"
event=d/"isolated_event/D1/O1/stacked_no_orth/43/3_mnli_to_siqa/core.npz"
iso=json.loads((d/"isolation.json").read_text())
history=json.loads((d/"replay.json").read_text())
assert iso["checkpoint"]==history["sha"] and iso["ref"]==history["reference"]
assert iso["event"]["status"]=="diagnostic_only"
assert hashlib.sha256(event.read_bytes()).hexdigest()==iso["event"]["checksum"]
with np.load(d/"logits.npz",allow_pickle=False) as x, \
     np.load(d/"crosscheck.npz",allow_pickle=False) as z, \
     np.load(event,allow_pickle=False) as ev:
    y=z["labels"]
    a=z["canonical"]
    b=z["serial"]
    assert a.shape==b.shape==(1000,3)
    assert np.array_equal(x["index"],z["source_index"]) and np.array_equal(x["y"],y)
    for k in history["tests"]:
        assert np.array_equal(x[k],a), k
    assert np.array_equal(a,z["prefix"]) and np.array_equal(ev["old_full"],a)
    assert np.array_equal(ev["old_y"],y) and np.array_equal(ev["old_idx"],z["source_index"])
    assert np.array_equal(ev["old_off"].argmax(1),ev["old_before"].argmax(1))
    np.testing.assert_allclose(ev["old_off"],ev["old_before"],rtol=1e-4,atol=1e-4)
    np.testing.assert_allclose(b,a,rtol=1e-4,atol=1e-4)
    diff=np.flatnonzero(a.argmax(1)!=b.argmax(1))
    assert diff.tolist()==[931] and z["source_index"][931]==5900
    assert int((a.argmax(1)==y).sum())==795 and int((b.argmax(1)==y).sum())==794
    for mode,acc in iso["event"]["modes"].items():
        for label,val in zip(("old","new"),acc):
            assert abs(float((ev[label+"_"+mode].argmax(1)==ev[label+"_y"]).mean()*100)-val)<1e-8
    print("Verified: 6 canonical replays, same frozen prefix, one controlled flip, 7 interventions")
    for t in (a,b):
        u=t.astype(np.float64)
        v=np.logaddexp.reduce(u,axis=1)-u[np.arange(len(y)),y]
        print("correct",int((u.argmax(1)==y).sum()),"NLL",float(v.mean()),"tie logits",u[931])
    print("Max absolute logit shift",np.max(np.abs(a-b)))
