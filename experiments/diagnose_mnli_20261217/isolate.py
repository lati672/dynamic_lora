"""Independent, quarantined reproduction of the interrupted observation only.

The original queue, thresholds, baseline cache and historical records are untouched.
The one known discrepancy must pass every check below before a D1 probe runs.
"""
from replay import *
import diagnose

test_key=(*run,stage,task)
folder=dest/"isolated_event"
folder.mkdir(exist_ok=True)

@torch.inference_mode()
def main():
    prior=read(dest/"replay.json")
    assert prior["sha"]==sha(path/"model.pt") and prior["reference"]==ref
    assert prior["different_state"]==[] and not any(prior["buffers"].values())
    assert prior["token_batches_identical"]==125
    assert ref["accuracy"]==0.794 and ref["examples"]==1000
    assert all(z["vs_v3"]["equal"] for z in prior["tests"].values())
    score.setup()
    data=Inputs()
    y=data.y[task]
    with np.load(dest/"logits.npz",allow_pickle=False) as z:
        replay=torch.from_numpy(z["v3"])
        assert torch.equal(y,torch.from_numpy(z["y"])) and np.array_equal(data.index[task],z["index"])
    m=load(*run,stage)
    orig=data.run(m,task)
    assert torch.equal(replay,orig)
    assert int((orig.argmax(1)==y).sum())==795
    gap=orig.topk(2,dim=1).values
    gaps=gap[:,0]-gap[:,1]
    ids=(gaps<1e-4).nonzero().flatten().tolist()
    assert len(ids)==1
    idx=ids[0]
    assert idx==931 and int(data.index[task][idx])==5900
    result=dict(key=test_key,checkpoint=prior["sha"],ref=ref,index=idx,source_index=int(data.index[task][idx]),
                gap=float(gaps[idx]),second_margin=float(gaps.sort().values[1]),gold=int(y[idx]))
    def save():
        write(dest/"isolation.json",result)
    def compare_to_orig(label,logits):
        test=compare(logits,orig)
        test.update(metrics(logits,y,orig))
        test["logits_at_tie"]=logits[idx].tolist()
        result[label]=test
        print(label,test,flush=True)
        save()
    compare_to_orig("canonical",orig)
    # A later stacked checkpoint contains the same frozen prefix. No task-specific
    # routing or removal is used in the primary evaluation.
    result["next_frozen"]=verify_frozen(path,ck_path(*run,4),seq)
    later=load(*run,4)
    later.set_active_adapters(seq)
    prefix=data.run(later,task)
    compare_to_orig("later_prefix",prefix)
    diagnose.check_logits(orig,prefix)
    del later
    # Isolate only the batch dimension. Preserve original padding and masks for
    # all 1,000 samples, no new tokenization and no selection by test label.
    serial=[]
    for i,b in enumerate(data.batches[task,"eval"]):
        serial.append(torch.cat([m(task,**{k:v[r:r+1] for k,v in b.items()})
                                 for r in range(b["input_ids"].size(0))]).cpu())
        if (i+1)%25==0:
            print("SERIAL",8*(i+1),flush=True)
    serial=torch.cat(serial)
    compare_to_orig("serial_same_padding",serial)
    pack(dest/"crosscheck.npz",canonical=orig,prefix=prefix,serial=serial,labels=y,source_index=data.index[task])
    torch.testing.assert_close(serial,orig,rtol=1e-4,atol=1e-4)
    assert result["serial_same_padding"]["flips"]==[idx]
    assert int((serial.argmax(1)==y).sum())==794
    assert abs(result["canonical"]["nll"]-ref["loss"])<1e-6
    assert abs(result["serial_same_padding"]["nll"]-ref["loss"])<1e-4
    assert float(gaps.sort().values[1])>2*result["serial_same_padding"]["max"]
    result["controlled_flip_passed"]=True
    save()
    del m
    print("isolated test of the previously interrupted event",flush=True)
    # Only the explicitly identified cell gets the already verified replay as
    # a diagnostic reference. All official acceptance tests remain in place.
    class IsolatedReplay(Inputs):
        def confirm(self,order,b,seed,j,task,logits):
            if (order,b,seed,j,task)!=test_key:
                return super().confirm(order,b,seed,j,task,logits)
            assert result["controlled_flip_passed"] and torch.equal(logits,orig)
            assert torch.equal(self.y[task],y) and np.array_equal(self.index[task],data.index[task])
            return result["canonical"]["accuracy_pct"]
    checked=IsolatedReplay()
    diagnose.OUT=folder
    rec=diagnose.evaluate_pair(checked,test_key)
    rec=diagnose.read_item(test_key,"core")
    result["event"]=dict(seconds=rec["seconds"],checksum=rec["sha"],off_max_error=rec["off_max_error"],
                         frozen=rec["frozen_keys"],modes={k:[v["old"]["accuracy_pct"],v["new"]["accuracy_pct"]]
                         for k,v in rec["modes"].items()},geometry_rows=len(rec["geometry"]))
    assert set(rec["modes"])==set(["full","off"]+diagnose.MODES)
    assert len(rec["geometry"])==128
    result["event"]["status"]="diagnostic_only"
    save()
    print("EVENT PASSED",result["event"])

if __name__=="__main__":
    main()
