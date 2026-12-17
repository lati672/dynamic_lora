"""Compare old and new evaluators without editing the frozen queue, models or data."""
import sys, time, json, gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"continual_v3_20261217"))
from common import *
from diagnose import Inputs, load, verify_frozen, pack, metrics
import formal
from dynamic_lora import run_intruder_experiment as runner
from transformers import AutoTokenizer
import numpy as np
import torch.nn.functional as F

run=("O1",STACK,43)
task="mnli"
stage=3
dest=ROOT/"outputs/diagnose_mnli_20261217"
dest.mkdir(exist_ok=True)
path=ck_path(*run,stage)
meta=read(path/"metadata.json")
d=branch_dir(*run)
ref=next(x for x in read(d/"evaluation_resources.json") if x["after_task"]=="siqa" and x["eval_task"]==task)
args=formal.config(STACK,str(score.BASE),dest,seed=43)
seq=meta["adapters"]

def compare(a,b):
    delta=(a-b).abs()
    return {"max":float(delta.max()),"equal":torch.equal(a,b),
            "flips":(a.argmax(-1)!=b.argmax(-1)).nonzero().flatten().tolist(),
            "close":torch.allclose(a,b,rtol=1e-4,atol=1e-4)}

def original_model():
    runner.seed_everything(43)
    m=score.ContinualClassifier(meta["model_name"],meta["task_labels"])
    m.install_lora(meta["target_modules"],32,32,0.05)
    m.to("cuda")
    for name in seq:
        m.add_adapter(name)
    m.set_active_adapters(seq)
    m.set_trainable(seq[-1],seq[-1])
    state=torch.load(path/"model.pt",map_location="cpu",weights_only=True)
    assert set(state)=={k for k in m.state_dict() if m._adapter_checkpoint_key(k)}
    incompatible=m.load_state_dict(state,strict=False)
    assert not incompatible.unexpected_keys
    m.eval()
    return m

def original_eval(m,ds,tok):
    rows=[]
    h=m.register_forward_hook(lambda _,args,out:rows.append(out.detach().cpu()))
    try:
        with formal.fp32(m):
            acc,loss=runner.evaluate(m,task,ds,tok,args,torch.device("cuda"))
    finally:
        h.remove()
    return torch.cat(rows),dict(accuracy=acc,loss=loss)

def main():
    docs,fp=score.setup()
    sig=read(A/"per_document_nll/stacked_no_orth_43_siqa.json")["signature"]
    assert sig["checkpoint"]==sha(path/"model.pt") and sig["metadata"]==sha(path/"metadata.json")
    assert sig["base"]==fp["base"] and sig["config"]==fp["config"]
    manifest=read(V1/"formal_seed43/run_manifest.json")
    for name,digest in manifest["code_sha256"].items():
        assert sha(ROOT/name)==digest,name
    assert manifest["data_manifest_sha256"]==sha(V1/"data_manifest.json")
    info=dict(sha=sig["checkpoint"],reference=ref,versions=[str(torch.__version__),torch.version.cuda],
              frozen=verify_frozen(ck_path(*run,2),path,seq[:-1]),tests={})
    print("HASH AND FROZEN OK",info)
    data=Inputs()
    y=data.y[task]
    ds=formal.load_data()[task][1]
    tok=AutoTokenizer.from_pretrained(score.BASE,local_files_only=True)
    tok.pad_token=tok.eos_token
    tok.padding_side="right"
    batches=data.batches[task,"eval"]
    for i,batch in enumerate(runner.make_loader(ds,tok,args,False,43)):
        assert torch.equal(batch.pop("labels"),y[i*8:i*8+8])
        assert all(torch.equal(t,batches[i][k].cpu()) for k,t in batch.items())
    assert i+1==len(batches)==125
    info["token_batches_identical"]=125
    logits={}
    def add(name,x,extra=None):
        assert x.shape==(1000,3) and torch.isfinite(x).all()
        logits[name]=x
        base=logits["v3"]
        s=metrics(x,y,base)
        top=x.topk(2,dim=1).values
        margins=top[:,0]-top[:,1]
        ids=torch.argsort(margins)[:4].tolist()
        row=dict(correct=int((x.argmax(-1)==y).sum()),loss=s["nll"],vs_v3=compare(x,base),
                 min_margins=[[i,int(data.index[task][i]),float(margins[i]),int(y[i]),x[i].tolist()] for i in ids],
                 original_eval=extra)
        info["tests"][name]=row
        print(name,row["correct"],row["loss"],row["vs_v3"],row["min_margins"][:2],extra,flush=True)
        pack(dest/"logits.npz",y=y,index=data.index[task],**logits)
        write(dest/"replay.json",info)
    with torch.inference_mode():
        m=load(*run,3)
        add("v3",data.run(m,task))
        add("v3_repeat",data.run(m,task))
        del m
    gc.collect()
    torch.cuda.empty_cache()
    m=load(*run,3)
    with torch.no_grad():
        add("reload_no_grad",data.run(m,task))
    add("reload_original_eval",*original_eval(m,ds,tok))
    native=original_model()
    with formal.fp32(native),torch.no_grad():
        state=m.state_dict()
        other=native.state_dict()
        assert set(state)==set(other)
        info["different_state"]=[k for k in state if not torch.equal(state[k],other[k])]
        info["buffers"]={k:float((v-dict(m.named_buffers())[k]).abs().max()) for k,v in native.named_buffers() if v.numel()}
        print("MODEL COMPARISON",info["different_state"][:10],info["buffers"])
        del state,other
    add("native_original_eval",*original_eval(native,ds,tok))
    with formal.fp32(native),torch.inference_mode():
        add("native_inference",data.run(native,task))
    with torch.no_grad():
        for name in ["v3","native_original_eval"]:
            x=logits[name]
            info["tests"][name]["gpu_argmax_diff"]=int((x.cuda().argmax(-1).cpu()!=x.argmax(-1)).sum())
        margin=logits["v3"].topk(2,dim=1).values
        close=((margin[:,0]-margin[:,1])<1e-4).nonzero().flatten().tolist()
        info["under_1e-4"]=close
        print("near ties",close)
        if len(close)<=8:
            info["shapes"]={}
            for i in close:
                b=batches[i//8]
                pos=i%8
                n=int(b["attention_mask"][pos].sum())
                shape={}
                for label,s,e,length in [("original",0,8,None),("one_padded",pos,pos+1,None),
                                         ("one",pos,pos+1,n),("half",pos//4*4,pos//4*4+4,None)]:
                    tokens={k:v[s:e,:length] for k,v in b.items()}
                    z=m(task,**tokens)[pos-s].cpu()
                    shape[label]=dict(logits=z.tolist(),pred=int(z.argmax()),gold=int(y[i]),
                                      delta=float((z-logits["v3"][i]).abs().max()))
                info["shapes"][str(i)]=shape
                print("SHAPES",i,shape)
    write(dest/"replay.json",info)
    print("complete")
if __name__=="__main__":
    main()
