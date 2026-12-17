"""Score immutable v1 and rank-192 checkpoints against one Dolma probe."""
import csv
import gc
import math
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from probe_cache import D, V1, ROOT, DATA, MODEL, read, write, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from dynamic_lora.eval_all_dolma import projected_nll, ContinualClassifier

TASKS = ["mnli","qqp","sst2","siqa","winogrande","fever"]
BASE = Path(read(V1/"source_lock.json")["model"]["local_path"])


def save_csv(path, rows):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def validate(row):
    b, seed, i = row["branch"], row["seed"], int(row["stage_index"])
    p = Path(row["expected_path"])
    if b == "base":
        assert p == BASE and BASE.name == MODEL and i == -1
        return
    source = p.parents[1]
    assert source.name == b and source.parent.name == f"formal_seed{seed}"
    records = read(source/"checkpoint_records.json")
    assert len(records) == 6 and records[i]["checkpoint"] == str(p)
    assert records[i]["reload_predictions_exact"] and (p/"model.pt").stat().st_size > 0
    meta = read(p/"metadata.json")
    assert meta["model_revision"] == MODEL and Path(meta["model_name"]) == BASE
    assert meta["data_manifest_sha256"] == DATA and meta["data_seed"] == 42
    assert meta["seed"] == int(seed) and i == meta["stage_index"]
    assert meta["task_sequence"] == TASKS and meta["stage"] == TASKS[i] == row["stage"]
    assert meta["method"] == ("full" if b=="full" else "stacked_lora" if b.startswith("stacked") else "single_lora")
    assert meta["adapters"] == (row["expected_adapters"].split("|") if row["expected_adapters"] else [])
    assert meta["adapter_eval_mode"] == "all" and meta["orthogonal_penalty_weight"] == (0.03 if b=="stacked_orth" else 0)
    if b != "full":
        assert meta["lora_rank"] == meta["lora_alpha"] == (192 if b=="single192" else 32)
        assert meta["checkpoint_format"] == "adapter_only_v1"


def tensors(r):
    return tuple(torch.tensor([r[k]], device="cuda") for k in ("ids","mask"))


def loss(encoder, x, mask, chunk=64):
    h = encoder(input_ids=x, attention_mask=mask, use_cache=False).last_hidden_state
    val, n = projected_nll(h, encoder.get_input_embeddings().weight, x, mask, chunk)
    assert math.isfinite(val) and n > 0
    return val, n


def sanity(model, encoder, doc, base):
    x, mask = tensors(doc)
    x, mask = x[:,:32], mask[:,:32]
    value, n = loss(encoder, x, mask)
    padded, m = loss(encoder, torch.nn.functional.pad(x,(0,5)),torch.nn.functional.pad(mask,(0,5)),7)
    assert n == m and abs(value/n-padded/m) <= 1e-4
    if base:
        assert model.config.tie_word_embeddings
        assert model.get_output_embeddings().weight.data_ptr() == encoder.get_input_embeddings().weight.data_ptr()
        ref = model(input_ids=x,attention_mask=mask,labels=x,use_cache=False).loss.item()
        assert abs(ref-value/n) <= 1e-4
    return value/n


@torch.inference_mode()
def measure(row, docs, fingerprint, a0=False):
    path, b = Path(row["expected_path"]), row["branch"]
    name = f'{b}_{row["seed"]}_{row["stage"]}'
    dest = D/("smoke" if a0 else "per_document_nll")/(name+".json")
    signature = dict(row=row, **fingerprint)
    if b != "base":
        signature.update(checkpoint=sha(path/"model.pt"), metadata=sha(path/"metadata.json"))
    if dest.exists():
        obj = read(dest)
        assert obj["signature"] == signature
    else:
        print("EVAL", "A0" if a0 else row["phase"], name, flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        if b == "base":
            model = AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32)
            encoder = model.get_decoder()
        else:
            model, meta = ContinualClassifier.load_checkpoint(path)
            model.set_active_adapters(meta["adapters"])
            assert list(model.active_adapters) == meta["adapters"]
            encoder = model.encoder
        model.to("cuda").float().eval()
        torch.cuda.synchronize()
        loaded = time.monotonic()
        check = sanity(model,encoder,max(docs[:16],key=lambda r:len(r["ids"])),b=="base")
        t = time.monotonic()
        scores = []
        for j, doc in enumerate(docs, 1):
            val,n = loss(encoder,*tensors(doc))
            assert n == len(doc["ids"])-1
            scores.append([val,n])
            if j % 250 == 0:
                print(name,j,len(docs),flush=True)
        obj = dict(signature=signature, scores=scores, sanity_nll=check,
                   seconds=time.monotonic()-start,load_s=loaded-start,eval_s=time.monotonic()-t,
                   peak_gib=torch.cuda.max_memory_allocated()/2**30)
        write(dest,obj)
    assert len(obj["scores"]) == len(docs)
    assert all(math.isfinite(v) and n==len(r["ids"])-1 for (v,n),r in zip(obj["scores"],docs))
    count = sum(n for v,n in obj["scores"])
    nll = math.fsum(v for v,n in obj["scores"])/count
    result = dict(**row,tokens=count,nll=nll,ppl=math.exp(nll), **{k:obj[k] for k in ("seconds","peak_gib","load_s","eval_s","sanity_nll")})
    print("SCORED",name,count,nll,result["ppl"],result["seconds"],flush=True)
    return result


def setup():
    assert torch.cuda.is_available() and __debug__
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    cache = read(D/"cache_manifest.json")
    assert cache["tokens_sha256"] == sha(D/"tokens.json")
    assert cache["excluded_sha256"] == sha(D/"reconstructed.json")
    docs = read(D/"tokens.json")
    assert len(docs)==1000 and cache["N"]==sum(len(d["ids"])-1 for d in docs)
    assert all(len(r["ids"])<=1024 and r["mask"]==[1]*len(r["ids"]) for r in docs)
    assert len({r["sha256"] for r in docs})==1000
    training = read(D/"reconstructed.json")
    assert len(training)==20000
    assert not ({h for _,h in training}&{r["sha256"] for r in docs})
    assert not ({k for k,_ in training if k}&{r["id"] for r in docs if r["id"]})
    assert sha(V1/"data_manifest.json")==DATA
    weights = {p.name:sha(p) for p in BASE.glob("*.safetensors")}
    assert weights
    fp = dict(cache=sha(D/"cache_manifest.json"),base=weights,config=sha(BASE/"config.json"),
              code={p.name:sha(p) for p in (Path(__file__),ROOT/"eval_all_dolma.py",ROOT/"intruder_experiment/modeling.py")})
    return docs, fp


def summarize(rows):
    base = rows[0]["nll"]
    final = {}
    for r in rows:
        r["delta_base"] = r["nll"]-base
        r["relative_ppl_pct"] = 100*math.expm1(r["delta_base"])
        if r["stage"]=="fever":
            final[r["branch"],int(r["seed"])] = r
    save_csv(D/"per_checkpoint.csv",rows)
    pairs = []
    for left,right in [("stacked_no_orth","single"),("stacked_orth","stacked_no_orth")]:
        for s in (42,43,44):
            diff = final[left,s]["nll"]-final[right,s]["nll"]
            pairs.append(dict(left=left,right=right,seed=s,delta_nll=diff,relative_ppl_pct=100*math.expm1(diff)))
    save_csv(D/"paired_effects.csv",pairs)
    with (V1/"three_seed_summary/per_seed_metrics.csv").open() as f:
        joint = [{**r,**final[r["branch"],int(r["seed"])]} for r in csv.DictReader(f)]
    assert len(joint)==12
    save_csv(D/"joint.csv",joint)


def main():
    docs,fp = setup()
    with (HERE/"dolma_plan.csv").open() as f:
        plan = list(csv.DictReader(f))
    assert len({r["expected_path"] for r in plan}) == len(plan) == 73
    for row in plan:
        validate(row)
    print("Validated 73 paths",flush=True)
    smoke = [measure(r,docs[:16],fp,True) for r in plan[:13] if r["seed"] in ("","42")]
    assert len(smoke)==5
    N = sum(len(d["ids"])-1 for d in docs)
    eta = sum((1 if r["branch"]=="base" else 3)*(r["load_s"]+r["eval_s"]*N/r["tokens"]) for r in smoke)
    save_csv(D/"smoke.csv",smoke)
    print("A0 passed, A1 estimated seconds",eta,flush=True)
    rows = []
    for row in plan:
        result = measure(row,docs,fp)
        assert result["tokens"] == N
        rows.append(result)
        if len(rows)<=13 and row["seed"] in ("","42"):
            test=next(r for r in smoke if r["branch"]==row["branch"])
            assert abs(test["sanity_nll"]-result["sanity_nll"])<=1e-4
        if len(rows) in (13,73):
            summarize(rows)
        write(D/"progress.json",dict(phase=row["phase"],done=len(rows),last=result,N=N))
    write(D/"complete.json",dict(count=len(rows),N=N,cache=fp["cache"],csv=sha(D/"per_checkpoint.csv")))
    print("A COMPLETE",flush=True)


if __name__=="__main__":
    main()
