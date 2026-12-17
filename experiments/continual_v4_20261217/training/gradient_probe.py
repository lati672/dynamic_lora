"""Dry-run E losses on a non-zero QQP update. No optimiser, no evaluation labels."""
from contextlib import ExitStack
import fcntl
from pathlib import Path
import shutil
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import OUT, AutoTokenizer, batches, c, diag, read, train_rows, verify
from geometry import basis, random_basis

ARMS = ("E0", "E1", "E2", "E3", "E4")


@torch.no_grad()
def build_bases(model, layers, inputs):
    # Equal example weight. Pool valid inputs to avoid a rank-one common prompt suffix.
    cache = {name: [] for name in layers}
    def hook(name):
        def capture(module, args):
            x = args[0]
            cache[name].append((x.float()*mask).sum(1)/mask.sum(1))
        return capture
    with diag.without_new(model), ExitStack() as stack:
        for name, layer in layers.items():
            stack.enter_context(layer.register_forward_pre_hook(hook(name)))
        for batch in inputs:
            mask = batch["attention_mask"].unsqueeze(-1)
            model("mnli", **batch)
    bases = {k:{} for k in ARMS[2:]}
    coverage = {k:[] for k in bases}
    for name, layer in layers.items():
        x = torch.cat(cache.pop(name)).double()
        assert len(x) == 256
        # Right singular vectors via the smaller Gram matrix. Reject deficient rank.
        eig, left = torch.linalg.eigh(x @ x.T)
        if eig[-32] <= 1e-12*eig[-1]:
            raise ValueError(f"Rank below 32 at {name}")
        qx = (x.T @ left[:, -32:]) / eig[-32:].sqrt()
        q = basis(layer.adapters["mnli"]["A"].weight.detach().float())
        bases["E2"][name] = q
        bases["E3"][name] = qx.float()
        bases["E4"][name] = random_basis(q, f"E4-42-{name}")
        for k in bases:
            t = bases[k][name]
            assert t.shape[1] == 32 and not t.requires_grad
            torch.testing.assert_close(t.T@t, torch.eye(32, device=t.device), atol=1e-5,rtol=1e-5)
            coverage[k].append(((x@t.double()).square().sum()/x.square().sum()).item())
    return bases, {k:sum(v)/len(v) for k,v in coverage.items()}


def penalty(model, layers, bases, arm, previous):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "E0" or not previous:
        return next(model.parameters()).new_zeros((), dtype=torch.float32)
    if arm == "E1":
        return model.orthogonal_penalty_effective("qqp", previous)
    if previous != ["mnli"]:
        raise ValueError("Bases are defined for the MNLI to QQP window only")
    terms = []
    for name, layer in layers.items():
        a = layer.adapters["qqp"]["A"].weight.float()
        terms.append((a @ bases[arm][name]).square().sum() / (a.square().sum()+1e-12))
    return torch.stack(terms).mean()


def gradient(loss, params):
    if not loss.requires_grad:
        return torch.zeros(sum(p.numel() for p in params), device="cuda")
    grads = torch.autograd.grad(loss, params, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).flatten().float()
                      for p,g in zip(params,grads)])


def main():
    if not __debug__ or shutil.disk_usage(OUT).free < 8.1*2**30:
        raise RuntimeError("Check disk reserve and assertions")
    lock = (OUT/"pilot.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
    prior = read(OUT/"preflight/end.json")
    assert prior["status"] == "complete" and prior["inputs"] == verify()
    diag.formal.settings()
    diag.formal.run.seed_everything(42)
    tok = AutoTokenizer.from_pretrained(c.score.BASE, local_files_only=True)
    tok.pad_token, tok.padding_side = tok.eos_token, "right"
    model = diag.load("O1", c.STACK, 42, 1)
    layers = {n:m for n,m in model.encoder.named_modules() if hasattr(m,"adapters")
              and "qqp" in m.adapters}
    assert len(layers) == 64
    bases, coverage = build_bases(model, layers, batches(train_rows("mnli",256),tok)[0])
    model.encoder.bfloat16()
    for layer in layers.values():
        layer.dropout.p = .05  # Evaluation checkpoint loader disables dropout.
        assert layer.adapters["qqp"]["B"].weight.detach().norm() > 0
    model.set_trainable("qqp", "qqp")
    model.train()
    assert model.active_adapters == ["mnli", "qqp"]
    for name,p in model.named_parameters():
        assert p.requires_grad == (".adapters.qqp." in name or name.startswith("heads.qqp."))
    versions = [p._version for p in model.parameters()]
    params = [layer.adapters["qqp"][k].weight for layer in layers.values() for k in ("A","B")]
    xs,y = batches(train_rows("qqp",8), tok)
    ce = F.cross_entropy(model("qqp",**xs[0]), y.cuda())
    g = gradient(ce, params)
    assert torch.isfinite(g).all() and g.norm()>0
    outputs, previous = {}, []
    for arm in ARMS:
        assert penalty(model,layers,bases,arm,[]).item() == 0
        raw = penalty(model,layers,bases,arm,["mnli"])
        h = gradient(raw, params)
        assert torch.isfinite(h).all() and torch.isfinite(raw)
        if arm != "E0":
            assert h.norm() > 0 and all(not torch.equal(h,t) for t in previous)
            previous.append(h)
        else:
            assert h.norm() == 0
        weight = 0 if arm=="E0" else .03
        outputs[arm] = dict(raw=raw.item(), weighted=weight*raw.item(),
            gradient_ratio=(weight*h.norm()/g.norm()).item(),
            cosine=F.cosine_similarity(h,g,dim=0).item() if arm != "E0" else None)
    assert versions == [p._version for p in model.parameters()]
    result = dict(status="complete", utc=c.utc(), code=c.sha(Path(__file__)), ce=ce.item(),
                  arms=outputs, calibration_coverage=coverage, optimizer_steps=0,
                  layers_projections=len(layers), mnli_train=256, qqp_train=8,
                  activation="mean valid token per example, uncentered",
                  unique_final_token_ids=int(torch.unique(torch.cat([
                      x["input_ids"].gather(1, x["attention_mask"].sum(1,keepdim=True)-1)
                      for x in batches(train_rows("mnli",256),tok)[0]])).numel()),
                  peak_gib=torch.cuda.max_memory_allocated()/2**30)
    c.write(OUT/"gradient_probe.json", result)
    print(result)


if __name__ == "__main__":
    main()
