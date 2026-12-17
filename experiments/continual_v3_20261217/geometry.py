"""Intervene on a fresh, in-memory copy of the last adapter, in evaluation only."""
import hashlib
import re
from contextlib import contextmanager
import torch
from torch.nn.functional import linear

# All reported token RMS are per output coordinate. Norm, dot and cosine metrics
# use the actual scaled updates without materialising a dense base-size matrix.
def inner(a,b,c,d):
    return ((b.T @ d) * (a @ c.T)).sum()

def basis(a):
    q,r = torch.linalg.qr(a.T,mode="reduced")
    # Reject rank deficiency instead of interpreting QR completion as learned directions.
    s = torch.linalg.svdvals(r)
    assert s[-1] > max(a.shape)*torch.finfo(a.dtype).eps*s[0]
    return q

def random_basis(q, key):
    gen = torch.Generator(device=q.device)
    gen.manual_seed(int(hashlib.sha256(key.encode()).hexdigest()[:15],16))
    return torch.linalg.qr(torch.randn(q.shape,device=q.device,dtype=q.dtype,generator=gen),
                           mode="reduced")[0]

def stats(tensors,mask):
    # tensors [batch, length], last true token is used by the classification head.
    x = torch.stack(tensors,-1)
    last = (mask.sum(1)-1).view(-1,1,1).expand(-1,1,x.size(-1))
    return torch.stack(((x*mask.unsqueeze(-1)).sum((0,1)),x.gather(1,last).sum((0,1)))).double()

class Intervention:
    def __init__(self, model, old, new, draw=0):
        self.model, self.old, self.new = model,old,new
        self.layers = {}
        self.mask = None
        self.draw = draw
        for name,m in model.encoder.named_modules():
            if not hasattr(m,"adapters") or new not in m.adapters:
                continue
            depth = int(re.search(r"(?:layers|blocks|h)\.(\d+)\.",name).group(1))
            a0,b0 = (m.adapters[old][k].weight.detach() for k in ("A","B"))
            a,b = (m.adapters[new][k].weight.detach().clone() for k in ("A","B"))
            qo,qn = basis(a0),basis(a)
            qr = random_basis(qo, f"v3-{draw}-{name}-{old}-{new}")
            par = (a@qo)@qo.T
            rnd = (a@qr)@qr.T
            bn,bp = b*m.scale,b0*m.scale
            n1 = inner(a,bn,a,bn).clamp_min(0).sqrt()
            n0 = inner(a0,bp,a0,bp).clamp_min(0).sqrt()
            self.layers[name] = dict(module=m,depth=depth,proj=name.split(".")[-1],
                original=a,b=bn,q=qo,par=par,rnd=rnd,
                geom=torch.stack((n0,n1,inner(a,bn,a0,bp)/(n0*n1).clamp_min(1e-20),
                                  (qo.T@qn).square().sum()/qo.size(1))))
        assert self.layers and len(self.layers) == 4*model.encoder.config.num_hidden_layers
        self.depth = model.encoder.config.num_hidden_layers

    def check(self):
        for v in self.layers.values():
            q,a,b = v["q"],v["original"],v["b"]
            x = torch.linspace(-1,1,q.size(0)*3,device=q.device).reshape(3,-1)
            p = (x@q)@q.T
            torch.testing.assert_close(q.T@q,torch.eye(q.size(1),device=q.device),rtol=1e-4,atol=1e-5)
            torch.testing.assert_close((p@q)@q.T,p,rtol=1e-4,atol=1e-5)
            torch.testing.assert_close((p*x.flip(0)).sum(),(x*p.flip(0)).sum(),rtol=1e-4,atol=1e-5)
            u = linear(linear(x,a),b)
            inside = linear(linear(x,v["par"]),b)
            outside = linear(linear(x,a-v["par"]),b)
            torch.testing.assert_close(inside,linear(linear(p,a),b),rtol=1e-4,atol=1e-5)
            torch.testing.assert_close(u,inside+outside,rtol=1e-4,atol=1e-5)

    @contextmanager
    def observe(self, calibration):
        """Collect per-layer sums on the previous model's inputs, never store activations."""
        handles = []
        def hook(v):
            def observe_input(m,args):
                x,mask = args[0],self.mask
                assert x.shape[:2] == mask.shape
                def y(a):
                    return linear(linear(x,a),v["b"])
                def sq(z):
                    return z.square().sum(-1)
                u,p = y(v["original"]),y(v["par"])
                if calibration:
                    r = y(v["rnd"])
                    v["cal"] += torch.stack([(sq(z)*mask).sum() for z in (u,p,r)]).double()
                else:
                    residual = u-p
                    v["sum"] += stats([sq(x),sq(x@v["q"]),sq(u),sq(p),sq(residual),
                                       2*(p*residual).sum(-1)],mask)
            return observe_input
        try:
            for v in self.layers.values():
                v["cal" if calibration else "sum"] = v["b"].new_zeros(3 if calibration else (2,6),
                                                                        dtype=torch.float64)
                handles.append(v["module"].register_forward_pre_hook(hook(v)))
            yield
        finally:
            for handle in handles:
                handle.remove()
            self.mask = None

    def calibrate(self):
        for v in self.layers.values():
            u,p,r = v["cal"]
            # Equalize RMS on the same fixed training inputs, not on evaluation data.
            v["scale"] = (p/u.clamp_min(1e-30)).sqrt().float()
            v["rscale"] = (p/r.clamp_min(1e-30)).sqrt().float()
            v["effect"] = p.float()
        values = torch.stack([torch.stack([v[k] for k in ("scale","rscale","effect")])
                              for v in self.layers.values()])
        assert torch.isfinite(values).all()

    def export(self,ntokens,nexamples):
        rows = []
        for name,v in self.layers.items():
            oldnorm,newnorm,cos,overlap = v["geom"].tolist()
            for label,n,total in zip(["valid","last"],[ntokens,nexamples],v["sum"].tolist()):
                inp,cap,u,p,r,cross = total
                assert n>0 and abs(u-p-r-cross) <= 1e-5*max(u+p+r,1e-16)
                denom = n*v["b"].shape[0]
                rows.append(dict(layer=v["depth"],projection=v["proj"],scope=label,count=n,
                    input_coverage=cap/max(inp,1e-30),u_rms=(u/denom)**0.5,
                    inside_rms=(p/denom)**0.5,residual_rms=(r/denom)**0.5,cross_per_dim=cross/denom,
                    old_update_norm=oldnorm,new_update_norm=newnorm,cosine=cos,a_overlap=overlap,
                    scale=v["scale"].item(),random_scale=v["rscale"].item()))
        return rows

    @contextmanager
    def apply(self, mode, group="all"):
        """A' = A Q Q^T uses the live, possibly intervened input at every layer."""
        touched = []
        try:
            for v in self.layers.values():
                band = f"band{3*v['depth']//self.depth}"
                if group not in ("all", v["proj"], band, f"layer{v['depth']}"):
                    continue
                a = v["original"]
                if mode == "remove_residual":
                    new = v["par"]
                elif mode == "remove_inside":
                    new = a-v["par"]
                elif mode == "random":
                    new = v["rnd"]
                elif mode == "random_matched":
                    new = v["rnd"]*v["rscale"]
                elif mode == "scale":
                    new = a*v["scale"]
                else:
                    raise ValueError(mode)
                touched.append(v)
                v["module"].adapters[self.new]["A"].weight.copy_(new)
            assert touched
            yield
        finally:
            for v in touched:
                v["module"].adapters[self.new]["A"].weight.copy_(v["original"])
