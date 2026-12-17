"""Q/V interventions. Each dose has its own calibration on frozen old inputs."""
from contextlib import contextmanager, ExitStack
import torch
from torch.nn.functional import linear
from geometry import basis, random_basis

SITES = ("q_proj", "v_proj")
DOSES = (.25, .5, .75, 1.)
MODES = ("old", "scale", "random0", "random1", "random2")


class Local:
    def __init__(self, model):
        self.layers = {}
        for name, layer in model.encoder.named_modules():
            if name.split(".")[-1] not in SITES:
                continue
            old = layer.adapters["mnli"]["A"].weight.detach()
            new = layer.adapters["qqp"]
            a = new["A"].weight.detach().clone()
            q = basis(old)
            directions = [q] + [random_basis(q, f"v3-{i}-{name}-mnli-qqp") for i in range(3)]
            self.layers[name] = dict(
                param=new["A"].weight, module=layer, a=a, b=new["B"].weight.detach()*layer.scale,
                old_q=q, rand_q=directions[1],
                projected=[(a @ t) @ t.T for t in directions],
                moments=a.new_zeros(4, 3, dtype=torch.float64), last=[])
        assert len(self.layers) == 32

    @contextmanager
    def collect(self):
        def hook(v):
            def record(module, args):
                x, mask = args[0], self.mask
                assert x.shape[:2] == mask.shape
                def response(a):
                    return linear(linear(x, a), v["b"])
                u = response(v["a"])
                def dot(y, z):
                    return ((y*z).sum(-1)*mask).sum(dtype=torch.float64)
                uu = dot(u, u)
                for i, projected in enumerate(v["projected"]):
                    p = response(projected)
                    v["moments"][i] += torch.stack((uu, dot(u, p), dot(p, p)))
            return record
        with ExitStack() as stack:
            for v in self.layers.values():
                stack.enter_context(v["module"].register_forward_pre_hook(hook(v)))
            yield

    @staticmethod
    def factors(v, dose):
        # ||(1-d)u + dp||² includes the cross term even for random projections.
        uu, up, pp = v["moments"].T
        energy = (1-dose)**2*uu + 2*dose*(1-dose)*up + dose**2*pp
        denominators = torch.cat([uu[:1], energy[1:]])
        return (energy[0]/denominators).sqrt().float()

    def finish(self):
        for v in self.layers.values():
            v["factors"] = {d: self.factors(v, d) for d in DOSES}
        factors = torch.stack([f for v in self.layers.values() for f in v["factors"].values()])
        assert torch.isfinite(factors).all() and (factors > 0).all()

    @staticmethod
    def weight(v, mode, dose):
        a = v["a"]
        if mode == "scale":
            return a * v["factors"][dose][0]
        index = 0 if mode == "old" else 1 + int(mode[-1])
        projected = (1-dose)*a + dose*v["projected"][index]
        return projected if not index else projected * v["factors"][dose][index]

    @contextmanager
    def apply(self, site, mode, dose):
        assert site in SITES and mode in MODES and dose in DOSES
        touched = []
        try:
            for name, v in self.layers.items():
                if name.endswith("." + site):
                    touched.append(v)
                    v["param"].copy_(self.weight(v, mode, dose))
            assert len(touched) == 16
            yield
        finally:
            for v in touched:
                v["param"].copy_(v["a"])

    def check_calibration(self, batches, model):
        # Independently replay all candidate weights on the actual frozen inputs.
        def hook(v):
            def record(module, args):
                x = args[0]
                def energy(w):
                    out = linear(linear(x, w), v["b"])
                    return (out.square().sum(-1)*self.mask).sum(dtype=torch.float64)
                v["check"] += torch.stack([energy(self.weight(v, m, d))
                                           for d in DOSES for m in MODES]).view(4, 5)
            return record
        with ExitStack() as stack:
            for v in self.layers.values():
                v["check"] = v["moments"].new_zeros(4, 5)
                stack.enter_context(v["module"].register_forward_pre_hook(hook(v)))
            for x in batches:
                self.mask = x["attention_mask"]
                model("mnli", **x)
        measured = torch.stack([v["check"] for v in self.layers.values()])
        error = ((measured / measured[:, :, :1]).sqrt() - 1).abs().max().item()
        assert error < 1e-4, error
        return error
