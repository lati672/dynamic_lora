"""Offline invariants on a tiny CPU model, independent of Hugging Face and CUDA."""
from types import SimpleNamespace
import torch
from torch import nn
from geometry import Intervention

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapters = nn.ModuleDict()
        for name in ("first","second"):
            self.adapters[name] = nn.ModuleDict(dict(A=nn.Linear(12,3,bias=False),
                                                     B=nn.Linear(3,12,bias=False)))
        self.scale = 1.5
        self.active = ["first"]

    def forward(self,x):
        return x+sum(self.adapters[n]["B"](self.adapters[n]["A"](x))*self.scale for n in self.active)

@torch.no_grad()
def test():
    torch.manual_seed(7)
    model = nn.Module()
    model.encoder = nn.Module()
    model.encoder.config = SimpleNamespace(num_hidden_layers=3)
    model.encoder.layers = nn.ModuleList([nn.ModuleDict({n:Layer() for n in
        ["q_proj","v_proj","up_proj","down_proj"]}) for _ in range(3)])
    a = Intervention(model,"first","second")
    a.check()
    x = torch.randn(2,3,12)
    mask = torch.tensor([[1,1,0],[1,1,1]])
    def run(x):
        for v in a.layers.values():
            x = v["module"](x)
        return x
    for cal in (True,False):
        with a.observe(cal):
            a.mask = mask
            run(x)
    a.calibrate()
    rows = a.export(5,2)
    assert len(rows)==24
    for v in a.layers.values():
        v["module"].active.append("second")
        u,p,r = v["cal"]
        torch.testing.assert_close(u*v["scale"]**2,p,rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(r*v["rscale"]**2,p,rtol=1e-5,atol=1e-6)
    for mode in ("remove_residual","remove_inside","scale","random","random_matched"):
        original=run(x)
        for group in ("all","band0","layer1","q_proj"):
            with a.apply(mode,group):
                assert not torch.equal(run(x),original)
            assert torch.equal(run(x),original)
    print("PASS: QR, decomposition, masked energy, RMS, interventions and restoration")

if __name__ == "__main__":
    test()
