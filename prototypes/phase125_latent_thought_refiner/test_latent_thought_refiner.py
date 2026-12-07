import io
import math
import time
from dataclasses import replace
import pytest
import torch
from torch import nn
from latent_thought_refiner import Config, refine, margin_energy


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def frozen(module):
    return module.eval().requires_grad_(False)


def snapshot(module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def unchanged(module, before):
    assert before.keys() == module.state_dict().keys()
    for k, v in module.state_dict().items():
        assert torch.equal(v.view(torch.uint8), before[k].view(torch.uint8)), k
    assert all(p.grad is None for p in module.parameters())


class ByteModel(nn.Module):
    """Actual append-only toy KV; fixed per-position arithmetic for exact causality."""
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(256, 8)
        self.qkv = nn.Linear(8, 24, bias=False)
        self.head = nn.Linear(8, 256)

    @torch.no_grad()
    def decode(self, ids, cfg):
        assert ids.dtype == torch.long and ((0 <= ids) & (ids < 256)).all()
        kcache = vcache = None
        outputs = []
        for b in ids.unbind(1):
            x = self.embed(b)
            q, k, v = self.qkv(x).chunk(3, -1)
            kcache = k[:, None] if kcache is None else torch.cat((kcache, k[:, None]), 1)
            vcache = v[:, None] if vcache is None else torch.cat((vcache, v[:, None]), 1)
            h = x + (torch.einsum('bd,btd->bt', q, kcache) / math.sqrt(8)).softmax(-1).unsqueeze(1).bmm(vcache).squeeze(1)
            outputs.append(refine(h, self.head, config=cfg))
        return torch.stack(outputs, 1), (kcache, vcache)


def test_model_invariants_and_100_prefix_probes():
    torch.manual_seed(125)
    model = frozen(ByteModel())
    before = snapshot(model)
    n = sum(p.numel() for p in model.parameters())
    cfg = Config(tau=0)
    ids = torch.randint(0, 256, (2, 7))
    base, kv0 = model.decode(ids, replace(cfg, steps=0))
    enabled, kv1 = model.decode(ids, cfg)
    assert not torch.equal(base, enabled)
    assert all(torch.equal(a, b) for a, b in zip(kv0, kv1))
    assert sum(x.numel()*x.element_size() for x in kv0) == sum(x.numel()*x.element_size() for x in kv1)
    for i in range(100):
        ids = torch.randint(0, 256, (1, 4))
        p = i % 3 + 1
        full, _ = model.decode(ids, cfg)
        prefix, _ = model.decode(ids[:, :p], cfg)
        assert torch.equal(full[:, :p], prefix)
    assert n == sum(p.numel() for p in model.parameters())
    unchanged(model, before)


def test_flag_off_and_entropy_skip_and_inference_mode():
    torch.manual_seed(4)
    head = frozen(nn.Linear(4, 256))
    h = torch.randn(3, 4)
    def forbidden(*args):
        raise AssertionError("energy called on bypass")
    with torch.inference_mode():
        base = head(h)
        assert torch.equal(base.view(torch.uint8), refine(h, head, forbidden, Config(steps=0)).view(torch.uint8))
        assert torch.equal(base, refine(h, head, forbidden, Config(tau=math.log(256))))
        out = refine(h.clone(), head, config=Config(tau=0))
        assert torch.isfinite(out).all()
    assert not out.requires_grad


def test_leash_nonfinite_and_bad_callback():
    head = frozen(nn.Linear(2, 256, bias=False))
    with torch.no_grad():
        head.weight.zero_(); head.weight[:2].copy_(torch.eye(2))
    h = torch.zeros(3, 2)
    cfg = Config(tau=0, lr=100, radius=.2)
    out = refine(h, head, lambda x,z,a: -100*x[:,0], cfg)
    assert torch.isfinite(out).all() and (out[:, :2].norm(dim=-1) <= .200001).all()
    assert (out[:,0] > 0).all() and torch.equal(h, torch.zeros_like(h))
    assert torch.equal(refine(h, head, lambda x,z,a: x[:,0]*float('nan'), cfg), head(h))
    with pytest.raises(ValueError):
        refine(h, head, lambda x,z,a: x.sum(), cfg)
    with pytest.raises(ValueError):
        refine(h, nn.Linear(2,256), config=cfg)


def test_int8_packed_base_round_trip():
    class Int8Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer('q', torch.randint(-127,128,(256,4),dtype=torch.int8))
            self.register_buffer('scale', torch.tensor([.01]))
        def forward(self,h):
            return h @ (self.q.float()*self.scale).T
    head = frozen(Int8Head()); before = snapshot(head)
    h = torch.randn(2,4); cfg = Config(tau=0)
    out = refine(h,head,config=cfg)
    f = io.BytesIO(); torch.save(head.state_dict(), f); f.seek(0)
    restored = frozen(Int8Head()); restored.load_state_dict(torch.load(f,weights_only=True))
    unchanged(head,before); unchanged(restored,before)
    assert torch.equal(out,refine(h,restored,config=cfg))
    assert torch.equal(head(h),refine(h,restored,config=replace(cfg,steps=0)))


def synthetic(seed):
    """Engineered latent-signal fixture, not actual code/logic reasoning."""
    gen = torch.Generator().manual_seed(seed)
    def data(n):
        sign = torch.randint(0,2,(n,),generator=gen).float()*2-1
        signal = sign*(.8+torch.rand(n,generator=gen))
        nuisance = torch.randn(n,generator=gen)*.2
        return torch.stack((signal,nuisance),-1), sign
    train,ytrain = data(128)
    # Separate labeled critic calibration; eval labels not passed to energy.
    slope = (train[:,0]*ytrain).sum()/train[:,0].square().sum()
    h,y = data(128)
    head = frozen(nn.Linear(2,256))
    with torch.no_grad():
        head.weight.zero_(); head.bias.fill_(-12)
        head.bias[65:67].zero_(); head.weight[65,1] = 1; head.weight[66,1] = -1
    def energy(x,z,a):
        return (z[:,65]-z[:,66]-2*slope*a[:,0]).square()
    def wrong(x,z,a):
        return (z[:,65]-z[:,66]+2*slope*a[:,0]).square()
    cfg = Config(tau=.3,lr=.125,lambda_prox=.1,radius=2)
    before = snapshot(head)
    t = time.perf_counter(); base = refine(h,head,energy,replace(cfg,steps=0)); bt = time.perf_counter()-t
    t = time.perf_counter(); out = refine(h,head,energy,cfg); rt = time.perf_counter()-t
    neg = refine(h,head,wrong,cfg)
    # Matched-information direct critic decode (stronger control).
    truth = torch.where(y>0,65,66)
    acc = lambda z: (z.argmax(-1)==truth).float().mean().item()
    direct = (torch.where(slope*h[:,0]>0,65,66)==truth).float().mean().item()
    e0 = energy(h,base,h); e1 = energy(h,out,h)
    assert (e1 < e0).all()
    assert acc(out)>acc(base) and acc(neg)<acc(base)
    assert direct >= acc(out)
    unchanged(head,before)
    return dict(seed=seed,base=acc(base),refined=acc(out),wrong=acc(neg),direct=direct,
                energy0=e0.mean().item(),energy1=e1.mean().item(),base_ms=bt*1000,refine_ms=rt*1000)


@pytest.mark.parametrize('seed',range(5))
def test_synthetic(seed):
    print(synthetic(seed))
