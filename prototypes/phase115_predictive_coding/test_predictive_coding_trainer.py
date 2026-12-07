import copy
import math
from unittest.mock import patch
import pytest
import torch
from torch.nn import functional as F
from predictive_coding_trainer import ByteNetwork, LocalPredictiveCoding, corpus, benchmark, memory_probe


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_no_autograd_and_local_learning():
    torch.manual_seed(11)
    model = ByteNetwork()
    x,y = corpus()[0][0]
    before = [p.clone() for p in model.parameters()]
    def fail(*args, **kwargs):
        raise AssertionError('autograd invoked in local trainer')
    def hook(module, args):
        assert not torch.is_grad_enabled()
    handles = [m.register_forward_pre_hook(hook) for m in model.layers]
    try:
        with patch.object(torch.Tensor, 'backward', fail), patch.object(torch.autograd, 'backward', fail), patch.object(torch.autograd, 'grad', fail):
            r = LocalPredictiveCoding(model).step(x,y)
    finally:
        for h in handles: h.remove()
    assert all(p.grad is None for p in model.parameters())
    assert all(not torch.equal(p,b) for p,b in zip(model.parameters(),before))
    assert r.accepted > 0 and r.energies[-1] < r.energies[0]
    assert all(math.isfinite(e) for e in r.energies)
    assert all(b <= a for a,b in zip(r.energies,r.energies[1:]))
    assert r.weight_energy_after <= r.weight_energy_before + 1e-6


def test_local_direction_matches_energy_derivative_reference():
    # Autograd is used ONLY here, as an independent mathematical oracle.
    torch.manual_seed(4)
    model = ByteNetwork(width=7, depth=4).double()
    pc = LocalPredictiveCoding(model)
    x = torch.tensor([[65, 195, 169, 0]])
    y = torch.tensor([[195,169,0,66]]).flatten()
    h = pc.initialize(x)
    h = [h[0]] + [(v + 0.1*torch.randn_like(v)).requires_grad_() for v in h[1:]]
    e = [h[i+1] - model.predict(i,h[i]) for i in range(len(model.layers))]
    energy = F.cross_entropy(h[-1],y) + sum(t.square().sum()/2/y.numel() for t in e)
    oracle = torch.autograd.grad(energy,h[1:])
    for local, ref in zip(pc.directions(h,y),oracle):
        torch.testing.assert_close(local,-ref*y.numel(),rtol=1e-10,atol=1e-10)


def test_prefix_and_state_invariants():
    torch.manual_seed(11)
    m = ByteNetwork()
    trainer = LocalPredictiveCoding(m)
    x,y = corpus()[0][0]
    baseline = copy.deepcopy(m)
    assert set(vars(trainer)) == {'model','steps','latent_lr','weight_lr'}
    trainer.step(x,y)
    assert [(k,v.shape) for k,v in m.state_dict().items()] == [(k,v.shape) for k,v in baseline.state_dict().items()]
    assert sum(p.numel() for p in m.parameters()) == sum(p.numel() for p in baseline.parameters())
    assert not list(m.buffers())
    with torch.no_grad():
        a = torch.tensor([[0, 255, 195, 169, 32, 65, 66, 67]])
        b = a.clone(); b[:,5:] = torch.tensor([9, 11, 12])
        assert torch.equal(m(a)[:,:5],m(b)[:,:5])
        assert torch.equal(m(a)[:,:5],m(a[:,:5]))
    assert all(p.grad is None for p in m.parameters())
    # No donor object or callable exists in the trainer or model interface.
    assert not any('donor' in k for k in vars(trainer))


def test_invalid_bytes():
    model = ByteNetwork()
    with pytest.raises(ValueError): model(torch.tensor([[256]]))
    with pytest.raises(ValueError): model(torch.tensor([[-1]]))
    with pytest.raises(ValueError): LocalPredictiveCoding(model).step(torch.tensor([[1]]),torch.tensor([[256]]))


@pytest.fixture(scope='module')
def five_seeds():
    return benchmark()


@pytest.mark.parametrize('i',range(5))
def test_heldout_learning(five_seeds,i):
    r = five_seeds[i]
    print(r)
    assert all(math.isfinite(v) for v in r.values())
    assert r['pc_bpb'] < 8.0
    assert r['pc_bpb'] <= r['initial_bpb'] - 0.1
    assert r['pc_ms'] > 0 and r['bp_ms'] > 0


def test_depth_memory_probe():
    rows = memory_probe()
    print(rows)
    assert all(r['pc_latent_bytes'] > 0 and r['bp_saved_bytes'] > 0 for r in rows)
    assert all(a['pc_latent_bytes'] < b['pc_latent_bytes'] and a['bp_saved_bytes'] < b['bp_saved_bytes'] for a,b in zip(rows,rows[1:]))
