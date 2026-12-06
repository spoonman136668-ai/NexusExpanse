from io import BytesIO
import pytest
import torch
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.muon import MuonAdamW, newton_schulz5, partition


def test_quintic_matches_reference_with_epsilon():
    x = torch.arange(24, dtype=torch.float32).reshape(6, 4) * 1e-8
    reference = x.T / (x.norm() + 1e-7)
    for _ in range(5):
        gram = reference @ reference.T
        polynomial = torch.addmm(gram, gram, gram, beta=-4.7750, alpha=2.0315)
        reference = torch.addmm(reference, polynomial, reference, beta=3.4445)
    torch.testing.assert_close(newton_schulz5(x), reference.T, atol=2e-5, rtol=0)


@pytest.mark.parametrize("width", [32, 768, 1024])
def test_shape_conditioning_at_cpu_and_deployment_widths(width):
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        matrix = torch.eye(width) * 1.1
        output = newton_schulz5(matrix)
        singular = output.diagonal().abs()
        assert torch.isfinite(output).all()
        assert singular.min() >= .65 and singular.max() <= 1.25
    finally:
        torch.set_num_threads(old)


def test_combined_optimizer_states_resume_bit_exactly():
    torch.set_num_threads(1)
    def make():
        torch.manual_seed(87)
        model = NexusExpanseByteCore(dim=32,n_layers=2,n_heads=4,ffn_mult=2,
                                     ffn_kind="dense",dropout=0,enable_skip=False)
        optimizer = MuonAdamW(model,lr=.002,muon_lr=.02,momentum=.95)
        return model, optimizer
    a, opt = make()
    matrices, remainder = map(set,partition(a))
    assert a.emb.weight in remainder and a.pos_emb.weight in remainder and a.readout_weight in remainder
    assert all(p.ndim == 2 for p in matrices)
    assert matrices.isdisjoint(remainder) and matrices | remainder == set(a.parameters())
    inputs = torch.randint(256,(2,12),generator=torch.Generator().manual_seed(87))
    def step(model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        model.forward_neural(inputs)[0].square().mean().backward()
        optimizer.step()
    step(a,opt)
    data=BytesIO()
    torch.save(dict(model=a.state_dict(),optimizer=opt.state_dict()),data)
    b, resumed=make()
    state=torch.load(BytesIO(data.getvalue()),weights_only=True)
    b.load_state_dict(state["model"]);resumed.load_state_dict(state["optimizer"])
    step(a,opt);step(b,resumed)
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    left,right=BytesIO(),BytesIO()
    torch.save(opt.state_dict(),left);torch.save(resumed.state_dict(),right)
    assert left.getvalue()==right.getvalue()
    assert all(set(s)=={"step","momentum_buffer"} for s in opt.muon.state.values())
