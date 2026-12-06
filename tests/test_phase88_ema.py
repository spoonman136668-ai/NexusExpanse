from io import BytesIO
import pytest
import torch
from nexus_expanse.training_averages import ParameterEMA


def test_warm_anchor_ignores_early_weights_and_uses_constant_decay():
    model=torch.nn.Linear(2,1)
    model.bias.requires_grad_(False)
    ema=ParameterEMA(model,.99,start_step=3)
    assert not ema.shadow
    for step in range(1,6):
        with torch.no_grad():model.weight.fill_(step)
        ema.update()
        if step<3:
            assert not ema.shadow
        elif step==3:
            expected=model.weight.detach().clone()
        else:
            expected.mul_(.99).add_(model.weight.detach(),alpha=.01)
        if step>=3:assert torch.equal(ema.shadow["weight"],expected)
    assert set(ema.shadow)=={"weight"}
    ema.apply()
    assert torch.equal(model.weight,expected)


@pytest.mark.parametrize("split", [1,3,5])
def test_ema_checkpoint_resume_before_at_and_after_anchor(split):
    model=torch.nn.Linear(2,1,bias=False)
    ema=ParameterEMA(model,.99,start_step=3)
    for step in range(1,split+1):
        with torch.no_grad():model.weight.fill_(step)
        ema.update()
    blob=BytesIO()
    torch.save(ema.state_dict(),blob)
    other=torch.nn.Linear(2,1,bias=False)
    resumed=ParameterEMA(other,.99,start_step=3)
    resumed.load_state_dict(torch.load(BytesIO(blob.getvalue()),weights_only=True),split)
    for step in range(split+1,8):
        with torch.no_grad():model.weight.fill_(step);other.weight.fill_(step)
        ema.update();resumed.update()
    assert ema.steps==resumed.steps==7
    assert torch.equal(ema.shadow["weight"],resumed.shadow["weight"])
    bad=ParameterEMA(other,.99,start_step=4)
    with pytest.raises(ValueError):bad.load_state_dict(ema.state_dict(),7)


@pytest.mark.parametrize("start", [0,1,4])
def test_boundary_start_and_apply_before_initialization(start):
    model=torch.nn.Linear(2,1,bias=False)
    before=model.weight.detach().clone()
    ema=ParameterEMA(model,.99,start_step=start)
    ema.apply()
    assert torch.equal(before,model.weight)
    for step in range(1,5):
        with torch.no_grad():model.weight.fill_(step)
        ema.update()
    assert ema.steps==4 and ema.shadow
    if start==4:assert torch.equal(ema.shadow["weight"],model.weight)
