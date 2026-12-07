import io
import json
import pytest
import torch
from bidirectional_reversal_trainer import (ByteBrain, Fact, FWD, REV, SEEDS, STEPS, benchmark, int8_load, int8_pack, raw, reverse_segments, schedule, batch_loss)

@pytest.fixture(autouse=True, scope='module')
def deterministic_cpu():
    threads = torch.get_num_threads()
    det = torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    yield
    torch.use_deterministic_algorithms(det)
    torch.set_num_threads(threads)

def pair():
    torch.manual_seed(123)
    base = ByteBrain(enabled=False).eval()
    torch.manual_seed(123)
    return base, ByteBrain().eval()

@torch.no_grad()
def test_shock_flag_off_parameters():
    base, model = pair()
    x = raw('éclair 世界')[None]
    assert torch.equal(base(x), model(x, FWD))
    assert torch.equal(base(x), model(x, REV))
    model.direction.weight[REV, 0] = 2.
    assert torch.equal(base(x), model(x, FWD))
    assert not torch.equal(base(x), model(x, REV))
    model.enabled = False
    assert torch.equal(base(x), model(x, REV))
    assert sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters()) == 2 * model.width

@pytest.mark.parametrize('direction', [FWD, REV])
@torch.no_grad()
def test_prefix(direction):
    _, model = pair()
    model.direction.weight[REV].normal_()
    x = torch.randint(0, 256, (2, 20))
    full = model(x, direction)
    for t in (1, 5, 11, 19):
        altered = x.clone()
        altered[:, t:] = (altered[:, t:] + 1) % 256
        assert torch.equal(full[:, :t], model(altered, direction)[:, :t])
        assert torch.equal(full[:, :t], model(x[:, :t], direction))

def test_kv_budget_structural():
    base, model = pair()
    for b in (1, 3):
        for t in (0, 1, 40):
            assert model.kv_bytes(b, t) == base.kv_bytes(b, t)

def test_utf8_and_schedule():
    assert reverse_segments('東京 café 🌱') == '🌱 café 東京'
    assert reverse_segments('one;two;three', ';') == 'three;two;one'
    f = Fact('東京', 'links', 'café')
    assert f.view(REV).encode().decode() == 'café links 東京\n'
    assert raw(f.view(FWD)).max() <= 255
    for seed in SEEDS:
        s = schedule(seed)
        assert s.count(REV) * 100 == 15 * len(s)
        assert s == schedule(seed)

def test_direction_learning():
    _, model = pair()
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    batch_loss(model, ['b10 links a20\n'], REV).backward()
    assert model.direction.weight.grad[REV].abs().max() > 0
    assert torch.count_nonzero(model.direction.weight.grad[FWD]) == 0
    opt.step()
    assert torch.count_nonzero(model.direction.weight[FWD]) == 0
    assert torch.count_nonzero(model.direction.weight[REV]) > 0

@torch.no_grad()
def test_int8_serialization():
    _, model = pair()
    model.direction.weight[REV].normal_()
    payload = int8_pack(model)
    stream = io.BytesIO()
    torch.save(payload, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=True)
    assert restored.keys() == payload.keys()
    for k, (q, s) in payload.items():
        assert q.dtype == torch.int8
        assert torch.equal(q, restored[k][0])
        assert torch.equal(s, restored[k][1])
    a, b = ByteBrain().eval(), ByteBrain().eval()
    int8_load(a, payload)
    int8_load(b, restored)
    for direction in (FWD, REV):
        x = raw('some bytes')[None]
        assert torch.equal(a(x, direction), b(x, direction))
    assert torch.count_nonzero(b.direction.weight[FWD]) == 0

@pytest.mark.parametrize('seed', SEEDS)
def test_reversal_benchmark(seed):
    r = benchmark(seed)
    print('PHASE123_RESULT', json.dumps({'seed': seed, **r}, sort_keys=True), flush=True)
    # Engineering checks only: preserve all negative scientific outcomes.
    for arm, metrics in r.items():
        assert metrics['steps'] == STEPS
        assert metrics['reverse_batches'] == (STEPS * 15 // 100 if arm == 'symmetric' else 0)
        assert metrics['math_share'] <= .15
        assert metrics['donor_forward_calls'] == 0
        for k in ('forward', 'reverse_exposed', 'reverse_held', 'reverse_held_fwd'):
            assert 0 <= metrics[k] <= 1
        for k in ('prose_bpb', 'code_bpb', 'anchor_proxy_bpb'):
            assert 0 <= metrics[k] < float('inf')
