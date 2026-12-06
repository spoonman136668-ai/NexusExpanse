import pytest
import torch
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.hyper_expert import HyperExpert, validate_hyper
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def model(rank):
    torch.manual_seed(86)
    return NexusExpanseByteCore(dim=32, n_layers=4, n_heads=4, ffn_mult=2,
                               dropout=0, max_seq_len=16, enable_skip=False, hyper_expert_rank=rank)


def test_zero_shock_preserves_common_weights_logits_and_rng():
    base = model(0)
    rng = torch.get_rng_state()
    treatment = model(4)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, treatment.state_dict()[k]) for k, v in base.state_dict().items())
    x = torch.randint(256, (2, 16))
    assert torch.equal(base.forward_neural(x)[0], treatment.forward_neural(x)[0])


def test_ema_and_patch_incremental_parity_and_gradients():
    expert = HyperExpert(32, 4, .05, 86)
    with torch.no_grad():
        expert.V.normal_(std=.01)
    x = torch.randn(2, 17, 32)
    full, final = expert(x)
    state = torch.zeros(2, 32)
    pieces = []
    for current in x.unbind(1):
        patch, state = expert.step(current, state)
        pieces.append(patch)
    assert torch.equal(state, final)
    torch.testing.assert_close(full, torch.stack(pieces, 1), rtol=0, atol=1e-5)
    full.square().sum().backward()
    assert expert.generator.weight.grad.abs().sum() > 0
    assert expert.U.grad.abs().sum() > 0


@pytest.mark.parametrize("fast", [False, True])
def test_trained_patch_int8_replay_prefix_and_kv_bytes(fast):
    m = model(4)
    with torch.no_grad():
        for layer in m.layers[2:]:
            layer.hyper.V.normal_(std=.03)
    raw, proof = snapshot_checks(NexusExpanseUnified(m, CompactBigram.restore(b"BG01")), snapshot_quant="int8")
    assert proof["exact_state"]
    a = NexusExpanseUnified.restore(raw, fast_decode=fast, fast_kv_cache=fast)
    b = NexusExpanseUnified.restore(raw, fast_decode=fast, fast_kv_cache=fast)
    baseline = NexusExpanseUnified(model(0), CompactBigram.restore(b"BG01"))
    assert a.stream.tensor_bytes == baseline.stream.tensor_bytes
    pointers = [state.data_ptr() for state in a.stream.gists.values()]
    for byte in bytes(range(24)) + b"\xff\x00":
        assert torch.equal(a.step(byte, adapt=False).mixed, b.step(byte, adapt=False).mixed)
    assert pointers == [state.data_ptr() for state in a.stream.gists.values()]
    warm = a.snapshot(snapshot_quant="int8")
    assert warm == NexusExpanseUnified.restore(warm, fast_decode=fast, fast_kv_cache=fast).snapshot(snapshot_quant="int8")


@pytest.mark.parametrize("fast", [False, True])
def test_candidate_fork_and_rolling_windows(fast):
    m = model(4)
    with torch.no_grad():
        for layer in m.layers[2:]:
            layer.hyper.V.normal_(std=.02)
    runtime = NexusExpanseUnified(m, CompactBigram.restore(b"BG01"))
    cache = runtime.backbone.new_kv_cache(batched=True, fast_kv_cache=fast)
    cache.rebuild(range(8))
    lanes = cache.fork_candidates(2)
    for step in range(20):
        observed = [step + 50, step + 60]
        actual = lanes.append(observed)
        reference = m.forward_neural(lanes.tokens)[0][:, -1]
        torch.testing.assert_close(actual, reference, rtol=0, atol=1e-4)


@pytest.mark.parametrize("rank,decay", [(-1,.05),(257,.05),(1,0),(1,float("nan"))])
def test_invalid_configuration(rank, decay):
    with pytest.raises(ValueError):
        validate_hyper(rank, decay)
