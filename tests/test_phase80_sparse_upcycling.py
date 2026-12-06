import torch

from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.upcycling import footprint, router_warmup, upcycle_dense_to_moe


def make_core(**options):
    return NexusExpanseByteCore(n_layers=5, dim=32, n_heads=4, ffn_mult=2, ffn_kind="dense",
                               max_seq_len=16, dropout=0, enable_skip=False,
                               use_sdpa=True, fixed_eval_geometry=True, **options)


def test_zero_shock_and_parent_custody():
    x = torch.tensor([[0, 255, 3, 8, 195, 169, 32, 100, 9]])
    for geometry in ({}, dict(boundary_upper_start=4),
                     dict(boundary_upper_start=4, lower_dim=24, lower_heads=4)):
        parent = make_core(**geometry).eval()
        state = {name: value.clone() for name, value in parent.state_dict().items()}
        model = upcycle_dense_to_moe(parent, 4, cut=4)
        new = model.state_dict()
        for name, value in state.items():
            assert torch.equal(parent.state_dict()[name], value)
            if name in new:
                assert torch.equal(new[name], value)
            else:
                for index in range(4):
                    alias = name.replace("ffn.fc1", f"ffn.experts.{index}.0")
                    alias = alias.replace("ffn.fc2", f"ffn.experts.{index}.2")
                    assert torch.equal(new[alias], value)
        with torch.inference_mode():
            a = parent.forward_neural(x)[0]
            b = model.forward_neural(x)[0]
            assert torch.equal(b[:, :6], model.forward_neural(x[:, :6])[0])
            assert (a - b).abs().max().item() <= 1e-5


def test_dequantized_conversion_and_cache_replay():
    parent = NexusExpanseUnified(make_core(boundary_upper_start=4).eval(), CompactBigram.restore(b"BG01"))
    dense = NexusExpanseUnified.restore(parent.snapshot(snapshot_quant="int8")).backbone
    model = upcycle_dense_to_moe(dense, 4, router_noise_std=.01, noise_std=.0001, seed=3)
    runtime = NexusExpanseUnified(model, CompactBigram.restore(b"BG01"))
    for byte in bytes(range(33)):
        runtime.step(byte, adapt=False)
    raw, evidence = snapshot_checks(runtime, snapshot_quant="int8")
    normal = NexusExpanseUnified.restore(raw)
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    assert evidence["round_trip_probabilities"] == 0 and evidence["exact_state"]
    assert normal.snapshot(snapshot_quant="int8") == raw
    assert normal.stream.tensor_bytes == fast.stream.tensor_bytes == runtime.stream.tensor_bytes
    for byte in b"\x00\xffliteral bytes":
        assert torch.equal(normal.step(byte, adapt=False).mixed, fast.step(byte, adapt=False).mixed)


def test_jitter_routing_balance_and_warmup():
    parent = make_core()
    state = torch.random.get_rng_state()
    opts = dict(n_experts=4, noise_std=.001, router_noise_std=.1)
    first = upcycle_dense_to_moe(parent, **opts, seed=7)
    second = upcycle_dense_to_moe(parent, **opts, seed=7)
    other = upcycle_dense_to_moe(parent, **opts, seed=8)
    assert torch.equal(torch.random.get_rng_state(), state)
    router = first.layers[-1].ffn.router
    assert torch.equal(router.weight, second.layers[-1].ffn.router.weight)
    assert not torch.equal(router.weight, other.layers[-1].ffn.router.weight)
    _, weights, chosen = first.layers[-1].ffn.routing(torch.randn(7, 32))
    assert torch.allclose(weights.sum(-1), torch.ones(7))
    assert torch.all(chosen[:, 0] != chosen[:, 1])
    router_warmup(first, True)
    tokens = torch.tensor([[0, 255, 123, 10, 42, 13, 8]])
    outputs = first.forward_neural(tokens[:, :-1], tokens[:, 1:])
    outputs[2].backward()
    assert router.weight.grad.abs().sum() > 0
    assert all(param.grad is None for name, param in first.named_parameters() if ".ffn.router." not in name)
    router_warmup(first, False)
    assert all(param.requires_grad for param in first.parameters())
    stats = footprint(first)
    assert stats["max_active_parameters"] < stats["total_parameters"]
    assert stats["upper_routed_ffn_macs"] == 2 * stats["upper_dense_ffn_macs"]


def test_upcycled_dense_cache_is_exact_across_fast_switch_and_rollover():
    model = upcycle_dense_to_moe(make_core().eval(), 8, noise_std=.0001, router_noise_std=.01, seed=7)
    raw = NexusExpanseUnified(model, CompactBigram.restore(b"BG01")).snapshot(snapshot_quant="int8")
    normal = NexusExpanseUnified.restore(raw)
    _, evidence = snapshot_checks(NexusExpanseUnified.restore(raw), snapshot_quant="int8")
    assert evidence["exact_state"] and not any(evidence["parity"].values())
    fast = NexusExpanseUnified.restore(raw, fast_decode=True, fast_kv_cache=True)
    for byte in bytes(range(16)) + b"\xff\x00rolling cursor":
        assert torch.equal(normal.step(byte, adapt=False).mixed, fast.step(byte, adapt=False).mixed)
    assert normal.snapshot(snapshot_quant="int8") == fast.snapshot(snapshot_quant="int8")
