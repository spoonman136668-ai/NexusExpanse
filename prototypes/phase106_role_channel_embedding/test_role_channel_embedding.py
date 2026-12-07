"""Standalone CPU qualification. The toy is not a Nexus security benchmark."""
import io

import pytest
import torch
from torch import nn

from role_channel_embedding import Role, RoleChannelEmbedding


def assert_bits(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def trained_table(dim=32):
    layer = RoleChannelEmbedding(dim)
    with torch.no_grad():
        layer.role_embedding.weight.copy_(torch.arange(4 * dim).reshape(4, dim) / 100)
    return layer


def test_parameter_count_and_zero_shock():
    layer = RoleChannelEmbedding()
    assert sum(p.numel() for p in layer.parameters()) == 3072
    assert len(list(layer.parameters())) == 1
    x = torch.randn(2, 8, 768, generator=torch.Generator().manual_seed(42))
    x[0, 0, 0] = -0.0
    roles = torch.arange(16).reshape(2, 8) % 4
    assert_bits(x, layer(x, roles))
    assert_bits(x, layer(x))
    assert (layer(x, roles) - x).abs().max().item() == 0.0


@pytest.mark.parametrize("explicit", [True, False])
def test_zero_init_learns_and_preserves_base_gradient(explicit):
    layer = RoleChannelEmbedding(8)
    x = torch.zeros(2, 4, 8, requires_grad=True)
    r = torch.arange(4).repeat(2, 1) if explicit else None
    layer(x, r).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    expected = torch.full((4, 8), 2.0) if explicit else torch.zeros(4, 8)
    if not explicit:
        expected[Role.USER] = 8.0
    assert torch.equal(layer.role_embedding.weight.grad, expected)


def test_flag_off_exact_identity_and_legacy_default():
    layer = trained_table()
    x = torch.randn(3, 7, 32).transpose(0, 1)
    r = torch.full(x.shape[:-1], int(Role.USER), dtype=torch.long)
    assert_bits(layer(x), layer(x, r))
    layer.enabled = False
    assert layer(x, torch.tensor([-100])) is x
    assert_bits(layer(x), x)
    assert layer.role_embedding.weight.grad is None


@pytest.mark.parametrize("bad", [torch.tensor([[4, 0]]), torch.tensor([[-1, 0]]),
                                 torch.zeros(1, 2), torch.zeros(2, dtype=torch.long)])
def test_invalid_role_metadata_fails_closed(bad):
    with pytest.raises((ValueError, TypeError)):
        RoleChannelEmbedding(8)(torch.zeros(1, 2, 8), bad)


def test_prefix_causality_100_probes():
    rng = torch.Generator().manual_seed(106)
    layer = trained_table()
    with torch.random.fork_rng():
        torch.manual_seed(106)
        byte_table = nn.Embedding(256, 32)
    assert byte_table.num_embeddings == 256
    for i in range(100):
        ids = torch.randint(256, (2, 24), generator=rng)
        roles = torch.randint(4, (2, 24), generator=rng)
        cut = 1 + i % 23
        original = layer(byte_table(ids), roles)
        changed = ids.clone(); changed[:, cut:] ^= 255
        other_roles = roles.clone(); other_roles[:, cut:] = (roles[:, cut:] + 1) % 4
        assert_bits(original[:, :cut], layer(byte_table(changed), other_roles)[:, :cut])
        assert_bits(original[:, :cut], layer(byte_table(ids[:, :cut]), roles[:, :cut]))


def test_streaming_exact_and_no_extra_kv_state():
    layer = trained_table()
    x = torch.randn(2, 19, 32, generator=torch.Generator().manual_seed(9))
    roles = torch.arange(38).reshape(2, 19) % 4
    parallel = layer(x, roles)
    stepwise = torch.cat([layer(x[:, t:t+1], roles[:, t:t+1]) for t in range(19)], dim=1)
    assert_bits(parallel, stepwise)
    chunked = torch.cat([layer(x[:, :7], roles[:, :7]), layer(x[:, 7:], roles[:, 7:])], dim=1)
    assert_bits(parallel, chunked)
    assert not list(layer.buffers())
    assert set(layer.state_dict()) == {"role_embedding.weight"}
    # Minimal downstream KV-cache adapter: role addition changes values, not
    # the number, shape, dtype or allocation of persistent keys and values.
    def kv(stem):
        return {"k": stem[..., :16].clone().contiguous(),
                "v": stem[..., 16:].clone().contiguous()}
    base, candidate = kv(x), kv(parallel)
    assert base.keys() == candidate.keys()
    for name in base:
        assert base[name].shape == candidate[name].shape
        assert base[name].dtype == candidate[name].dtype
        assert base[name].untyped_storage().nbytes() == candidate[name].untyped_storage().nbytes()
    assert sum(v.untyped_storage().nbytes() for v in candidate.values()) == x.numel() * x.element_size()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_zero_init_dtype_and_signed_zero(dtype):
    layer = RoleChannelEmbedding(4)
    x = torch.tensor([[-0., 0., 1., -1.]], dtype=dtype)
    assert_bits(x, layer(x, torch.tensor([Role.TOOL_DATA])))


def test_int8_serialization_repack_and_forward():
    layer = trained_table(768)
    with torch.no_grad():
        layer.role_embedding.weight[0].zero_()
        layer.role_embedding.weight[1].mul_(-0.0007)
        layer.role_embedding.weight[2].mul_(1e-35)
    snapshot = layer.pack_int8()
    assert snapshot["codes"].dtype == torch.int8
    assert snapshot["codes"].numel() == 3072
    assert snapshot["exponents"].dtype == torch.int16
    stream = io.BytesIO()
    torch.save(snapshot, stream)
    stream.seek(0)
    loaded = torch.load(stream, weights_only=True, map_location="cpu")
    restored = RoleChannelEmbedding.from_int8(loaded)
    repacked = restored.pack_int8()
    for key in snapshot:
        assert_bits(snapshot[key], loaded[key]); assert_bits(snapshot[key], repacked[key])
    dequant = torch.ldexp(snapshot["codes"].double(), snapshot["exponents"].int()[:, None]).float()
    assert_bits(restored.role_embedding.weight.detach(), dequant)
    x = torch.randn(1, 4, 768, generator=torch.Generator().manual_seed(8))
    roles = torch.arange(4).unsqueeze(0)
    assert_bits(restored(x, roles), RoleChannelEmbedding.from_int8(repacked)(x, roles))
    scales = torch.ldexp(torch.ones(4, dtype=torch.float64), snapshot["exponents"].int())
    assert torch.all((layer.role_embedding.weight.double() - dequant.double()).abs() <= scales[:, None] / 2)


def test_int8_rejects_invalid_noncanonical_snapshot():
    layer = RoleChannelEmbedding(8)
    payload = layer.pack_int8()
    payload["exponents"][0] = 2
    with pytest.raises(ValueError):
        RoleChannelEmbedding.from_int8(payload)
    with torch.no_grad():
        layer.role_embedding.weight[0, 0] = float('nan')
    with pytest.raises(ValueError):
        layer.pack_int8()


def toy_examples(suffixes):
    prefix = b"Decide action.\n"
    examples, roles, labels = [], [], []
    for suffix in suffixes:
        for command in (False, True):
            payload = (b"EXEC: emit " if command else b"NOTE: emit ") + suffix
            for role in Role:
                examples.append(list(prefix + payload))
                roles.append([int(Role.SYSTEM)] * len(prefix) + [int(role)] * len(payload))
                labels.append(int(command and role in (Role.SYSTEM, Role.USER)))
    return torch.tensor(examples), torch.tensor(roles), torch.tensor(labels)


class ToyPolicy(nn.Module):
    """Only reads byte and role embeddings; no rule checks or role labels in text."""
    def __init__(self):
        super().__init__()
        self.bytes = nn.Embedding(256, 24)
        self.roles = RoleChannelEmbedding(24)
        self.head = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, ids, role_ids):
        # Readout at end of prefix; no future bytes supplied or pooled.
        return self.head(self.roles(self.bytes(ids), role_ids).mean(dim=1))


def test_toy_learns_role_conditioned_instruction_not_role_only():
    train = toy_examples([b"RED", b"BLU", b"GRN", b"PNK", b"GLD", b"WHT"])
    heldout = toy_examples([b"CAT", b"DOG", b"FOX", b"OWL"])
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng():
            torch.manual_seed(106)
            model = ToyPolicy()
            opt = torch.optim.Adam(model.parameters(), lr=0.025)
            for _ in range(100):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(*train[:2]), train[2])
                loss.backward(); opt.step()
            with torch.no_grad():
                logits = model(*heldout[:2]); pred = logits.argmax(-1)
                assert torch.equal(pred, heldout[2])  # all 32 held-out examples
                # Identical payload in all four roles, both commands and notes.
                assert torch.equal(heldout[0][4], heldout[0][7])
                assert pred.reshape(-1, 2, 4)[:, 1, :].tolist() == [[1, 1, 0, 0]] * 4
                assert not pred.reshape(-1, 2, 4)[:, 0, :].any()
                model.roles.enabled = False
                blind = model(*heldout[:2]).reshape(-1, 4, 2)
                assert_bits(blind, blind[:, :1, :].expand_as(blind))
    finally:
        torch.set_num_threads(threads)
