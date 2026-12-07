import io
import math
import pytest
import torch
import torch.nn.functional as F
from salient_int4_codec import channel_salience, pack, unpack, payload_bytes, linear


@pytest.mark.parametrize('axis', ['input', 'output'])
@pytest.mark.parametrize('group', [64, 128])
def test_roundtrip(axis, group):
    w = torch.randn(257, 259, generator=torch.Generator().manual_seed(10))
    c = w.shape[1 if axis == 'input' else 0]
    s = torch.ones(c)  # tie-break by original channel index
    a = pack(w, s, group_size=group, axis=axis)
    b = pack(w, s, group_size=group, axis=axis)
    assert a['indices'].tolist() == list(range(int(.02*c)))
    for key in a:
        assert torch.equal(a[key], b[key])
    buf = io.BytesIO()
    torch.save(a, buf)
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True, map_location='cpu')
    assert all(torch.equal(a[k].reshape(-1).view(torch.uint8),
                           loaded[k].reshape(-1).view(torch.uint8)) for k in a)
    assert torch.equal(unpack(a), unpack(loaded))
    idx = a['indices'].long()
    got = unpack(a) if axis == 'input' else unpack(a).T
    ref = w if axis == 'input' else w.T
    assert torch.equal(got[:, idx], ref[:, idx].half().float())
    assert not any(t.requires_grad for t in a.values())


@pytest.mark.parametrize('group', [64, 128])
def test_payload(group):
    w = torch.zeros(768, 768)
    a = pack(w, torch.ones(768), group_size=group)
    n, c = w.shape
    k = int(c*.02)
    groups = math.ceil((c-k)/group)
    expected = 40+4*k+2*n*k+n*groups*(2+group//2)
    assert payload_bytes(a) == expected
    ratio = w.numel()/expected
    assert ratio >= 1.75
    assert torch.equal(unpack(a), w)
    print(f'group={group} payload={expected} ratio={ratio:.6f}')


@pytest.mark.parametrize('seed', range(5))
def test_toy_quality(seed):
    # Constructed outlier-rich byte bigram fixture, NOT a trained model result.
    rng = torch.Generator().manual_seed(seed)
    w = torch.randn(256, 256, generator=rng)*.12
    w[:, :5] *= 35
    embeddings = torch.randn(256, 256, generator=rng)*.12
    embeddings[:, :5] *= 8
    cal = torch.randint(0, 256, (512,), generator=rng)
    ids = torch.randint(0, 256, (1024,), generator=rng)
    sal = channel_salience(embeddings[cal])
    mixed = pack(w, sal)
    uniform = pack(w, fraction=0)
    assert mixed['indices'].tolist() == list(range(5))
    x = embeddings[ids]
    reference = F.linear(x, w)
    # Independent sampled byte targets from the synthetic reference distribution.
    targets = torch.multinomial(reference.softmax(-1), 1, generator=rng).squeeze(-1)
    def bpb(z):
        return F.cross_entropy(z, targets).item()/math.log(2)
    m, u = linear(x, mixed), linear(x, uniform)
    em = (w-unpack(mixed)).abs().max().item()
    eu = (w-unpack(uniform)).abs().max().item()
    dm, du = bpb(m)-bpb(reference), bpb(u)-bpb(reference)
    assert em < eu
    assert dm < du
    print(f'seed={seed} max_error={em:.6f}/{eu:.6f} delta_bpb={dm:.6f}/{du:.6f}')
    # Compare equal-shaped prefix and suffix-perturbed streams, no dynamic calibration.
    for probe in range(20):
        a = ids[probe:probe+64].clone()
        b = a.clone()
        b[32:] = (b[32:]+1)%256
        assert torch.equal(linear(embeddings[a], mixed)[:32], linear(embeddings[b], mixed)[:32])
    # This bigram reference has no KV cache at all; codec state is weight-only.
    assert set(mixed) == {'header', 'indices', 'scales', 'packed', 'salient'}
    assert not any(t.requires_grad for t in mixed.values())


def test_validation_and_tiny_weights():
    w = torch.full((3, 65), 1e-10)
    a = pack(w, fraction=0)
    assert torch.isfinite(unpack(a)).all()
    assert (a['scales'] > 0).all()
    with pytest.raises(ValueError):
        pack(w)
    with pytest.raises(ValueError):
        pack(w, fraction=0, group_size=32)
    with pytest.raises(ValueError):
        pack(torch.full((3, 64), float('nan')), fraction=0)
    with pytest.raises(ValueError):
        unpack({**a, 'packed': torch.zeros_like(a['packed'])})
    with pytest.raises(ValueError):
        channel_salience(torch.empty(0, 3))


def test_nibbles_and_no_mutation():
    w = torch.zeros(1, 64, dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        w[0, :4] = torch.tensor([-7, 7, -1, 0])
    original = w.detach().clone()
    a = pack(w, fraction=0)
    assert a['packed'][0, 0, :2].tolist() == [0xF1, 0x87]
    assert torch.equal(unpack(a), original.float())
    assert torch.equal(w, original) and w.grad is None
    x = torch.ones(2, 64)
    bias = torch.tensor([0.25])
    assert torch.equal(linear(x, a, bias), F.linear(x, original.float(), bias))
