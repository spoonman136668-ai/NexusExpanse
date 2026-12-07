import copy
import io
import math
import pytest
import torch
from torch.nn import functional as F
from reversible_transformer import ReversibleTransformer, cache_bytes, pack_int8, load_int8


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def model(seed, depth=4):
    torch.manual_seed(seed)
    return ReversibleTransformer(width=16, heads=2, depth=depth)


@pytest.mark.parametrize('depth', [4, 8, 16])
def test_gradients(depth):
    m = model(42, depth)
    x = torch.randn(2, 7, m.width)
    a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
    reference = copy.deepcopy(m)
    y, z = m.hidden(a), reference.hidden(b, False)
    assert torch.equal(y, z)
    dy = torch.randn_like(y)
    y.backward(dy)
    z.backward(dy)
    pairs = [(a.grad, b.grad)] + [(p.grad, q.grad) for p, q in zip(m.blocks.parameters(), reference.blocks.parameters())]
    error = max((p-q).abs().max().item() for p, q in pairs)
    print(f'depth={depth} max_abs_grad_error={error:.9g}')
    assert error <= 1e-4
    for p, q in pairs:
        torch.testing.assert_close(p, q, atol=1e-4, rtol=1e-4)


def saved_stats(m, reversible):
    x = torch.randn(2, 7, m.width, requires_grad=True)
    param_storages = {p.untyped_storage().data_ptr() for p in m.parameters()}
    counts = [0, 0]
    unique = {}
    def pack(t):
        storage = t.untyped_storage()
        ptr = storage.data_ptr()
        if ptr not in param_storages:
            counts[0] += 1
            counts[1] += t.numel() * t.element_size()
            unique[ptr] = storage.nbytes()
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        y = m.hidden(x, reversible)
    # All forward-saved tensors are alive here; exclude parameter storage.
    stats = (*counts, sum(unique.values()))
    y.sum().backward()
    assert x.grad is not None
    return stats


def test_saved_activations():
    rev, ref = [], []
    for depth in (4, 8, 16):
        m = model(8, depth)
        rev.append(saved_stats(m, True))
        ref.append(saved_stats(m, False))
        print(f'depth={depth} reversible={rev[-1]} ordinary={ref[-1]} (count, logical bytes, unique storage bytes)')
    assert rev == [rev[0]] * 3
    assert rev[0] == (1, 2*7*16*4, 2*7*16*4)
    for j in range(3):
        assert ref[2][j] - ref[1][j] == 2 * (ref[1][j] - ref[0][j])
        assert ref[1][j] > ref[0][j] > rev[0][j]
    # Logical tensor count/bytes are exactly linear; unique storage has
    # a fixed intercept from the shared input allocation.
    for j in (0, 1):
        assert ref[2][j] == 4 * ref[0][j]
        assert ref[1][j] == 2 * ref[0][j]


def test_prefix_and_streaming():
    m = model(22, 4).eval()
    max_stream = 0.
    with torch.no_grad():
        for i in range(100):
            ids = torch.randint(0, 256, (2, 8))
            full = m(ids)
            n = i % 7 + 1
            assert torch.equal(full[:, :n], m(ids[:, :n]))
            altered = ids.clone(); altered[:, n:] = (altered[:, n:] + 1) % 256
            assert torch.equal(full[:, :n], m(altered)[:, :n])
            if i < 5:
                cache = None; chunks = []
                for t in range(ids.size(1)):
                    logits, cache = m.step(ids[:, t:t+1], cache)
                    chunks.append(logits)
                    assert cache_bytes(cache) == len(m.blocks)*2*2*(t+1)*(m.width//2)*4
                    assert all(k.shape == v.shape == (2, 2, t+1, 4) for k,v in cache)
                max_stream = max(max_stream, (full-torch.cat(chunks,1)).abs().max().item())
                assert torch.equal(full, m(ids, False))
    print(f'prefix_max=0.0 stream_max={max_stream:.9g}')
    assert max_stream <= 1e-5
    assert m.donor_forward_calls == 0


def test_int8_round_trip():
    m = model(19)
    packed = pack_int8(m)
    buf = io.BytesIO(); torch.save(packed, buf); original = buf.getvalue()
    buf.seek(0); restored = torch.load(buf, weights_only=True)
    for key in packed:
        for a,b in zip(packed[key],restored[key]):
            assert torch.equal(a,b)
    m2 = model(0); load_int8(m2, restored)
    repacked = pack_int8(m2)
    for key in packed:
        for a,b in zip(packed[key],repacked[key]):
            assert torch.equal(a,b)
    buf2 = io.BytesIO(); torch.save(repacked, buf2)
    assert original == buf2.getvalue()
    m3 = model(1); load_int8(m3, packed)
    ids = torch.arange(8).unsqueeze(0)
    with torch.no_grad():
        assert torch.equal(m2(ids), m3(ids))


@pytest.mark.parametrize('seed', [11, 23, 37, 53, 71])
def test_tiny_cpu_bpb(seed):
    a = model(seed, 4); b = copy.deepcopy(a)
    opts = [torch.optim.SGD(m.parameters(), lr=.005) for m in (a,b)]
    # Synthetic raw-byte stream: no real-domain or knowledge claim.
    generator = torch.Generator().manual_seed(seed + 1000)
    train = torch.randint(0, 256, (6,2,9), generator=generator)
    holdout = torch.randint(0, 256, (2,9), generator=generator)
    for ids in train:
        for m,opt,rev in zip((a,b),opts,(True,False)):
            opt.zero_grad(set_to_none=True)
            logits = m(ids[:,:-1],rev)
            loss = F.cross_entropy(logits.flatten(0,1), ids[:,1:].flatten())
            loss.backward(); opt.step()
    with torch.no_grad():
        scores = [F.cross_entropy(m(holdout[:,:-1],rev).flatten(0,1), holdout[:,1:].flatten()).item()/math.log(2) for m,rev in ((a,True),(b,False))]
    print(f'seed={seed} rev_bpb={scores[0]:.9f} ordinary_bpb={scores[1]:.9f} delta={scores[0]-scores[1]:+.9f}')
    assert abs(scores[0]-scores[1]) <= 1e-4


def test_fail_closed_and_frozen_parameters():
    m = model(12)
    x = torch.randn(1,3,m.width, requires_grad=True)
    with pytest.raises(ValueError, match='FP32'):
        m.hidden(x.double())
    with torch.autocast('cpu', dtype=torch.bfloat16):
        with pytest.raises(ValueError, match='autocast'):
            m.hidden(x)
    next(m.blocks.parameters()).requires_grad_(False)
    m.hidden(x).sum().backward()
    assert next(m.blocks.parameters()).grad is None
    y = m.hidden(x)
    with torch.no_grad():
        next(m.blocks.parameters()).add_(1)
    with pytest.raises(RuntimeError):
        y.sum().backward()
