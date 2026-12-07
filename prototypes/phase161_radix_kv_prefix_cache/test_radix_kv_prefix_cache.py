"""Standalone synthetic correctness and cold-amortized CPU TTFT gates."""
import json
import math
import platform
import random
import statistics
import time

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from radix_kv_prefix_cache import RadixKVPrefixCache

NS = "toy-snapshot/fp32/cpu/full-causal/tenant-A"
SEEDS = (11, 23, 37, 53, 71)
CAP = 16 * 1024 * 1024


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(32, 96, bias=False)
        self.out = nn.Linear(32, 32, bias=False)

    def forward(self, x, past, start):
        q, k, v = self.qkv(x).reshape(-1, 3, 4, 8).permute(1, 2, 0, 3)
        if past is not None:
            k = torch.cat((past[0], k), dim=-2)
            v = torch.cat((past[1], v), dim=-2)
        # Explicit absolute causal mask: suffix query i sees keys <= start+i.
        mask = torch.arange(k.shape[-2]) <= (start + torch.arange(q.shape[-2]))[:, None]
        # Same kernel and mask rule in both arms. No synthetic delays.
        attended = F.scaled_dot_product_attention(q[None], k[None], v[None],
                                                  attn_mask=mask)[0]
        return x + self.out(attended.transpose(0, 1).reshape(-1, 32)), (k, v)


class ToyByteModel(nn.Module):
    def __init__(self, seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.embed = nn.Embedding(256, 32)
            self.position = nn.Embedding(4096, 32)
            self.layers = nn.ModuleList([Attention(), Attention()])
            self.head = nn.Linear(32, 256, bias=False)
        self.eval()
        self.forwarded = 0
        self.donor_forward_calls = 0

    @torch.no_grad()
    def forward(self, suffix, past=(), start=0):
        assert isinstance(suffix, bytes) and len(suffix) > 0
        assert not self.training
        assert (not past and start == 0) or all(k.shape[-2] == start and v.shape[-2] == start for k,v in past)
        self.forwarded += len(suffix)
        ids = torch.tensor(list(suffix), dtype=torch.long)
        x = self.embed(ids) + self.position(torch.arange(start, start + len(suffix)))
        full = []
        for i, layer in enumerate(self.layers):
            x, kv = layer(x, past[i] if past else None, start)
            full.append(kv)
        return self.head(x), tuple(full)


def cache(**kw):
    return RadixKVPrefixCache(namespace=NS, **kw)


def call(c, m, raw, **kw):
    return c.prefill(raw, m, namespace=NS, **kw)


def compare(c, m, raw, reused):
    baseline, expected_kv = m(raw)
    before = m.forwarded
    actual, actual_kv, hit = call(c, m, raw)
    assert hit == reused and m.forwarded - before == len(raw) - reused
    torch.testing.assert_close(actual, baseline[-1], rtol=0, atol=1e-5)
    for a, b in zip(actual_kv, expected_kv):
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y, rtol=0, atol=1e-5)
    return actual_kv


@pytest.mark.parametrize("bs", [64, 128])
def test_single_multi_exact_and_flag_off(bs):
    m = ToyByteModel(11)
    c = cache(block_size=bs)
    raw = bytes(range(256))[:2*bs]
    before = {k: v.clone() for k, v in m.state_dict().items()}
    compare(c, m, raw, 0)
    compare(c, m, raw, len(raw)-1)
    compare(c, m, raw + b"\x00\xff\xc3\xa9", len(raw))
    compare(c, m, raw + b"x" * (bs+3), len(raw))
    compare(c, m, raw + b"x" * (bs+5), len(raw)+bs)
    reference, _ = m(raw)
    n, hit = c.resident_bytes, c.block_count
    off, _, reused = call(c, m, raw, enabled=False)
    assert reused == 0 and torch.equal(reference[-1], off)
    assert (n, hit) == (c.resident_bytes, c.block_count)
    assert not isinstance(c, nn.Module)
    assert all(torch.equal(v, before[k]) for k,v in m.state_dict().items())
    assert m.donor_forward_calls == 0


def test_eight_forks_and_mutation_isolation():
    m, c = ToyByteModel(23), cache()
    shared = bytes(range(256))
    original = compare(c, m, shared, 0)
    # Publishing must not retain aliases to caller-owned input KV.
    for pair in original:
        for t in pair:
            t.fill_(999)
    ref = c.lookup(shared, namespace=NS)
    a = c.materialize(ref)
    b = c.materialize(ref)
    for ap, bp in zip(a,b):
        for x,y in zip(ap,bp):
            assert x.data_ptr() != y.data_ptr()
            x.zero_()
    clean = c.materialize(ref)
    assert all(torch.equal(x,y) for ap,bp in zip(b,clean) for x,y in zip(ap,bp))
    for i in range(8):
        fork = compare(c, m, shared + bytes([i])*17, len(shared))
        fork[0][0].add_(100)
    compare(c, m, shared + b"check", len(shared))
    assert m.donor_forward_calls == 0


def fake_kv(raw):
    v = torch.tensor(list(raw), dtype=torch.float32).reshape(1,-1,1)
    return ((v, v.clone()),)


def put(c, raw):
    c.publish(raw, fake_kv(raw), namespace=NS)


def length(c, raw):
    return c.lookup(raw, namespace=NS).length


def test_lru_cap_stale_handles_and_oversized():
    # One layer, K and V, 64 float32 values each: 512 bytes/block.
    c = cache(max_bytes=1024)
    a,b,d = (bytes([i])*64 for i in (1,2,3))
    put(c,a); put(c,b)
    stale = c.lookup(b, namespace=NS)
    assert length(c,a) == 64  # b is now least recently used.
    put(c,d)
    assert c.resident_bytes == 1024 and c.block_count == 2
    assert length(c,b) == 0 and length(c,a) == length(c,d) == 64
    with pytest.raises(KeyError):
        c.materialize(stale)
    put(c,a+b+d)
    assert length(c,a+b+d) == 128 and c.resident_bytes == 1024
    assert c.block_count == 2
    for limit in (0, 511):
        tiny = cache(max_bytes=limit)
        put(tiny,a)
        assert tiny.resident_bytes == tiny.block_count == length(tiny,a) == 0


def test_shared_root_survives_lru_and_missing_suffix_is_restored():
    c = cache(max_bytes=1536)
    a,b,d,e = (bytes([i])*64 for i in (1,2,3,4))
    put(c,a+b); put(c,d)
    # Access ancestor alone then other root, so descendant is older.
    assert length(c,a) == length(c,d) == 64
    put(c,e)
    assert length(c,a+b) == 64
    put(c,a+b)
    assert length(c,a+b) == 128 and c.resident_bytes <= 1536


def test_namespace_layout_raw_bytes_and_short_prompt():
    c, m = cache(), ToyByteModel(37)
    compare(c,m,b"\x00\xff",0)
    assert c.block_count == 0
    with pytest.raises(ValueError):
        c.lookup(b"x", namespace="other")
    with pytest.raises(TypeError):
        c.lookup("text", namespace=NS)
    with pytest.raises(ValueError):
        call(c,m,b"")
    raw = b"a"*64
    # Short prompt established the model KV signature.
    with pytest.raises(ValueError):
        put(c,raw)
    with pytest.raises(ValueError):
        c.materialize(cache().lookup(b"", namespace=NS))
    fresh = cache()
    with pytest.raises(ValueError):
        fresh.publish(raw, fake_kv(raw[:-1]), namespace=NS)
    assert fresh.resident_bytes == 0


def test_parent_hash_separates_identical_suffix_blocks():
    c = cache()
    a,b,s = (bytes([i])*64 for i in (1,2,3))
    put(c,a+s)
    assert length(c,b+s) == 0
    put(c,b+s)
    assert c.block_count == 4
    assert length(c,a+s) == length(c,b+s) == 128


def test_exact_prefix_causality_100_probes():
    rng = random.Random(53)
    m = ToyByteModel(53)
    worst = 0.0
    for i in range(100):
        n = 64 + i % 33
        prefix = rng.randbytes(n)
        a, _ = m(prefix + rng.randbytes(32))
        b, _ = m(prefix + rng.randbytes(32))
        worst = max(worst, (a[:n]-b[:n]).abs().max().item())
        c, independent = cache(), cache()
        call(c,m,prefix + b"a"*32)
        call(independent,m,prefix + b"b"*32)
        left = c.materialize(c.lookup(prefix, namespace=NS))
        right = independent.materialize(independent.lookup(prefix, namespace=NS))
        assert all(torch.equal(x,y) for ap,bp in zip(left,right) for x,y in zip(ap,bp))
        compare(c,m,prefix + b"b"*32,64)
    assert worst == 0.0


def prompts(seed, workload):
    text = ("System: Answer accurately.\n# repository\n"
            "def square(x): return x*x\n"
            "User: Explain the result. Café — 世界.\n").encode("utf-8")
    shared = (text * (2048 // len(text) + 1))[:2048]
    rng = random.Random(seed)
    # Printable raw bytes; deterministic inputs are not a quality corpus.
    additions = [bytes(rng.randrange(32,127) for _ in range(16)) for _ in range(8)]
    if workload == "multi_turn":
        return [shared + b"".join(additions[:i+1]) for i in range(8)]
    return [shared + x for x in additions]


def measure(model, requests, enabled):
    c = cache(max_bytes=CAP)
    times, outputs, hits = [], [], []
    peak = 0
    model.forwarded = 0
    for p in requests:
        t = time.perf_counter_ns()
        logits, kv, hit = call(c,model,p,enabled=enabled)
        # CPU eager completion: next byte selection (TTFT proxy).
        byte = int(logits.argmax())
        elapsed = time.perf_counter_ns() - t
        times.append(elapsed / 1e6)
        outputs.append((logits,byte))
        hits.append(hit)
        peak = max(peak,c.resident_bytes)
        del kv
    return times,outputs,hits,peak,model.forwarded


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("workload", ("multi_turn", "best_of_8"))
def test_benchmark_five_seed_cold_amortized_ttft(seed, workload):
    m = ToyByteModel(seed)
    req = prompts(seed,workload)
    measure(m,req,False); measure(m,req,True)  # paired warmup
    ratios, cold, cached, fresh, warm_cached, warm_fresh = [], [], [], [], [], []
    worst, peak = 0.0, 0
    for trial in range(3):
        order = (False,True) if trial%2 == 0 else (True,False)
        arms = {flag: measure(m,req,flag) for flag in order}
        f, c = arms[False], arms[True]
        assert f[2] == [0]*8 and c[2][0] == 0 and min(c[2][1:]) >= 2048
        assert f[4] == sum(map(len,req)) and c[4] == f[4]-sum(c[2])
        for (a,ab),(b,bb) in zip(f[1],c[1]):
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            worst = max(worst,(a-b).abs().max().item())
            assert ab == bb
        peak = max(peak,c[3])
        ratios.append(sum(f[0])/sum(c[0]))
        cold.append(c[0][0]); cached.append(sum(c[0])); fresh.append(sum(f[0]))
        warm_cached.extend(c[0][1:]); warm_fresh.extend(f[0][1:])
    row = dict(seed=seed,workload=workload,speedup=statistics.median(ratios),
               fresh_total_ms=statistics.median(fresh), cached_total_ms=statistics.median(cached),
               cached_cold_ms=statistics.median(cold),warm_cached_ms=statistics.median(warm_cached),
               warm_fresh_ms=statistics.median(warm_fresh),max_logit_error=worst,
               peak_kv_bytes=peak,forwarded_fresh=f[4],forwarded_cached=c[4])
    print("PHASE161",json.dumps(row,sort_keys=True),flush=True)
    assert m.donor_forward_calls == 0
    print("ENV",platform.platform(),torch.__version__,"threads",torch.get_num_threads())
    assert row["max_logit_error"] <= 1e-5 and row["peak_kv_bytes"] <= CAP
    assert math.isfinite(row["speedup"]) and row["speedup"] >= 3.0, row
