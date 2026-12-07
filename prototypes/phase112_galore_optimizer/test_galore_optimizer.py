"""CPU standalone engineering and synthetic held-out comparison."""
import copy
import io
import json
import math
import statistics
import time
import hashlib
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from galore_optimizer import GaLoreAdamW, make_optimizer, state_bytes


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def projected(p, **kw):
    return GaLoreAdamW([{"params": [p], "galore": True}], **kw)


@pytest.mark.parametrize("shape", [(64, 64), (32, 96), (96, 32)])
def test_state_memory_and_update(shape):
    torch.manual_seed(2)
    p = nn.Parameter(torch.randn(shape))
    q = nn.Parameter(p.detach().clone())
    a, b = projected(p), torch.optim.AdamW([q], foreach=False)
    g = torch.randn_like(p)
    p.grad, q.grad = g.clone(), g.clone()
    before = p.detach().clone()
    a.step(); b.step()
    s = a.state[p]
    r = min(shape) // 8
    assert s["basis"].shape == (min(shape), r)
    torch.testing.assert_close(s["basis"].T @ s["basis"], torch.eye(r), atol=1e-5, rtol=0)
    expected = 4 * r * (min(shape) + 2 * max(shape)) + 4
    assert state_bytes(a) == expected
    assert state_bytes(b) / expected >= 3
    assert not torch.equal(before, p)
    print(f"STATE {shape}: {state_bytes(b)}/{expected} = {state_bytes(b)/expected:.4f}x")


def test_full_rank_accumulated_update_and_decay():
    p = nn.Parameter(torch.zeros(8, 8))
    opt = projected(p, lr=0.1, rank_divisor=4, update_gap=1, weight_decay=0)
    for i in range(0, 8, 2):
        g = torch.zeros_like(p)
        g[i, i], g[i+1, i+1] = 2, 1
        p.grad = g
        before = p.detach().clone()
        opt.step()
        assert torch.linalg.matrix_rank(p.detach() - before) == 2
        assert opt.state[p]["age"] == 1
    assert torch.linalg.matrix_rank(p.detach()) == 8
    q = nn.Parameter(torch.ones(8, 8))
    opt = projected(q, lr=0.1, weight_decay=0.2)
    q.grad = torch.zeros_like(q)
    opt.step()
    torch.testing.assert_close(q, torch.full_like(q, 0.98), atol=0, rtol=0)


class ByteLM(nn.Module):
    """Tiny causal byte model, not NexusExpanse or a production KV implementation."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(256, 32)
        self.qkv = nn.Linear(32, 96)
        self.mix = nn.Linear(32, 32)
        self.ff = nn.Linear(32, 32)
        self.norm = nn.LayerNorm(32)
        self.lm_head = nn.Linear(32, 256)
        self.donor_forward_calls = 0

    def forward(self, x):
        h = self.embedding(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        mask = torch.ones(x.size(1), x.size(1), dtype=torch.bool, device=x.device).tril()
        z = ((q @ k.transpose(-2, -1)) / math.sqrt(32)).masked_fill(~mask, -torch.inf)
        h = h + self.mix(z.softmax(-1) @ v)
        return self.lm_head(self.norm(h + self.ff(h).tanh()))


def update(model, opt, x):
    opt.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
    loss.backward()
    opt.step()
    return loss.detach()


def assert_exact(a, b):
    if torch.is_tensor(a):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.contiguous().view(-1).view(torch.uint8), b.contiguous().view(-1).view(torch.uint8))
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            assert_exact(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_exact(x, y)
    else:
        assert a == b


def test_checkpoint_exact_resume():
    torch.manual_seed(7)
    model = ByteLM()
    opt = make_optimizer(model, optimizer="galore", update_gap=3)
    batches = torch.randint(0, 256, (8, 2, 13))
    for x in batches[:2]:
        update(model, opt, x)
    buf = io.BytesIO()
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "rng": torch.get_rng_state()}, buf)
    for x in batches[2:]:
        update(model, opt, x)
    buf.seek(0)
    saved = torch.load(buf, weights_only=True)
    other = ByteLM()
    other.load_state_dict(saved["model"])
    resumed = make_optimizer(other, optimizer="galore")
    resumed.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    for x in batches[2:]:
        update(other, resumed, x)
    assert_exact(model.state_dict(), other.state_dict())
    assert_exact(opt.state_dict(), resumed.state_dict())


def test_flag_off_exclusions_and_inference():
    torch.manual_seed(9)
    a, b = ByteLM(), None
    b = copy.deepcopy(a)
    c = copy.deepcopy(a)
    x = torch.randint(0, 256, (2, 17))
    native = torch.optim.AdamW(a.parameters(), lr=0.002)
    flagoff = make_optimizer(b, optimizer="adamw", lr=0.002)
    assert type(flagoff) is torch.optim.AdamW
    before = c(x).detach()
    keys = tuple(c.state_dict())
    count = sum(p.numel() for p in c.parameters())
    ga = make_optimizer(c, optimizer="galore", lr=0.002)
    assert_exact(before, c(x).detach())
    assert tuple(c.state_dict()) == keys and sum(p.numel() for p in c.parameters()) == count
    assert not list(c.buffers())  # no cache, not a production KV measurement
    active = {id(p) for g in ga.param_groups if g["galore"] for p in g["params"]}
    assert active == {id(c.qkv.weight), id(c.mix.weight), id(c.ff.weight)}
    for _ in range(3):
        update(a, native, x); update(b, flagoff, x); update(c, ga, x)
    assert_exact(a.state_dict(), b.state_dict())
    assert_exact(native.state_dict(), flagoff.state_dict())
    assert_exact(a(x), b(x))
    assert a.donor_forward_calls == b.donor_forward_calls == c.donor_forward_calls == 0
    with torch.no_grad():
        for _ in range(100):
            x = torch.randint(0, 256, (2, 17))
            y = x.clone(); y[:, 8:] = torch.randint(0, 256, (2, 9))
            assert_exact(c(x)[:, :8], c(y)[:, :8])


def test_invalid_and_no_grad():
    p = nn.Parameter(torch.ones(8, 8))
    with pytest.raises(ValueError):
        projected(p, update_gap=0)
    with pytest.raises(ValueError):
        projected(nn.Parameter(torch.ones(8, 8, dtype=torch.bfloat16)))
    opt = projected(p)
    opt.step()
    assert not opt.state
    p.grad = torch.full_like(p, float("nan"))
    with pytest.raises(ValueError):
        opt.step()
    assert not opt.state and torch.equal(p, torch.ones_like(p))


# These fixed strings are synthetic smoke data, not an external benchmark.
DATA = {
    "prose": ("The quiet harbor rested under a silver sky. A small boat drifted toward the shore. ", "A calm river carried leaves past an old bridge. The sky turned gray at dusk. "),
    "code": ("def double(x):\n    return x + x\nclass Box:\n    value = 2\n", "def triple(n):\n    return n * 3\nclass Bag:\n    size = 4\n"),
    "instruction": ("List the colors in order. Keep the answer brief. Sort the names by last letter. ", "Name two kinds of fruit. Use one line. Arrange the words by their length. "),
    "science": ("Water vapor cools into droplets. Roots absorb water and minerals from soil. ", "Ice melts when heated. Green plants use sunlight to make sugars. "),
    "math": ("2 + 3 = 5; 4 * 2 = 8; 9 - 1 = 8. ", "3 + 4 = 7; 5 * 2 = 10; 8 - 3 = 5. "),
    "calibration": ("I do not know the answer. Check the source before making a confident claim. ", "There is not enough evidence. Say when a conclusion is uncertain. "),
}
SEEDS = (11, 23, 37, 41, 53)


def windows(text):
    raw = text.encode("utf-8")
    return {raw[i:i+32] for i in range(len(raw)-31)}


def smoke():
    train = {k: a.encode() for k, (a, _) in DATA.items()}
    held = {k: b.encode() for k, (_, b) in DATA.items()}
    assert not (set.union(*(windows(a) for a, _ in DATA.values())) & set.union(*(windows(b) for _, b in DATA.values())))
    source_share = len(train["math"]) / sum(map(len, train.values()))
    assert source_share <= .15
    # Sample domains in proportion to byte count, not uniformly by domain.
    # Exact quota per seed ensures actual presented bytes meet the cap.
    names = list(train)
    counts = [int(360 * len(train[k]) / sum(map(len, train.values()))) for k in names]
    counts[0] += 360 - sum(counts)
    labels = [k for k, n in zip(names, counts) for _ in range(n)]
    share = labels.count("math") / len(labels)
    assert share <= .15
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        base = ByteLM()
        gen = torch.Generator().manual_seed(seed + 1000)
        batches = []
        for i in torch.randperm(360, generator=gen).tolist():
            raw = train[labels[i]]
            start = int(torch.randint(len(raw)-24, (1,), generator=gen))
            batches.append(list(raw[start:start+25]))
        batches = torch.tensor(batches).reshape(60, 6, 25)
        arms = {}
        for arm in (("adamw", "galore") if seed % 4 == 3 else ("galore", "adamw")):
            model = copy.deepcopy(base)
            opt = make_optimizer(model, optimizer=arm, lr=.003, **({"update_gap": 10} if arm == "galore" else {}))
            times = []
            for x in batches:
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()).backward()
                t = time.perf_counter(); opt.step(); times.append(time.perf_counter()-t)
            scores = {}
            with torch.no_grad():
                for k, raw in held.items():
                    x = torch.tensor(list(raw))[None, :]
                    scores[k] = float(F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()) / math.log(2))
            arms[arm] = {"bpb": scores, "macro": statistics.mean(scores.values()), "state_bytes": state_bytes(opt), "median_step_ms": statistics.median(times)*1000, "p95_step_ms": sorted(times)[56]*1000}
        rows.append({"seed": seed, **arms})
    return {"source_math_share": source_share, "sampled_math_share": share, "data_sha256": hashlib.sha256(json.dumps(DATA, sort_keys=True).encode()).hexdigest(), "rows": rows}


def test_five_seed_heldout_smoke():
    result = smoke()
    for row in result["rows"]:
        for arm in ("adamw", "galore"):
            assert all(math.isfinite(v) and v > 0 for v in row[arm]["bpb"].values())
        assert row["galore"]["state_bytes"] < row["adamw"]["state_bytes"]
    print("SMOKE_JSON=" + json.dumps(result, sort_keys=True))
