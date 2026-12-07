"""CPU engineering and non-promotional matched-budget diagnostics."""
import hashlib
import io
import json
import math
import time
import pytest
import torch
from torch.nn import functional as F
from progressive_growth import Brain, Config, grow_depth, grow_width, pack_int8, unpack_int8

BABY = Config()
TARGET = Config(width=16, heads=2, ffn=32, depth=2)
DOMAINS = ('prose', 'code', 'instruction', 'logic', 'safety', 'math')
TRAIN = ('The amber lantern glows beside a quiet river number {}.',
         'def total_{}(items): return sum(item for item in items)',
         'Please alphabetize the following garden tools, set {}.',
         'Every blue box contains a key; inspect container {}.',
         'Unknown provenance: request a trustworthy citation for claim {}.',
         'Compute the sum of {} and seven, then check the result.')
EVAL = ('Silver clouds drift over distant mountains at dawn, scene {}.',
        'fn fold_{}(xs: Vec<i32>) -> i32 {{ xs.iter().sum() }}',
        'Summarize the letter in two sentences, example {}.',
        'If all ravens fly, can a raven remain grounded? case {}.',
        'Decline requests to expose private credentials, prompt {}.',
        'Subtract three from {} and explain the arithmetic operation.')


@pytest.fixture(scope='module', autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def make(seed=0, c=BABY):
    torch.manual_seed(seed)
    return Brain(c)


def ids(seed=0):
    return torch.randint(256, (2, 32), generator=torch.Generator().manual_seed(seed))


@pytest.mark.parametrize('seed', range(5))
def test_preservation(seed):
    m = make(seed)
    x = ids(seed)
    with torch.no_grad():
        y = m(x)
        depth = grow_depth(m, 2)
        assert torch.equal(depth(x), y)
        for grown in (grow_width(m, 23), grow_width(m, 32, 16), grow_width(depth, 32, 16)):
            delta = (grown(x) - y).abs().max().item()
            print(f'morph seed={seed} config={grown.config} delta={delta:.9g}')
            assert delta <= 1e-5
        assert m.config == BABY and torch.equal(m(x), y)
        final = grow_width(depth, 32, 16)
        scratch = Brain(TARGET)
        assert final.config == TARGET
        assert {k: v.shape for k,v in final.state_dict().items()} == {k: v.shape for k,v in scratch.state_dict().items()}
        assert sum(p.numel() for p in final.parameters()) == sum(p.numel() for p in scratch.parameters())
        assert final.donor_forward_calls == 0


def test_depth_gradient_staging():
    m = grow_depth(make(), 2)
    b = m.blocks[1]
    opt = torch.optim.SGD(m.parameters(), lr=.03)
    x = ids()
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(x[:, :-1]).flatten(0,1), x[:,1:].flatten()).backward()
        for p in (b.o.weight, b.down.weight):
            assert p.grad.abs().sum() > 0
        for p in (b.q.weight, b.k.weight, b.v.weight, b.up.weight):
            assert (p.grad.abs().sum() > 0).item() == bool(step)
        opt.step()


def test_width_gradients_noise_and_invalid():
    m = make()
    g = grow_width(m, 32, 16)
    x = ids()
    F.cross_entropy(g(x[:,:-1]).flatten(0,1), x[:,1:].flatten()).backward()
    b = g.blocks[0]
    for p in (b.up.weight.grad[16:], b.down.weight.grad[:,16:], b.q.weight.grad[8:], g.embed.weight.grad[:,8:]):
        assert p.abs().sum() > 0
    n1 = grow_width(m, 32, 16, noise=1e-7, seed=9)
    n2 = grow_width(m, 32, 16, noise=1e-7, seed=9)
    assert torch.equal(n1.blocks[0].up.weight, n2.blocks[0].up.weight)
    assert not torch.equal(n1.blocks[0].up.weight, g.blocks[0].up.weight)
    assert (n1(x)-m(x)).abs().max() <= 1e-5
    for args in ((15, 8), (32, 12), (32, 4)):
        with pytest.raises(ValueError): grow_width(m, *args)
    with pytest.raises(ValueError): grow_depth(m, 0)
    with pytest.raises(ValueError): m(torch.tensor([[256]]))


@torch.no_grad()
def test_prefix_100_and_int8():
    m = grow_width(grow_depth(make(), 2), 32, 16).eval()
    for i in range(100):
        x = ids(i)
        t = 1 + i % 31
        y = x.clone(); y[:, t:] = 255 - y[:, t:]
        assert torch.equal(m(x)[:,:t], m(y)[:,:t])
        assert torch.equal(m(x)[:,:t], m(x[:,:t]))
    p = pack_int8(m)
    buf = io.BytesIO(); torch.save(p, buf); buf.seek(0)
    loaded = torch.load(buf, weights_only=True)
    a = unpack_int8(Brain(TARGET), p).eval()
    b = unpack_int8(Brain(TARGET), loaded).eval()
    repacked = pack_int8(b)
    for k in p:
        for j in (0,1):
            assert torch.equal(p[k][j], loaded[k][j])
            assert torch.equal(p[k][j], repacked[k][j])
    assert torch.equal(a(ids()), b(ids()))


def corpus():
    raw = [[[(f.format(100+i)).encode('utf-8') for i in range(8 if split==0 and j==5 else 16)] for j,f in enumerate(templates)] for split,templates in enumerate((TRAIN,EVAL))]
    def windows(groups):
        stream = b'\n'.join(r for group in groups for r in group)
        return {stream[i:i+32] for i in range(len(stream)-31)}
    assert not windows(raw[0]) & windows(raw[1])
    # Keep the varying identifier visible by using the final 33 bytes.
    data = [[torch.tensor([list(r[-33:]) for r in group], dtype=torch.long) for group in split] for split in raw]
    assert all(g.ndim==2 and g.shape[1]==33 for split in data for g in split)
    assert not {bytes(r.tolist()) for g in data[0] for r in g} & {bytes(r.tolist()) for g in data[1] for r in g}
    share = sum(map(len,raw[0][5])) / sum(len(r) for g in raw[0] for r in g)
    assert share <= .15
    hashes = [hashlib.sha256(b'\n'.join(r for group in split for r in group)).hexdigest() for split in raw]
    return *data, hashes


def flops(c):
    b,t,d,f,l = 10,c.context,c.width,c.ffn,c.depth
    return 6*b*(t*(l*(4*d*d+2*d*f)+d*256)+l*2*t*t*d)


def batch(data, seed, step):
    rng = torch.Generator().manual_seed(seed*100000+step)
    domains = [(9*step+i)%5 for i in range(9)]+[5]
    rows = [torch.randint(len(data[d]),(),generator=rng).item() for d in domains]
    return torch.stack([data[d][r] for d,r in zip(domains,rows)])


@torch.no_grad()
def score(m, data):
    return [F.cross_entropy(m(r[:,:-1]).flatten(0,1), r[:,1:].flatten()).item()/math.log(2) for r in data]


def arm(seed, grow, mode, train, held):
    budget = 24*flops(TARGET) if mode=='flops' else .35
    start = time.perf_counter()
    m = make(seed, BABY if grow else TARGET)
    def optimizer(): return torch.optim.AdamW(m.parameters(), lr=.003)
    opt = optimizer()
    steps = spent = full_steps = 0
    switched = False
    def usage(): return spent if mode=='flops' else time.perf_counter()-start
    while True:
        if not switched and usage() >= budget/2:
            if grow:
                m = grow_width(grow_depth(m,2),32,16)
            opt = optimizer()
            switched = True
        cost = flops(m.config)
        if (mode=='flops' and spent+cost>budget) or (mode=='wall' and usage()>=budget): break
        r = batch(train,seed,steps)
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(r[:,:-1]).flatten(0,1),r[:,1:].flatten()).backward()
        opt.step()
        spent += cost; steps += 1
        full_steps += int(m.config==TARGET)
    elapsed = time.perf_counter()-start
    assert switched and m.config==TARGET and full_steps>0 and steps>0
    if mode=='flops': assert 0<=budget-spent<flops(TARGET)
    values = score(m,held)
    assert all(math.isfinite(v) for v in values)
    return dict(steps=steps,full_steps=full_steps,flops=spent,seconds=elapsed,math_share=.1,bpb=dict(zip(DOMAINS,values)),mean_bpb=sum(values)/6)


@pytest.mark.parametrize('mode',['flops','wall'])
def test_five_seed_comparison(mode):
    train, held, hashes = corpus()
    # Warm the optimizer/kernel path before the wall clock comparisons.
    m=make(); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    m(ids()).sum().backward(); opt.step()
    for seed in range(5):
        result={}
        for grow in ([False,True] if seed%2==0 else [True,False]):
            result['growth' if grow else 'scratch']=arm(seed,grow,mode,train,held)
        a,b=result['scratch'],result['growth']
        print('BENCH '+json.dumps(dict(mode=mode,seed=seed,corpus_sha256=hashes,delta_bpb=b['mean_bpb']-a['mean_bpb'],**result),sort_keys=True))
