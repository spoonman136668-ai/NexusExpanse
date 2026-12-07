import copy
import hashlib
import io
import json
import math
import random
import time

import pytest
import torch
from torch.nn import functional as F
from dead_neuron_reincarnation import ByteLM, GatedFFN, Recycler, pack_int8, unpack_int8


torch.set_num_threads(1)
SEEDS = (11, 23, 37, 53, 71)
DOMAINS = ('prose', 'code', 'instruction', 'logic', 'structured', 'math')
STEPS, WARMUP, BATCH = 72, 24, 8
ACTIVE = 1e-4


def fixture():
    f = GatedFFN(4, 4)
    with torch.no_grad():
        for p in f.parameters():
            p.zero_()
        f.up.weight[0, 0] = 1
        f.gate.weight[0, 0] = 1
        f.down.weight[0, 0] = 1
    x = torch.ones(2, 3, 4)
    opt = torch.optim.AdamW(f.parameters(), lr=.001, amsgrad=True)
    # Populate real moment buffers without altering the exact controlled weights.
    for p in f.parameters():
        p.grad = torch.zeros_like(p)
    opt.param_groups[0]['lr'] = 0.
    opt.step()
    opt.zero_grad(set_to_none=True)
    opt.param_groups[0]['lr'] = .001
    for p in f.parameters():
        for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            opt.state[p][name].fill_(.25)
    r = Recycler(f, fraction=.25, interval=1)
    r.observe(f.activations(x))
    return f, x, opt, r


def test_exact_zero_norm_split_and_slot_state():
    f, x, opt, r = fixture()
    old = f(x).detach().clone()
    ids = [(id(p), p.data_ptr(), p.numel()) for p in f.parameters()]
    receipt = r.recycle(1, opt, lambda: f(x), max_shock=0.)
    assert receipt.accepted and receipt.shock == 0.
    d, s = receipt.pairs[0]
    assert torch.equal(f(x), old)
    assert f.activations(x)[..., d].abs().min() > 0
    assert [(id(p), p.data_ptr(), p.numel()) for p in f.parameters()] == ids
    for p, axis in ((f.up.weight, 0), (f.gate.weight, 0), (f.down.weight, 1)):
        for name in ('exp_avg', 'exp_avg_sq', 'max_exp_avg_sq'):
            v = opt.state[p][name] if axis == 0 else opt.state[p][name].T
            assert torch.count_nonzero(v[d]) == 0
            assert torch.equal(v[[i for i in range(4) if i != d]], torch.full_like(v[[i for i in range(4) if i != d]], .25))
        assert opt.state[p]['step'].item() == 1


def test_reject_restores_weights_ema_optimizer_rng():
    f, x, opt, r = fixture()
    r.jitter = .1
    before = copy.deepcopy(f.state_dict())
    state = copy.deepcopy(opt.state_dict())
    ema, rng = r.ema.clone(), r.rng.get_state().clone()
    calls = 0
    def calibration():
        nonlocal calls
        calls += 1
        return f(x) + (10 if calls == 2 else 0)
    result = r.recycle(1, opt, calibration)
    assert not result.accepted and result.shock > .001
    assert all(torch.equal(v, before[k]) for k,v in f.state_dict().items())
    for key, vals in opt.state_dict()['state'].items():
        assert all(torch.equal(v, state['state'][key][k]) for k,v in vals.items())
    assert torch.equal(r.ema, ema) and torch.equal(r.rng.get_state(), rng)


def test_callback_exception_is_transactional():
    f,x,opt,r = fixture()
    before = copy.deepcopy(f.state_dict())
    calls = 0
    def bad():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('calibration failure')
        return f(x)
    with pytest.raises(RuntimeError, match='calibration failure'):
        r.recycle(1,opt,bad)
    assert all(torch.equal(v,before[k]) for k,v in f.state_dict().items())


def test_near_zero_dead_contribution_and_no_eligible():
    f,x,opt,r = fixture()
    with torch.no_grad():
        f.up.weight[1,0] = 1
        f.gate.weight[1,0] = 1
        f.down.weight[0,1] = 1e-5
        f.down.weight[0,2:] = 1
        f.up.weight[2:,0] = 1
        f.gate.weight[2:,0] = 1
    r.observe(f.activations(x))
    assert r.recycle(1,opt,lambda:f(x)).accepted
    r.ema.fill_(1)
    assert not r.recycle(2,opt,lambda:f(x)).accepted


def test_flag_off_training_byte_parity():
    torch.manual_seed(9)
    a = ByteLM(); b = copy.deepcopy(a)
    oa, ob = [torch.optim.AdamW(m.parameters(), lr=.002) for m in (a,b)]
    r = Recycler(b.ffn, fraction=0., interval=1)
    ids = torch.randint(0,256,(2,16))
    def forbidden():
        raise AssertionError('disabled callback invoked')
    for _ in range(3):
        for m,o in ((a,oa),(b,ob)):
            o.zero_grad(set_to_none=True)
            F.cross_entropy(m(ids[:,:-1]).flatten(0,1), ids[:,1:].flatten()).backward()
            o.step()
        r.observe(b.ffn.activations(b.context(ids)))
        assert not r.recycle(1,ob,forbidden).accepted
    assert r.ema is None
    assert all(torch.equal(v,b.state_dict()[k]) for k,v in a.state_dict().items())
    for sa,sb in zip(oa.state.values(),ob.state.values()):
        assert all(torch.equal(sa[k],sb[k]) for k in sa)
    assert torch.equal(a(ids),b(ids))


def test_prefix_causality_and_int8_roundtrip():
    torch.manual_seed(10)
    m = ByteLM().eval()
    with torch.no_grad():
        m.ffn.down.weight[:,0] = 0
    opt = torch.optim.AdamW(m.parameters())
    r = Recycler(m.ffn, interval=1)
    ids = torch.randint(0,256,(2,32))
    r.observe(m.ffn.activations(m.context(ids)))
    n = sum(p.numel() for p in m.parameters())
    receipt = r.recycle(1,opt,lambda:m(ids))
    assert receipt.accepted and receipt.shock <= .001
    assert sum(p.numel() for p in m.parameters()) == n
    assert not list(m.buffers())
    with torch.no_grad():
        for _ in range(100):
            x = torch.randint(0,256,(2,32)); cut = int(torch.randint(1,32,()).item())
            y = x.clone(); y[:,cut:] = torch.randint(0,256,y[:,cut:].shape)
            assert torch.equal(m(x)[:,:cut],m(y)[:,:cut])
    packed = pack_int8(m.state_dict())
    buf = io.BytesIO(); torch.save(packed,buf); buf.seek(0)
    restored = torch.load(buf,weights_only=True)
    repacked = pack_int8(unpack_int8(restored))
    for key,(q,s) in packed.items():
        assert torch.equal(q,restored[key][0]) and torch.equal(s,restored[key][1])
        assert torch.equal(q,repacked[key][0]) and torch.equal(s,repacked[key][1])
    a,b = copy.deepcopy(m),copy.deepcopy(m)
    a.load_state_dict(unpack_int8(packed)); b.load_state_dict(unpack_int8(restored))
    assert torch.equal(a(ids),b(ids))


def corpus(seed, split, domain, count):
    rng = random.Random(f'{seed}:{split}:{domain}')
    rows = []
    for _ in range(count):
        a,b,c = (rng.randrange(10,99) for _ in range(3))
        w = rng.choice(('oak','elm','ash','fir'))
        templates = dict(prose=f'{w} trees grow near stream {a}. birds rest on branch {b}.',
            code=f'def f{a}(x): return (x + {b}) ^ {c} # local test',
            instruction=f'copy {w}; put item {a} before {b}; keep case; end.',
            logic=f'if lamp {a} is on then relay {b} is off; case {c}.',
            structured=f'{{"id":{a},"name":"{w}","qty":{b},"ref":{c}}}',
            math=f'{a}+{b}={a+b}; {b}-{c}={b-c}; {a}*2={a*2}; sum={a+b+c}')
        raw = templates[domain].encode('utf-8')[:40].ljust(40,b' ')
        rows.append(list(raw))
    return torch.tensor(rows,dtype=torch.long)


def windows(parts):
    return {bytes(row[i:i+32]) for p in parts for row in p.tolist() for i in range(len(row)-31)}


def digest(parts):
    return hashlib.sha256(b''.join(bytes(row) for p in parts for row in p.tolist())).hexdigest()


@torch.no_grad()
def evaluate(model, data):
    return F.cross_entropy(model(data[:,:-1]).flatten(0,1),data[:,1:].flatten()).item()/math.log(2)


@torch.no_grad()
def active(model, data):
    a = model.ffn.activations(model.context(data)).abs().mean((0,1))
    return (a > ACTIVE).float().mean().item()


def trial(seed):
    start = time.perf_counter()
    torch.manual_seed(seed)
    train = [corpus(seed,'train',d,48 if d!='math' else 24) for d in DOMAINS]
    test = [corpus(seed,'heldout',d,16) for d in DOMAINS]
    anchor = corpus(seed,'anchor','prose',16)
    # Filter cross-partition 32-byte collisions, never inspect labels for selection.
    tw = windows(train)
    def clean(p, forbidden):
        keep = [row for row in p.tolist() if not windows([torch.tensor([row])]) & forbidden]
        assert keep
        return torch.tensor(keep)
    test = [clean(p,tw) for p in test]
    anchor = clean(anchor,tw|windows(test))
    assert not tw & windows(test) and not tw & windows([anchor]) and not windows(test)&windows([anchor])
    share = train[-1].numel()/sum(p.numel() for p in train)
    assert share <= .15
    data = torch.cat(train)
    g = torch.Generator().manual_seed(seed+1000)
    schedule = torch.randint(len(data),(WARMUP+STEPS,BATCH),generator=g)
    base = ByteLM()
    # Explicit dead-slot stress fixture, not a naturally pretrained production brain.
    with torch.no_grad():
        for p in (base.ffn.up.weight,base.ffn.gate.weight): p[:6].zero_()
        base.ffn.down.weight[:,:6].zero_()
    opt = torch.optim.AdamW(base.parameters(),lr=.003)
    def step(m,o,batch,r=None):
        o.zero_grad(set_to_none=True)
        x = m.context(batch[:,:-1]); acts = m.ffn.activations(x)
        if r is not None: r.observe(acts)
        logits = m.head(x+m.ffn.down(acts))
        F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten()).backward()
        o.step()
    for idx in schedule[:WARMUP]: step(base,opt,data[idx])
    base_anchor = evaluate(base,anchor)
    report = {'seed':seed,'math_share':share,'train_sha256':digest(train),'heldout_sha256':digest(test),'anchor_sha256':digest([anchor]),'base_anchor':base_anchor,'base_active':active(base,torch.cat(test))}
    for arm in ('adamw','reincarnate'):
        m = copy.deepcopy(base); o = torch.optim.AdamW(m.parameters(),lr=.003)
        o.load_state_dict(copy.deepcopy(opt.state_dict()))
        r = Recycler(m.ffn, interval=12, seed=seed) if arm=='reincarnate' else None
        receipts = []
        for i,idx in enumerate(schedule[WARMUP:],1):
            step(m,o,data[idx],r)
            if r is not None and i%12==0:
                receipts.append(r.recycle(i,o,lambda:m(data[:8,:-1])).__dict__)
        scores = {d:evaluate(m,p) for d,p in zip(DOMAINS,test)}
        report[arm] = dict(bpb=scores,macro_bpb=sum(scores.values())/6,
            active=active(m,torch.cat(test)),anchor_drift=evaluate(m,anchor)-base_anchor,
            steps=STEPS,receipts=receipts,params=sum(p.numel() for p in m.parameters()))
    report['seconds'] = time.perf_counter()-start
    return report


@pytest.mark.parametrize('seed',SEEDS)
def test_paired_cpu_smoke(seed):
    row = trial(seed)
    a,b = row['adamw'],row['reincarnate']
    assert a['params']==b['params'] and a['steps']==b['steps']==STEPS
    assert all(math.isfinite(v) for arm in (a,b) for v in arm['bpb'].values())
    assert all(not r['accepted'] or r['shock'] <= .001 for r in b['receipts'])
    print('PHASE126_RESULT '+json.dumps(row,sort_keys=True))


if __name__ == '__main__':
    for seed in SEEDS:
        print(json.dumps(trial(seed),sort_keys=True))
