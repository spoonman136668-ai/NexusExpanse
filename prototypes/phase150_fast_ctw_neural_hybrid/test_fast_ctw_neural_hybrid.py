import hashlib
import math
import platform
import random
import statistics
import time
from collections import Counter

import pytest
import torch
from fast_ctw_neural_hybrid import FastCTW, FastCTWNeuralHybrid, CAP

SEEDS = range(150, 155)
DOMAINS = ('code', 'logs', 'prose')
MODES = ('geometric', 'arithmetic')

@pytest.fixture(scope='module', autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

class SlowReference:
    """Independent dense recursion using direct posterior weights."""
    def __init__(self, depth, capacity):
        self.depth, self.capacity = depth, capacity
        self.nodes = {b'': (Counter(), .5)}
        self.history = b''

    def _distribution(self, key, target=None):
        if key not in self.nodes:
            if target is None or len(self.nodes) == self.capacity:
                return torch.full((256,), 1/256, dtype=torch.float64)
            self.nodes[key] = Counter(), .5
        counts, weight = self.nodes[key]
        kt = torch.tensor([counts[x]+.5 for x in range(256)], dtype=torch.float64)
        kt /= kt.sum()
        if len(key) == self.depth:
            out = kt
        else:
            if len(key) == len(self.history):
                split = torch.full((256,), 1/256, dtype=torch.float64)
            else:
                split = self._distribution(self.history[:len(key)+1], target)
            out = weight*kt + (1-weight)*split
            if target is not None:
                weight = float(weight*kt[target]/out[target])
        if target is not None:
            counts[target] += 1
            self.nodes[key] = counts, weight
        return out

    def predict(self):
        return self._distribution(b'')

    def observe(self, byte):
        self._distribution(b'', byte)
        self.history = (bytes([byte])+self.history)[:self.depth]

@pytest.mark.parametrize('depth,capacity', [(0,1),(3,4),(4,128)])
def test_reference_and_simplex(depth,capacity):
    rng = random.Random(150)
    model, ref = FastCTW(depth,capacity), SlowReference(depth,capacity)
    for b in rng.choices(range(8), k=200):
        p = model.predict()
        assert p.data_ptr() == model.output.data_ptr()
        assert abs(float(p.sum())-1) <= 1e-12 and bool((p>0).all())
        torch.testing.assert_close(p, ref.predict(), atol=2e-14, rtol=2e-12)
        model.observe(b); ref.observe(b)
    assert model.nodes == len(ref.nodes)

def test_causality_100():
    rng = random.Random(15000)
    worst = 0.
    for i in range(100):
        prefix = rng.choices(range(32), k=1+i%17)
        left = prefix + rng.choices(range(128),k=7)
        right = prefix + rng.choices(range(128,256),k=7)
        def run(stream):
            h = FastCTWNeuralHybrid(mode=MODES[i%2],max_nodes=128)
            c = FastCTW(max_nodes=128)
            out=[]; prev=0
            for b in stream:
                logits = -abs(torch.arange(256,dtype=torch.float32)-prev)/32
                out.append(torch.stack((h.predict(logits),c.predict().clone())))
                h.observe(b); c.observe(b); prev=b
            return torch.stack(out)
        a,b = run(left),run(right)
        worst = max(worst,float((a[:len(prefix)+1]-b[:len(prefix)+1]).abs().max()))
    print('prefix probes=100 max discrepancy=',worst)
    assert worst == 0.0

def test_off_identity_and_resource_contract():
    logits = torch.randn(256, generator=torch.Generator().manual_seed(150),requires_grad=True)
    h = FastCTWNeuralHybrid(enabled=False)
    assert h.predict(logits) is logits
    h.observe(255)
    assert h.ctw is None and h.memory_bytes()==0 and h.pending is None
    assert h.donor_forward_calls==h.added_neural_parameters==h.added_kv_cache_bytes==0
    enabled = FastCTWNeuralHybrid()
    assert enabled.memory_bytes() <= CAP
    before = enabled.ctw.memory_bytes()
    for byte in random.Random(150).choices(range(256),k=10000):
        enabled.ctw.observe(byte)
    assert enabled.ctw.nodes==enabled.ctw.max_nodes
    assert abs(float(enabled.ctw.predict().sum())-1)<1e-12
    assert enabled.ctw.memory_bytes() <= before+1024
    assert enabled.memory_bytes() <= CAP
    print('bounded owned-state bytes=', enabled.memory_bytes())

@pytest.mark.parametrize('mode',MODES)
def test_mixing_and_hedge(mode):
    h=FastCTWNeuralHybrid(mode=mode,max_nodes=32)
    logits=torch.linspace(-3,3,256,requires_grad=True)
    neural=logits.detach().double().softmax(0)
    p=h.predict(logits).exp()
    expected=(neural+1/256)/2 if mode=='arithmetic' else neural.sqrt()
    expected=expected/expected.sum()
    torch.testing.assert_close(p,expected,atol=1e-14,rtol=1e-12)
    assert not p.requires_grad
    assert abs(float(p.sum())-1)<1e-12
    with pytest.raises(RuntimeError): h.predict(logits)
    with pytest.raises(ValueError): h.observe(256)
    h.observe(0)
    assert h.ctw_weight > .5
    with pytest.raises(RuntimeError): h.observe(0)
    with pytest.raises(ValueError): h.predict(torch.full((256,),float('nan')))
    assert h.pending is None

def corpus(seed,domain,training=False):
    rng=random.Random(seed+(100000 if training else 0))
    lines=[]
    for i in range(56):
        n=rng.randrange(10000,99999)
        if domain=='code':
            line=(f'def read_{n}(value): return value + {i%7}\n' if training else
                  f'def parse_{n}(item):\n    return item * {i%7+1}\n')
        elif domain=='logs':
            line=(f'INFO worker={n} status=ready job={i}\n' if training else
                  f'WARN task={n} state=retry count={i%7}\n')
        else:
            line=(f'The garden has {n} stones and a quiet path.\n' if training else
                  f'A river carries {n} leaves toward the old bridge.\n')
        lines.append(line)
    return ''.join(lines).encode('utf-8')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def fit_neural(seed):
    torch.manual_seed(seed)
    model=torch.nn.Embedding(256,256)
    train=[corpus(seed,d,True) for d in DOMAINS]
    data=b''.join(train)
    x=torch.tensor([0]+list(data[:-1]),dtype=torch.long)
    y=torch.tensor(list(data),dtype=torch.long)
    opt=torch.optim.AdamW(model.parameters(),lr=.1)
    for _ in range(32):
        opt.zero_grad(); loss=torch.nn.functional.cross_entropy(model(x),y)
        loss.backward(); opt.step()
    opt.zero_grad(set_to_none=True); model.eval(); model.requires_grad_(False)
    print('train hashes',seed,[digest(b) for b in train])
    return model

def test_cpu_latency():
    print('environment',platform.platform(),platform.python_version(),torch.__version__)
    medians=[]
    for seed in SEEDS:
        streams={d:corpus(seed,d) for d in DOMAINS}
        streams['random']=bytes(random.Random(seed).choices(range(256),k=4096))
        for d,stream in streams.items():
            c=FastCTW(); times=[]
            for i,b in enumerate(stream):
                start=time.perf_counter_ns()
                c.predict(); c.observe(b)
                elapsed=(time.perf_counter_ns()-start)/1000
                if i>=256: times.append(elapsed)
            median=statistics.median(times); medians.append(median)
            p95=sorted(times)[math.ceil(.95*len(times))-1]
            print(f'latency seed={seed} {d} median={median:.3f} p95={p95:.3f} us nodes={c.nodes}')
    assert max(medians)<=60.0

@torch.no_grad()
def score(model,stream):
    c=FastCTW(); hybrids=[FastCTWNeuralHybrid(mode=m) for m in MODES]
    logits=model(torch.tensor([0]+list(stream[:-1]),dtype=torch.long))
    nll=[0.]*4
    for row,b in zip(logits,stream):
        nll[0]-=float(row.double().log_softmax(0)[b])
        nll[1]-=math.log(float(c.predict()[b])); c.observe(b)
        for i,h in enumerate(hybrids,2):
            nll[i]-=float(h.predict(row)[b]); h.observe(b)
    return [v/(len(stream)*math.log(2)) for v in nll]

def test_five_seed_adaptation_gate():
    failures=[]
    for seed in SEEDS:
        model=fit_neural(seed); frozen=model.weight.detach().clone()
        print('frozen neural sha256',digest(bytes(frozen.contiguous().view(torch.uint8).flatten().tolist())))
        rows=[]
        for domain in DOMAINS:
            stream=corpus(seed,domain)
            assert stream!=corpus(seed,domain,True)
            values=score(model,stream); rows.append(values)
            print(f'BPB seed={seed} {domain} sha256={digest(stream)} neural/ctw/geo/arith: '+ ' '.join(f'{v:.6f}' for v in values))
            assert all(math.isfinite(v) and v>=0 for v in values)
            if domain in ('code','prose'):
                for i,mode in enumerate(MODES,2):
                    if values[i]>min(values[:2]): failures.append((seed,domain,mode,values))
        mean=[statistics.mean(col) for col in zip(*rows)]
        print('macro',seed,mean)
        for i,mode in enumerate(MODES,2):
            if not (mean[i]<mean[0] and mean[i]<=mean[1]): failures.append((seed,'macro',mode,mean))
        assert torch.equal(model.weight,frozen) and all(p.grad is None and not p.requires_grad for p in model.parameters())
    assert not failures, f'Frozen synthetic adaptation gate failed: {failures}'
