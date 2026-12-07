import math
import random
import time
import pytest
import torch
from self_consistency_reranker import Candidate, select, complete, behavior_signature, canonical_answer


def test_flag_off():
    calls = []
    def sample(p, i, s):
        calls.append((p, i, s))
        return Candidate(b'\xff\x00\r\n', float('nan'))
    assert complete(b'\x00', sample, k=1, seed=9, mode='invalid') == b'\xff\x00\r\n'
    assert calls == [(b'\x00', 0, 9)]


def test_weighted_majority_and_stability():
    pool = [Candidate(b'Answer: 42', -1), Candidate(b'Final answer: **42**', -1), Candidate(b'43', -.5)]
    assert canonical_answer(select(pool)) == '42'
    assert select(pool, temp_w=10) == b'43'
    assert select([Candidate(b'a', -10000), Candidate(b'a', -10000), Candidate(b'b', -10000)]) == b'a'
    assert select([Candidate(b'a', -1), Candidate(b'b', -1)], seed=3) == select([Candidate(b'a', -1), Candidate(b'b', -1)], seed=3)


def test_behavior_and_invalid():
    p = ((-3,), (0,), (7,))
    a, b, c = b'def f(x): return x+x', b'def g(y):\n z=y*2\n return z', b'def f(x): return x+2'
    assert behavior_signature(a, p) == behavior_signature(b, p)
    assert behavior_signature(a, p) != behavior_signature(c, p)
    assert select([Candidate(a,-1), Candidate(b,-1), Candidate(c,-.5)], mode='behavior', probes=p) in (a,b)
    assert behavior_signature(b'def f(x): return True',p) != behavior_signature(b'def f(x): return 1',p)


@pytest.mark.parametrize('code', [b'import os\ndef f(x): return x', b'def f(x): return open("x")', b'def f(x): return x.__class__', b'def f(x): return x**100000', b'def f(x):\n while True: pass\n return x', b'def f(x): return 1 if x else open("x")', b'def f(x): return x//0', b'def f(x): return 10000000000000', b'def f(x): return [x]'])
def test_fail_closed(code):
    assert select([Candidate(code,-1)]*2, mode='behavior', probes=((1,),)) is None


def test_invalid_scores_and_bytes():
    assert select([Candidate(b'\xff',-1),Candidate(b'x',float('nan'))]) is None
    assert select([Candidate(b'a',1),Candidate(b'b',-1)]) == b'b'


def test_negative_controls():
    # Consensus cannot repair a shared misconception.
    pool = [Candidate(b'wrong',-1)]*5+[Candidate(b'right',-.5)]*3
    assert select(pool, temp_w=0) == b'wrong'
    a=b'def f(x): return x'
    b=b'def g(x): return x if x != 11 else 0'
    assert behavior_signature(a,((0,),(3,))) == behavior_signature(b,((0,),(3,)))
    assert behavior_signature(a,((11,),)) != behavior_signature(b,((11,),))


def test_model_invariants_and_prefix():
    torch.manual_seed(154)
    model = torch.nn.Embedding(256,256).eval()
    before = {k:v.detach().clone() for k,v in model.state_dict().items()}
    n = sum(p.numel() for p in model.parameters())
    def logits(raw):
        with torch.inference_mode():
            return model(torch.tensor(list(raw),dtype=torch.long))
    def sample(p,i,s):
        scores = logits(p)[-1].log_softmax(-1)
        b = int(scores.argmax()) if i == 0 else int(torch.multinomial(scores.exp(),1,generator=torch.Generator().manual_seed(s)))
        return Candidate(bytes([b]),float(scores[b]))
    rng=random.Random(154)
    for i in range(100):
        p=rng.randbytes(1+i%13); suffix=rng.randbytes(9)
        assert torch.equal(logits(p),logits(p+suffix)[:len(p)])
        assert complete(p,sample,k=1,seed=i)==sample(p,0,i).completion
        assert complete(p,sample,k=4,seed=i)==complete((p+suffix)[:len(p)],sample,k=4,seed=i)
    assert n==sum(p.numel() for p in model.parameters())
    assert all(torch.equal(v,before[k]) for k,v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    # Synthetic anchor: teacher-forced next-byte BPB, not real fw128.
    raw=b'fixed synthetic anchor'; target=torch.tensor(list(raw[1:]))
    def bpb():
        return float(torch.nn.functional.cross_entropy(logits(raw[:-1]),target)/math.log(2))
    baseline=bpb(); complete(raw,sample,k=8); assert bpb()-baseline==0.0


def benchmark():
    """Fixed generator; independent task truth, private correctness probes."""
    rows=[]
    for seed in (154,155,156,157,158):
        rng=random.Random(seed)
        for domain in ('coding','logic','math'):
            wins=[0,0,0]; elapsed=[0.,0.,0.]; count=80
            for _ in range(count):
                a=rng.randint(2,20); b=rng.randint(2,20)
                truth=a+b if domain=='math' else int(a>b)
                # Correlated wrong-majority cases plus high-confidence distractors.
                shared_wrong=rng.random()<.15
                pool=[]
                for i in range(8):
                    correct=rng.random()<(.12 if shared_wrong else .58)
                    error=1 if shared_wrong else rng.randint(1,5)
                    if domain=='coding':
                        offset=0 if correct else error
                        raw=(f'def f(x): return x*{a}+{b+offset}' if i%2 else f'def g(y):\n z={a}*y\n return z+{b+offset}').encode()
                    else:
                        value=truth if correct else truth+error
                        raw=(f'Answer: {value}' if i%2 else f'Final answer: **{value}**').encode()
                    pool.append(Candidate(raw,rng.uniform(-1.4,-.6) if correct else rng.uniform(-1.2,-.35)))
                mode='behavior' if domain=='coding' else 'answer'
                probes=((-2,),(0,),(3,))
                def correct_output(raw):
                    if raw is None: return False
                    if domain=='coding':
                        hidden=((11,),(-7,))
                        return behavior_signature(raw,hidden)==tuple(('int',a*x+b) for (x,) in hidden)
                    return canonical_answer(raw)==str(truth)
                methods=(lambda: select(pool[:1]),lambda: max(pool,key=lambda c:c.avg_logprob).completion,lambda: select(pool,mode=mode,probes=probes,seed=seed))
                for j, method in enumerate(methods):
                    start=time.perf_counter(); result=method(); elapsed[j]+=time.perf_counter()-start
                    wins[j]+=correct_output(result)
            rows.append((seed,domain,tuple(w/count for w in wins),tuple(t*1000/count for t in elapsed)))
    return rows


def test_synthetic_benchmark():
    rows=benchmark()
    for seed in (154,155,156,157,158):
        subset=[r[2] for r in rows if r[0]==seed]
        assert sum(r[2] for r in subset)>max(sum(r[0] for r in subset),sum(r[1] for r in subset))
    for row in rows: print(row)


if __name__=='__main__':
    for row in benchmark(): print(row)
