from copy import deepcopy
import io
import json
import math
import random
import pytest
import torch
from torch.nn import functional as F
from self_context_distillation import (Example, ByteProbe, GuardedTrainer,
    answer_logits, open_targets, loss, bpb, pack_int8)


@pytest.fixture(autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_raw_byte_alignment_and_teacher():
    torch.manual_seed(0)
    m = ByteProbe()
    e = Example(b'Rule: ', b'Q?', 'é!'.encode())
    z, y = answer_logits(m, [e], True)
    full = m(torch.tensor([list(e.doc+e.query+e.target[:-1])]))
    assert torch.equal(z, full[0, len(e.doc+e.query)-1:])
    assert y.tolist() == list(e.target)
    p = open_targets(m, [e], 2.)
    assert not p.requires_grad and p.grad_fn is None
    assert torch.allclose(p.sum(-1), torch.ones(3))
    assert all(x.grad is None for x in m.parameters())
    with pytest.raises(ValueError):
        Example(b'', b'', b'a')


def test_flag_off_and_no_inference_bloat():
    torch.manual_seed(1)
    m = ByteProbe()
    control = deepcopy(m)
    before = sum(p.numel() for p in m.parameters())
    keys = tuple(m.state_dict())
    e = [Example(b'foo', b'Q?', b'a')]
    a = torch.optim.SGD(m.parameters(), lr=.01)
    b = torch.optim.SGD(control.parameters(), lr=.01)
    guard = GuardedTrainer(m, a, lambda _: 0.)
    calls = []
    handle = m.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[1]))
    assert guard.step(e, enabled=False)[0]
    handle.remove()
    z, y = answer_logits(control, e)
    F.cross_entropy(z, y).backward()
    b.step()
    assert calls == [len(e[0].query)]
    assert all(torch.equal(v, control.state_dict()[k]) for k,v in m.state_dict().items())
    assert sum(p.numel() for p in m.parameters()) == before
    assert tuple(m.state_dict()) == keys and not tuple(m.buffers())
    assert guard.donor_forward_calls == 0
    assert torch.equal(m(torch.tensor([[1,2]])), control(torch.tensor([[1,2]])))


def test_prefix_causality_100_probes():
    torch.manual_seed(2)
    m = ByteProbe().eval()
    with torch.no_grad():
        for i in range(100):
            x = torch.randint(0,256,(2, 12))
            cut = i%11+1
            y = x.clone()
            y[:,cut:] = torch.randint(0,256,y[:,cut:].shape)
            assert torch.equal(m(x)[:,:cut], m(y)[:,:cut])
            assert torch.equal(m(x)[:,:cut], m(x[:,:cut]))


def test_int8_fixture_roundtrip():
    m = ByteProbe()
    packed = pack_int8(m.state_dict())
    f = io.BytesIO()
    torch.save(packed, f)
    f.seek(0)
    restored = torch.load(f, weights_only=True)
    repacked = pack_int8({k:q.float()*s for k,(q,s) in restored.items()})
    for k,(q,s) in packed.items():
        assert torch.equal(q,restored[k][0]) and torch.equal(s,restored[k][1])
        assert torch.equal(q,repacked[k][0]) and torch.equal(s,repacked[k][1])


def test_guard_rollback_and_exception():
    torch.manual_seed(3)
    m = ByteProbe()
    opt = torch.optim.AdamW(m.parameters(), lr=.1)
    e = [Example(b'foo', b'Q?', b'a')]
    guard = GuardedTrainer(m,opt,lambda _:0.)
    assert guard.step(e)[0]
    before = deepcopy(m.state_dict())
    state = deepcopy(opt.state_dict())
    rng = torch.get_rng_state().clone()
    guard.score = lambda _: .02
    ok, drift = guard.step(e)
    assert not ok and drift == .02
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    for k, s in state['state'].items():
        assert all(torch.equal(v,opt.state_dict()['state'][k][n]) for n,v in s.items())
    assert torch.equal(rng,torch.get_rng_state())
    guard.score = lambda _: float('nan')
    assert not guard.step(e)[0]
    def fail(_):
        raise RuntimeError('score failure')
    guard.score = fail
    with pytest.raises(RuntimeError):
        guard.step(e)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())


def fixture(seed):
    rng = random.Random(seed)
    keys = b'ABCDEFGH'
    values = b'abcdefgh'
    pairs = list(zip(keys,rng.sample(list(values),len(values))))
    templates = [b'Get %c?', b'Find %c!', b'Tell %c:']
    def fact(k,v,t):
        return Example(b'%c=%c;'%(k,v), t%k, bytes([v]))
    train = [fact(k,v,templates[0]) for k,v in pairs]
    recall = [fact(k,v,templates[1]) for k,v in pairs]
    para = [fact(k,v,templates[2]) for k,v in pairs]
    anchors = [Example(b'',b'Keep %c?'%k,bytes([v])) for k,v in zip(b'XYZ',b'uvw')]
    audit = [Example(b'',b'Keep %c!'%k,bytes([v])) for k,v in zip(b'XYZ',b'uvw')]
    distract = [Example(b'',b'Other %c?'%k,bytes([v])) for k,v in zip(b'IJ',b'mn')]
    pre = [fact(k,v,t) for k in keys for v in values for t in templates]
    # Pretraining sees generic randomizable lookup task, never a fixed map.
    return rng, train, recall, para, anchors, audit, distract, pre


@torch.no_grad()
def accuracy(m, rows, opened=False):
    z,y = answer_logits(m,rows,opened)
    return (z.argmax(-1)==y).float().mean().item()


def experiment(seed):
    torch.manual_seed(seed)
    rng, train, recall, para, anchors, audit, distract, pre = fixture(seed)
    m = ByteProbe()
    opt = torch.optim.AdamW(m.parameters(),lr=.01)
    # Pretrain lookup using all possible mappings, plus old knowledge.
    for _ in range(160):
        batch = rng.sample(pre,24)
        z,y = answer_logits(m,batch,True)
        za,ya = answer_logits(m,anchors+audit)
        opt.zero_grad()
        (F.cross_entropy(z,y)+F.cross_entropy(za,ya)).backward()
        opt.step()
    assert set(e.query for e in train).isdisjoint(e.query for e in recall+para)
    base = bpb(m,anchors)
    audit_base = bpb(m,audit)
    result = {'seed':seed,'open_accuracy':accuracy(m,train,True),
              'initial_recall':accuracy(m,recall),'math_share':0.,'arms':{}}
    # Frozen pre-update open targets; both arms pay the identical forward cost.
    for name,alpha in [('hard',0.),('distill',.5)]:
        student = deepcopy(m)
        opt = torch.optim.AdamW(student.parameters(),lr=.003)
        guard = GuardedTrainer(student,opt,lambda model:bpb(model,anchors))
        teacher = open_targets(student,train,2.)
        accepted = sum(guard.step(train,alpha=alpha,teacher=teacher)[0] for _ in range(40))
        immediate = accuracy(student,recall)
        for _ in range(10):
            guard.step(distract,enabled=False)
        result['arms'][name] = dict(accepted=accepted, immediate=immediate,
            recall=accuracy(student,recall), paraphrase=accuracy(student,para),
            guard_drift=bpb(student,anchors)-base, audit_drift=bpb(student,audit)-audit_base)
        assert guard.donor_forward_calls == 0
    return result


@pytest.mark.parametrize('seed',[11,23,37,51,79])
def test_five_seed_comparison(seed):
    r = experiment(seed)
    print('PHASE129 '+json.dumps(r,sort_keys=True))
    assert r['math_share'] <= .15
    for a in r['arms'].values():
        assert a['guard_drift'] <= .01
        assert all(math.isfinite(v) for v in a.values())
        assert 0 <= a['recall'] <= 1 and 0 <= a['paraphrase'] <= 1
