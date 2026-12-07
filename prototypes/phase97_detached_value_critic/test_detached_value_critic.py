import copy
import math
import random

import pytest
import torch
import torch.nn.functional as F

from detached_value_critic import (
    BASE_PARAMS, MAX_CRITIC_PARAMS, DetachedValueCritic, Int8Critic,
    ToyRawByteTransformer, best_of_n_select, critic_loss, fit_temperature, expected_calibration_error,
    pack_candidates, quantize_int8, train_critic_step,
)


@pytest.fixture(scope='module', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def models(seed=97):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return ToyRawByteTransformer().eval(), DetachedValueCritic(32).eval()


def bpb(logits, ids):
    return F.cross_entropy(logits[:,:-1].reshape(-1,256),ids[:,1:].reshape(-1))/math.log(2)


def test_budget_and_raw_byte_domain():
    m,c = models()
    assert m.byte.num_embeddings == m.lm.out_features == 256
    assert c.parameter_count == 128*32+257
    assert DetachedValueCritic(1905).parameter_count <= MAX_CRITIC_PARAMS
    with pytest.raises(ValueError): DetachedValueCritic(1906)
    with pytest.raises(ValueError): m(torch.tensor([[256]]))
    assert BASE_PARAMS == 122_100_000


def test_exact_logits_gradients_weights_bpb_and_optimizer_state():
    m,c = models()
    ref = copy.deepcopy(m)
    ids = torch.tensor([list(b'raw\x00\xff bytes'),list(b'raw\x01\xfe bytes')])
    baseopt = torch.optim.AdamW(m.parameters(),lr=.001)
    refopt = torch.optim.AdamW(ref.parameters(),lr=.001)
    # Populate real optimizer moments identically before checking isolation.
    for model,opt in ((m,baseopt),(ref,refopt)):
        bpb(model(ids).logits,ids).backward(); opt.step(); opt.zero_grad(set_to_none=True)
    before = m(ids)
    control = ref(ids)
    assert torch.equal(before.logits,control.logits)
    assert torch.equal(bpb(before.logits,ids),bpb(control.logits,ids))
    weight_snapshot = {k:v.clone() for k,v in m.state_dict().items()}
    optim_snapshot = copy.deepcopy(baseopt.state_dict())
    opt = torch.optim.AdamW(c.parameters(),lr=.01)
    crit_before = [p.detach().clone() for p in c.parameters()]
    # Training with live, requires-grad base hidden states must not create base grads.
    train_critic_step(c,opt,before.hidden,torch.tensor([1.,0.]),lengths=torch.tensor([11,11]),
                      pairs=torch.tensor([[0,1]]),pairwise_weight=.2)
    assert all(p.grad is None for p in m.parameters())
    assert any(not torch.equal(a,b) for a,b in zip(crit_before,c.parameters()))
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in weight_snapshot.items())
    # Existing LM gradients must also survive unchanged, not merely remain zero.
    bpb(before.logits,ids).backward()
    bpb(control.logits,ids).backward()
    grads = [p.grad.clone() for p in m.parameters()]
    train_critic_step(c,opt,m(ids).hidden,torch.tensor([1.,0.]),lengths=torch.tensor([11,11]))
    assert all(torch.equal(p.grad,g) and torch.equal(p.grad,q.grad)
               for p,q,g in zip(m.parameters(),ref.parameters(),grads))
    now = baseopt.state_dict()
    assert now['param_groups'] == optim_snapshot['param_groups']
    for k,state in now['state'].items():
        assert all(torch.equal(v,optim_snapshot['state'][k][name]) for name,v in state.items())
    after = m(ids)
    assert (after.logits-before.logits).abs().max().item() == 0.0
    assert abs((bpb(after.logits,ids)-bpb(before.logits,ids)).item()) == 0.0
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in weight_snapshot.items())
    # An identical future LM optimizer step also remains identical.
    baseopt.step(); refopt.step()
    assert all(torch.equal(p,q) for p,q in zip(m.parameters(),ref.parameters()))


def test_optimizer_scope_and_pair_labels_fail_closed():
    m,c = models()
    h = m(torch.tensor([[1],[2]])).hidden[:,0]
    bad = torch.optim.SGD(list(c.parameters())+list(m.parameters()),lr=.1)
    with pytest.raises(ValueError,match='exactly'): train_critic_step(c,bad,h,torch.tensor([1.,0.]))
    with pytest.raises(ValueError,match='pass > fail'):
        critic_loss(c.logits(h),torch.tensor([1.,0.]),pairs=torch.tensor([[1,0]]),pairwise_weight=.2)
    with pytest.raises(ValueError): critic_loss(c.logits(h),torch.tensor([1.,.3]))
    with pytest.raises(ValueError): critic_loss(c.logits(h),torch.tensor([1.+1e-10,0.],dtype=torch.float64))
    z = torch.tensor([3.,-3.]); y = torch.tensor([1.,0.]); pairs = torch.tensor([[0,1]])
    assert critic_loss(z,y,pairs=pairs,pairwise_weight=1) < critic_loss(-z,y,pairs=pairs,pairwise_weight=1)


@pytest.mark.parametrize('pool',[False,True])
def test_zero_prefix_causality(pool):
    m,c = models()
    rng = torch.Generator().manual_seed(197)
    # Compare identical shape to isolate causal leakage from different GEMM kernels.
    for cut in (1,4,8,15):
        a = torch.randint(256,(4,16),generator=rng)
        b = a.clone(); b[:,cut:] = (b[:,cut:]+117)%256
        x,y = m(a),m(b)
        assert (x.logits[:,:cut]-y.logits[:,:cut]).abs().max().item() == 0.0
        assert (x.hidden[:,:cut]-y.hidden[:,:cut]).abs().max().item() == 0.0
        lengths = torch.full((4,),cut,dtype=torch.long)
        mask = torch.ones_like(a,dtype=torch.bool) if pool else None
        assert (c(x.hidden,lengths,mask)-c(y.hidden,lengths,mask)).abs().max().item() == 0.0


def test_zero_added_kv_bytes_and_no_donor_or_extra_scoring_forward():
    m,c = models()
    ids = torch.tensor([[1,2,3,4]])
    with torch.no_grad():
        baseline = m(ids,use_cache=True)
        c(baseline.hidden,torch.tensor([4]))
        after = m(ids,use_cache=True)
        assert len(baseline.kv)==len(after.kv)==2
        assert all(torch.equal(a,b) for a,b in zip(baseline.kv,after.kv))
        def nbytes(kv): return sum(t.numel()*t.element_size() for t in kv)
        assert nbytes(after.kv)-nbytes(baseline.kv)==0
        step = m(torch.tensor([[5]]),past=after.kv,use_cache=True)
        assert nbytes(step.kv)-nbytes(after.kv)==2*m.d_model*4
    calls = []
    hook = m.register_forward_hook(lambda mod,args,kwargs,out: calls.append((kwargs,out.kv)),with_kwargs=True)
    try:
        best_of_n_select(m,c,b'p',[b'a',b'bc',b'\x00',b'\xff'])
    finally: hook.remove()
    assert calls == [({'use_cache':False},None)]
    # No donor object, hook, or forward path exists in the standalone API.
    assert not list(c.buffers())


def test_logprob_baseline_padding_and_ties():
    m,c = models()
    prompt = b'abc'; candidates=[b'\x00',b'hello',b'\xff\x00']
    selection = best_of_n_select(m,c,prompt,candidates)
    for i,candidate in enumerate(candidates):
        ids = torch.tensor([list(prompt+candidate)])
        lp = m(ids).logits[0,len(prompt)-1:-1].log_softmax(-1)
        expected = lp[torch.arange(len(candidate)),torch.tensor(list(candidate))].mean().item()
        assert selection.mean_logprobs[i] == pytest.approx(expected,abs=1e-6)
    assert selection.logprob_margin_vs_baseline <= 0
    assert selection.value_margin_vs_logprob >= 0
    with torch.no_grad():
        for p in c.parameters(): p.zero_()
    assert best_of_n_select(m,c,prompt,candidates).critic_index == 0
    for invalid in ([],[b''],['not bytes']):
        with pytest.raises(ValueError): best_of_n_select(m,c,prompt,invalid)


def test_int8_canonical_roundtrip_and_corruption():
    m,c = models()
    q = quantize_int8(c,temperature=1.25)
    blob = q.to_bytes()
    restored = Int8Critic.from_bytes(blob)
    assert restored.to_bytes() == blob
    assert restored == q
    a,b = q.to_model(),restored.to_model()
    assert all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
    ids = torch.tensor([[1,2,3]])
    h = m(ids).hidden[:,2]
    assert torch.equal(a(h),b(h))
    assert quantize_int8(a,temperature=q.temperature).to_bytes()==blob
    assert len(blob) == c.parameter_count+44
    for bad in (blob[:-1],blob+b'\0',b'X'+blob[1:],blob[:28]+b'\0'*4+blob[32:]):
        with pytest.raises(ValueError): Int8Critic.from_bytes(bad)


def test_calibration_fit_does_not_worsen_calibration_nll():
    z=torch.tensor([8.,6.,5.,-8.,-6.,-5.]); y=torch.tensor([1.,1.,0.,0.,0.,1.])
    t=fit_temperature(z,y)
    assert t>0
    assert F.binary_cross_entropy_with_logits(z/t,y) <= F.binary_cross_entropy_with_logits(z,y)
    with pytest.raises(ValueError): fit_temperature(z,torch.ones_like(y))
    assert expected_calibration_error(torch.tensor([0.,1.]),torch.tensor([0.,1.])) == 0.0
    assert expected_calibration_error(torch.tensor([0.,1.]),torch.tensor([1.,0.])) == 1.0
    assert expected_calibration_error(torch.tensor([.25,.25]),torch.tensor([1.,0.])) == .25


def verify_syntax(candidate):
    # Tiny deterministic syntax verifier, not Python execution or a reasoning task.
    # The accepted grammar is exactly: f(<decimal digits>) or g[<decimal digits>].
    if len(candidate)<4: return False
    opening,closing = (b'f(',b')') if candidate.startswith(b'f(') else (b'g[',b']')
    return candidate.startswith(opening) and candidate.endswith(closing) and candidate[2:-1].isdigit()


def fixture_groups(start,count,seed):
    rng=random.Random(seed)
    for i in range(start,start+count):
        prompt=f'Complete syntax example {i}: '.encode()
        opening,closing=(b'f(',b')') if i%2==0 else (b'g[',b']')
        stem=opening+str(i).encode()
        candidates=[stem+closing,stem+b'!',stem+b'?',stem+b':']
        rng.shuffle(candidates)
        yield prompt,candidates


@torch.no_grad()
def collect(m,groups):
    features,labels,pairs = [],[],[]
    for prompt,candidates in groups:
        ids,lengths=pack_candidates(prompt,candidates,next(m.parameters()).device)
        h=m(ids).hidden[torch.arange(len(candidates)),lengths-1]
        ys=[int(verify_syntax(c)) for c in candidates]
        offset=len(labels); chosen=ys.index(1)
        pairs.extend((offset+chosen,offset+j) for j,y in enumerate(ys) if not y)
        features.append(h); labels.extend(ys)
    return torch.cat(features),torch.tensor(labels,dtype=torch.float32),torch.tensor(pairs)


@pytest.mark.parametrize('seed',[97,98,99,100,101])
def test_best_of_four_synthetic_gain(seed):
    m,c=models(seed)
    train=list(fixture_groups(100,48,seed))
    cal=list(fixture_groups(300,16,seed+1000))
    test=list(fixture_groups(500,64,seed+2000))
    h,y,pairs=collect(m,train)
    opt=torch.optim.AdamW(c.parameters(),lr=.01)
    for _ in range(80): train_critic_step(c,opt,h,y,pairs=pairs,pairwise_weight=.2)
    ch,cy,_=collect(m,cal)
    # Fit calibration on quantized logits, not on the final test set.
    q=quantize_int8(c).to_model()
    t=fit_temperature(q.logits(ch),cy)
    q=Int8Critic.from_bytes(quantize_int8(c,temperature=t).to_bytes()).to_model()
    rng=random.Random(seed+3000)
    single=baseline=critic=0
    all_p,all_y=[],[]
    selected_p,selected_y=[],[]
    for prompt,candidates in test:
        s=best_of_n_select(m,q,prompt,candidates,temperature=t)
        single+=verify_syntax(candidates[rng.randrange(4)])
        baseline+=verify_syntax(candidates[s.logprob_index])
        critic+=verify_syntax(s.candidate)
        all_p.extend(s.probabilities); all_y.extend(int(verify_syntax(x)) for x in candidates)
        selected_p.append(s.probabilities[s.critic_index]); selected_y.append(int(verify_syntax(s.candidate)))
    ece=expected_calibration_error(torch.tensor(all_p),torch.tensor(all_y))
    selected_ece=expected_calibration_error(torch.tensor(selected_p),torch.tensor(selected_y))
    print(f'seed={seed} random={single}/64 logprob={baseline}/64 critic={critic}/64 ECE={ece:.6f} selected_ECE={selected_ece:.6f}')
    assert critic/64 >= .90
    assert critic-single >= 16
    assert critic-baseline >= 8
