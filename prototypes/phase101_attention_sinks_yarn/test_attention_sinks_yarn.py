import argparse
import math
import random

import pytest
import torch
import torch.nn.functional as F

from attention_sinks_yarn import (Attention, Cache, Config, add_cli_flags, dispatch,
                                 frequencies, pack_sinks, rotate, sink_budget, unpack_sinks)


torch.set_num_threads(1)


def inputs(n=17, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(1,4,n,16,generator=g),
            torch.randn(1,2,n,16,generator=g),
            torch.randn(1,2,n,16,generator=g))


@pytest.mark.parametrize('scale,sinks', [(1,0),(4,0),(4,4),(8,4)])
@pytest.mark.parametrize('window', [None,7])
def test_prefix_and_stream(scale,sinks,window):
    a = Attention(Config(16,sinks,scale,window=window))
    if sinks:
        with torch.no_grad():
            g = torch.Generator().manual_seed(42)
            for p in a.parameters(): p.copy_(torch.randn(p.shape,generator=g))
    for seed in range(5):
        q,k,v = inputs(seed=seed)
        full,_ = a(q,k,v)
        for cut in (1,3,7,11,16):
            p,_ = a(q[:,:,:cut],k[:,:,:cut],v[:,:,:cut])
            assert torch.equal(full[:,:,:cut],p)
        cache = None
        rows = []
        for i in range(q.shape[2]):
            out,cache = a(q[:,:,i:i+1],k[:,:,i:i+1],v[:,:,i:i+1],cache)
            rows.append(out)
        assert (full-torch.cat(rows,2)).abs().max() <= 1e-5
        assert cache.next_pos == q.shape[2]
        first, c = a(q[:,:,:6],k[:,:,:6],v[:,:,:6])
        rest, c = a(q[:,:,6:],k[:,:,6:],v[:,:,6:],c)
        assert (full-torch.cat((first,rest),2)).abs().max() <= 1e-5


def test_flag_off_original_backend():
    q,k,v = inputs()
    sentinel = object()
    def baseline(q,k,v,cache):
        assert cache is sentinel
        return F.scaled_dot_product_attention(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),is_causal=True),cache
    a = Attention(Config(16))
    expected,c = baseline(q,k,v,sentinel)
    actual,c2 = dispatch(baseline,a,q,k,v,sentinel)
    assert torch.equal(expected,actual) and c is c2
    assert not list(a.parameters())


def test_sink_retention_and_gradients():
    a = Attention(Config(16,4,4,window=3))
    assert not torch.equal(a.sink_k[0],a.sink_k[1])
    with torch.no_grad():
        a.sink_v.fill_(1)
    q,k,v = inputs(8)
    q.zero_(); k.zero_(); v.zero_()
    out,c = a(q,k,v)
    assert c.positions.tolist() == [5,6,7]
    assert c.k.shape[2] == 3
    c = c.retain(torch.tensor([True,False,True]))
    assert c.positions.tolist() == [5,7]
    c = c.evict_before(100)
    assert c.next_pos == 8 and c.positions.numel() == 0
    out,c = a(q[:,:,:1],k[:,:,:1],v[:,:,:1],c)
    assert torch.allclose(out,torch.full_like(out,0.8))
    assert c.positions.tolist() == [8]
    q,k,v = inputs()
    a(q,k,v)[0].square().mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum()>0 for p in a.parameters())


def test_budget_cli_and_frequency():
    assert sink_budget([64]*16) == 8192
    with pytest.raises(ValueError): sink_budget([512]*16)
    assert sum(p.numel() for p in Attention(Config(64,4)).parameters()) == 512
    args = add_cli_flags(argparse.ArgumentParser()).parse_args(['--attention-sinks','--yarn-scale','8'])
    assert args.attention_sinks and args.yarn_scale == 8 and args.yarn_orig_ctx == 2048
    base = frequencies(Config(64), 'cpu')
    ext = frequencies(Config(64,4,8), 'cpu')
    assert ext[0] == base[0] and torch.isclose(ext[-1],base[-1]/8)
    assert torch.all(ext<=base) and torch.all(ext>=base/8)


@pytest.mark.parametrize('seed',range(5))
def test_int8(seed):
    a = Attention(Config(64,4,4)); b = Attention(a.config)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in a.parameters(): p.copy_(torch.randn(p.shape,generator=g))
    data = pack_sinks(a)
    unpack_sinks(b,data)
    assert pack_sinks(b) == data
    q,k,v = (torch.randn(1,1,3,64,generator=g) for _ in range(3))
    c = Attention(a.config); unpack_sinks(c,data)
    assert torch.equal(b(q,k,v)[0],c(q,k,v)[0])
    with pytest.raises(ValueError): unpack_sinks(b,data[:-1])


@pytest.mark.parametrize('scale,sinks',[(1,0),(4,0),(4,4),(8,0),(8,4)])
@pytest.mark.parametrize('length',[2048,4096,8192,16384])
def test_synthetic_recall_and_perplexity(scale,sinks,length):
    # Controlled associative retrieval, NOT trained LM perplexity. One known
    # phase-aligned key; decode all 256 byte logits with a fixed bit codebook.
    cfg = Config(64,sinks,scale)
    a = Attention(cfg)
    bits = ((torch.arange(256)[:,None] >> torch.arange(8)) & 1).float()*2-1
    for seed in range(5):
        target = random.Random(seed).randrange(256)
        k = torch.zeros(1,1,length-1,64)
        v = torch.zeros_like(k)
        index = length//2
        k[:,:,index,-2] = 20
        v[:,:,index,:8] = bits[target]
        q = torch.zeros(1,1,1,64); q[..., -2] = 20
        pos = torch.arange(length-1)
        k = rotate(k,(length-1)-pos,cfg)
        cache = Cache(rotate(k,pos,cfg),v,pos,length-1,cfg)
        out,_ = a(q,torch.zeros_like(q),torch.zeros_like(q),cache)
        logits = 8*(bits @ out[0,0,0,:8])
        loss = F.cross_entropy(logits[None],torch.tensor([target]))
        assert logits.argmax().item() == target and math.exp(loss.item()) < 1.001
        # Negative control: removing the only informative value destroys recall.
        empty = Cache(cache.k,torch.zeros_like(v),pos,length-1,cfg)
        out,_ = a(q,torch.zeros_like(q),torch.zeros_like(q),empty)
        assert torch.equal(out,torch.zeros_like(out))


def test_cache_config_and_invalid():
    q,k,v = inputs(2)
    _,cache = Attention(Config(16))(q,k,v)
    with pytest.raises(ValueError): Attention(Config(16,4,4))(q,k,v,cache)
    for kwargs in ({'sinks':2},{'yarn_scale':float('nan')},{'window':0}):
        with pytest.raises(ValueError): Config(16,**kwargs)


def test_tiny_and_zero_int8():
    a = Attention(Config(16,4)); b = Attention(a.config)
    with torch.no_grad(): a.sink_k.fill_(1e-40)
    data = pack_sinks(a)
    unpack_sinks(b,data)
    assert pack_sinks(b) == data


def test_dense_reference():
    q,k,v = inputs()
    cfg = Config(16,0,4)
    pos = torch.arange(q.shape[2])
    qr,kr = rotate(q,pos,cfg),rotate(k,pos,cfg)
    expected = F.scaled_dot_product_attention(qr,kr.repeat_interleave(2,1),v.repeat_interleave(2,1),
                is_causal=True,scale=(1+0.1*math.log(4))**2/math.sqrt(16))
    assert torch.allclose(Attention(cfg)(q,k,v)[0],expected,atol=1e-6,rtol=0)
