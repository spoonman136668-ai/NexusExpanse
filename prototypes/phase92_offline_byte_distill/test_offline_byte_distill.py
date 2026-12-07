import hashlib
import math
import struct

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from offline_byte_distill import (BPEByteTrie, OfflineByteDistillWriter,
    OfflineByteDistillReader, ByteKLDistillationLoss, CachedByteBatch, STOP)

PROV = dict(teacher_revision='synthetic-fixture-v1', vocabulary_sha256='0'*64,
            export_protocol='causal-fixture-v1')
HELDOUT = [b'held-out: never used for training or row generation!']


def cache(path, data, rows, k=8, temperature=1.):
    with OfflineByteDistillWriter(path, k=k, temperature=temperature,
                                  heldout_streams=HELDOUT, provenance=PROV) as w:
        w.add_document(data, rows, domain='text')
    pin = hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()
    return OfflineByteDistillReader(path, expected_manifest_sha256=pin), pin


@pytest.mark.parametrize('token_id', range(6))
def test_prefix_free_chain(token_id):
    tokens = [b'alpha', b'assert ', b'==', 'é'.encode(), '漢'.encode(), '字'.encode()]
    p = torch.tensor([.10,.20,.15,.25,.18,.12], dtype=torch.float64)
    trie = BPEByteTrie(tokens)
    rows = trie.strict_byte_rows(p, token_id)
    torch.testing.assert_close(rows.sum(-1), torch.ones(len(tokens[token_id]),dtype=torch.float64), atol=1e-15, rtol=0)
    assert abs(float(rows[torch.arange(len(tokens[token_id])),list(tokens[token_id])].prod())-p[token_id]) <= 1e-5


def test_prefix_collision_and_duplicate_bytes():
    trie = BPEByteTrie([b'a', b'ab', b'ac', b'z', b'a'])
    p = [.15,.30,.10,.40,.05]
    rows = trie.token_events(p, 0)
    assert rows[0,97] == pytest.approx(.6)
    assert rows[1,STOP] == pytest.approx(1/3)
    torch.testing.assert_close(rows.sum(-1), torch.ones(2,dtype=torch.float64), atol=1e-15, rtol=0)
    for i in range(5):
        assert trie.token_likelihood(p,i) == pytest.approx(p[i],abs=1e-15)
    for i in (0,1,2,4):
        with pytest.raises(ValueError, match='ambiguous'):
            trie.strict_byte_rows(p,i)
    with pytest.raises(ValueError, match='nonempty'):
        BPEByteTrie([b''])


def test_exact_stream_causal_and_boundary_mixture():
    trie = BPEByteTrie([b'a',b'ab',b'ac',b'z',b'b'])
    d = {(): [.2,.3,.1,.4,0.], (0,): [0.,0.,0.,.75,.25]}
    ab = trie.stream_rows(b'ab',d)
    az = trie.stream_rows(b'az',d)
    assert torch.equal(ab,az)  # row emitted before observed byte, not teacher-forced token
    assert ab[0,97] == pytest.approx(.6)
    assert ab[1,98] == pytest.approx(.35/.6)
    assert ab[1,122] == pytest.approx(.15/.6)
    assert ab[1,99] == pytest.approx(.1/.6)
    assert torch.equal(ab[:1],trie.stream_rows(b'a',d))
    torch.testing.assert_close(ab.sum(-1), torch.ones(2,dtype=torch.float64), atol=1e-15,rtol=0)
    with pytest.raises(ValueError, match='missing offline'):
        trie.stream_rows(b'ab',{():d[()]})
    with pytest.raises(ValueError, match='state cap'):
        trie.stream_rows(b'a',d,max_states=1)


@pytest.mark.parametrize('k',[8,16])
def test_cache_roundtrip_and_custody(tmp_path,k):
    data = 'aé漢'.encode()
    p = torch.rand((len(data),256),generator=torch.Generator().manual_seed(3),dtype=torch.float64)
    p /= p.sum(-1,keepdim=True)
    r,pin = cache(tmp_path/'a',data,p,k)
    b = r.read_document(0,data)
    order = torch.argsort(p,descending=True,stable=True)
    expected_ids = order[:,:k]
    assert torch.equal(b.ids,expected_ids.to(torch.uint8))
    assert torch.equal(b.probabilities,p.gather(-1,expected_ids).half())
    assert torch.equal(b.tail_mass,p.gather(-1,order[:,k:]).sum(-1).float())
    rec = struct.Struct('<'+'B'*k+'e'*k+'f')
    raw = b''.join(rec.pack(*ids.tolist(),*q.tolist(),float(t)) for ids,q,t in zip(b.ids,b.probabilities,b.tail_mass))
    assert raw == (tmp_path/'a'/'records.bin').read_bytes()
    assert len(raw)==len(data)*(3*k+4)
    assert torch.equal(r.read_document(0,data,start=1,length=2).ids,b.ids[1:3])
    with pytest.raises(ValueError,match='alignment'):
        r.read_document(0,b'x'*len(data))
    with pytest.raises(ValueError,match='manifest digest'):
        OfflineByteDistillReader(tmp_path/'a',expected_manifest_sha256='0'*64)
    f = tmp_path/'a'/'records.bin'
    f.write_bytes(bytes([raw[0]^1])+raw[1:])
    with pytest.raises(ValueError,match='record custody'):
        OfflineByteDistillReader(tmp_path/'a',expected_manifest_sha256=pin)


def test_math_and_overlap_fail_closed(tmp_path):
    def rows(n): return torch.full((n,256),1/256)
    path=tmp_path/'overlap'
    with pytest.raises(ValueError,match='overlap'):
        with OfflineByteDistillWriter(path,heldout_streams=HELDOUT,provenance=PROV) as w:
            w.add_document(HELDOUT[0][:20],rows(20),domain='text')
            w.add_document(HELDOUT[0][20:32],rows(12),domain='text')
    assert not path.exists()
    path=tmp_path/'math'
    with pytest.raises(ValueError,match='math share'):
        with OfflineByteDistillWriter(path,heldout_streams=HELDOUT,provenance=PROV) as w:
            w.add_document(b'm'*16,rows(16),domain='math')
            w.add_document(b'x'*84,rows(84),domain='text')
    assert not path.exists()
    with OfflineByteDistillWriter(path,heldout_streams=HELDOUT,provenance=PROV) as w:
        w.add_document(b'm'*15,rows(15),domain='math')
        w.add_document(b'x'*85,rows(85),domain='text')
    assert w.math_count/w.count == .15


def dense_teacher(b):
    p=b.probabilities.float()
    p=p/p.sum(-1,keepdim=True)*(1-b.tail_mass[...,None])
    q=(b.tail_mass[...,None]/(256-p.shape[-1])).expand(*p.shape[:-1],256).clone()
    return q.scatter_(-1,b.ids.long(),p)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
@pytest.mark.parametrize('temp',[1.,2.])
def test_sparse_dense_equivalence_and_stability(tmp_path,dtype,temp):
    p=torch.zeros(3,256)
    p[0,:4]=torch.tensor([.4,.3,.2,.1]); p[1,:]=1/256; p[2,255]=1
    data=bytes([0,23,255])
    r,_=cache(tmp_path/'c',data,p,temperature=temp)
    b=r.read_document(0,data)
    z=(torch.randn(3,256,generator=torch.Generator().manual_seed(9))*30).to(dtype).requires_grad_()
    y=torch.tensor(list(data))
    loss=ByteKLDistillationLoss(.6,temp)(z,y,b)
    q=dense_teacher(b)
    z_ref=z.detach().float().requires_grad_()
    ref=.4*F.cross_entropy(z_ref,y)+.6*temp**2*F.kl_div(F.log_softmax(z_ref/temp,-1),q,reduction='batchmean')
    torch.testing.assert_close(loss,ref,rtol=2e-6,atol=2e-5)
    g=torch.autograd.grad(loss,z,retain_graph=True)[0]
    ref_g=torch.autograd.grad(ref,z_ref)[0].to(dtype)
    assert torch.isfinite(loss) and torch.isfinite(g).all()
    torch.testing.assert_close(g,ref_g,atol=1e-7 if dtype==torch.bfloat16 else 2e-7,rtol=0)
    with pytest.raises(ValueError,match='temperature'):
        ByteKLDistillationLoss(.5,temp+1)(z,y,b)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_flag_off_bit_exact(dtype):
    z=torch.randn(2,4,256,generator=torch.Generator().manual_seed(1)).to(dtype).requires_grad_()
    y=torch.arange(8).reshape(2,4)
    base=F.cross_entropy(z.reshape(-1,256),y.flatten())
    result=ByteKLDistillationLoss(0)(z,y,object())  # invalid cache MUST NOT be touched
    assert torch.equal(base,result)
    assert torch.equal(torch.autograd.grad(base,z,retain_graph=True)[0],torch.autograd.grad(result,z)[0])


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(256,16)
        self.layer=nn.TransformerEncoderLayer(16,2,32,dropout=0.,batch_first=True)
        self.head=nn.Linear(16,256)
    def forward(self,x):
        n=x.shape[1]
        mask=torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1)
        return self.head(self.layer(self.emb(x),src_mask=mask))


def test_inference_isolation_and_prefix_causality():
    torch.manual_seed(7)
    m=TinyTransformer().eval()
    a=torch.tensor([[1,2,3,4,5]])
    b=torch.tensor([[1,2,3,19,20]])
    before={k:v.clone() for k,v in m.state_dict().items()}
    with torch.no_grad():
        x=m(a)
        loss=ByteKLDistillationLoss(.6)
        assert not list(loss.parameters()) and not list(loss.buffers()) and not loss.state_dict()
        assert torch.equal(m(a),x)
        assert torch.equal(x[:,:3],m(b)[:,:3])
    assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
    # This fixture has no KV cache. Production KV and throughput require native measurements.


def _entropy(q):
    return -torch.special.xlogy(q,q).sum(-1).mean().item()


def _matched_smoothing(target, teacher, alpha):
    hard=F.one_hot(target,256).float()
    h=_entropy((1-alpha)*hard+alpha*teacher)
    lo,hi=0.,1.
    for _ in range(32):
        mid=(lo+hi)/2
        if _entropy((1-mid)*hard+mid/256)<h: lo=mid
        else: hi=mid
    return (lo+hi)/2


def test_toy_transformer_matched_controls(tmp_path):
    # Development fixture, NOT independent science: 4 contexts, short synthetic draws,
    # a known oracle, identical initialization/optimizer/batch/steps for all arms.
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        scores=[]
        alpha=.7
        oracle=torch.full((4,256),.12/248)
        for c in range(4):
            oracle[c,32+c*8:40+c*8]=torch.tensor([.26,.18,.12,.10,.08,.06,.05,.03])
        for seed in (11,23,37,51,79):
            g=torch.Generator().manual_seed(seed)
            contexts=torch.arange(4).repeat_interleave(4)
            y=torch.multinomial(oracle[contexts],1,generator=g).flatten()
            path=tmp_path/f's{seed}'
            docs=[bytes([int(c),int(t)]) for c,t in zip(contexts,y)]
            with OfflineByteDistillWriter(path,heldout_streams=HELDOUT,provenance=PROV) as w:
                for doc,c in zip(docs,contexts):
                    w.add_document(doc,torch.stack([torch.full((256,),1/256),oracle[c]]),domain='text')
            pin=hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest()
            r=OfflineByteDistillReader(path,expected_manifest_sha256=pin)
            parts=[r.read_document(i,doc,start=1,length=1) for i,doc in enumerate(docs)]
            batch=CachedByteBatch(torch.cat([b.ids for b in parts]),torch.cat([b.probabilities for b in parts]),torch.cat([b.tail_mass for b in parts]),1.)
            eps=_matched_smoothing(y,dense_teacher(batch),alpha)
            torch.manual_seed(seed)
            init=TinyTransformer().state_dict()
            arm=[]
            for name in ('A','B','C'):
                m=TinyTransformer(); m.load_state_dict(init)
                opt=torch.optim.AdamW(m.parameters(),lr=.015,weight_decay=0.)
                criterion=ByteKLDistillationLoss(alpha)
                for _ in range(70):
                    z=m(contexts[:,None])[:,0]
                    if name=='A': loss=F.cross_entropy(z,y)
                    elif name=='B': loss=F.cross_entropy(z,y,label_smoothing=eps)
                    else: loss=criterion(z,y,batch)
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                m.eval()
                with torch.no_grad():
                    # Exact expectation over an independent next-byte draw from oracle.
                    # No finite held-out sample noise; same contexts, NOT transfer.
                    score=-(oracle*F.log_softmax(m(torch.arange(4)[:,None])[:,0],-1)).sum(-1).mean().item()/math.log(2)
                arm.append(score)
            scores.append(arm)
            print(f'seed={seed} A/B/C expected BPB={arm}, smoothing={eps:.6f}')
        a,b,c=torch.tensor(scores).mean(0).tolist()
        print(f'mean expected BPB A={a:.6f} B={b:.6f} C={c:.6f}')
        assert all(row[2]<min(row[:2]) for row in scores)
        assert c < min(a,b)-.1
    finally:
        torch.set_num_threads(old)
