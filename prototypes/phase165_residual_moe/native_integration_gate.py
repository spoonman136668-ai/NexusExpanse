"""Run explicitly inside an isolated pinned Phase 71 checkout, not in standalone mode."""
import hashlib
from copy import deepcopy
import random
import pytest
import torch
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.cli import default_model
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.donor_assimilation import forbid_donor_forward
from residual_upcycler import ResidualCore,Session,load_native,verify_zero_shock
import residual_snapshot as rs

@pytest.fixture(scope='module',autouse=True)
def one_thread():
    old=torch.get_num_threads();torch.set_num_threads(1);yield;torch.set_num_threads(old)

@pytest.mark.parametrize('quant',['fp32','int8'])
@pytest.mark.parametrize('untied',[False,True])
def test_native_source_and_target(quant,untied,tmp_path):
    torch.manual_seed(165)
    base=NexusExpanseByteCore(dim=32,n_layers=16,n_heads=4,ffn_mult=2,ffn_kind='dense',
                              max_seq_len=16,dropout=0.,use_sdpa=True,boundary_upper_start=4,
                              boundary_stride_cap=4,lower_dim=16,lower_heads=4,untied_readout=untied)
    runtime=NexusExpanseUnified(base,default_model().reader.counts)
    raw=runtime.snapshot(snapshot_quant=quant);source=tmp_path/'source.pt';source.write_bytes(raw)
    digest=hashlib.sha256(raw).hexdigest()
    with forbid_donor_forward() as guard:
        original,m=load_native(source,sha256=digest,full=False)
        assert all(torch.equal(t,m.base.state_dict()[k]) for k,t in original.backbone.state_dict().items())
        assert verify_zero_shock(original.backbone,m,[b'abc.\xff',b'.'*35,b'abcdefgh'*5])==0.
        rng=random.Random(165)
        for i in range(100):
            prefix=bytes(rng.randrange(256) for _ in range(1+i%7));suffix=b'.\x00\xff'
            for dtype in (torch.float32,torch.bfloat16):
                assert torch.equal(Session(m,kv_dtype=dtype).prefill(prefix),Session(m,kv_dtype=dtype).prefill(prefix+suffix)[:len(prefix)])
        a=m.train();b=deepcopy(a);b.grad_checkpoint=True
        x=torch.tensor([list(b'a.b.c.d.'),list(b'abcdefgh')]);t=(x+1)%256
        la,ca=a.loss(x,t);lb,cb=b.loss(x,t);assert torch.equal(la,lb) and torch.equal(ca,cb)
        la.backward();lb.backward()
        for (name,pa),(other,pb) in zip(a.named_parameters(),b.named_parameters(),strict=True):
            assert name==other and (pa.grad is None)==(pb.grad is None)
            if pa.grad is not None: assert torch.equal(pa.grad,pb.grad),name
        m.eval();out=tmp_path/'candidate.int8';repack=tmp_path/'repack.int8'
        sha=rs.save(m,out,source_sha256=digest);ref=rs.quantized_reference(m)
        restored=rs.load(out,expected_header=rs._header(m),expected_sha256=sha,expected_source_sha256=digest)
        for dtype in (torch.float32,torch.bfloat16):
            assert torch.equal(Session(ref,kv_dtype=dtype).prefill(b'abc.'*7),Session(restored,kv_dtype=dtype).prefill(b'abc.'*7))
        assert rs.save(restored,repack,source_sha256=digest)==sha
        assert guard.donor_forward_calls==0
