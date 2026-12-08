"""Snapshot test with the exact pinned native codec and a synthetic model factory."""
import hashlib
import sys
from types import ModuleType
from pathlib import Path
import torch
import pytest
from dev_fixtures import snapshot_quant
from test_residual_upcycler import Parent,one_thread
from residual_upcycler import ResidualCore,Session
import residual_snapshot as rs

@pytest.fixture
def codec(monkeypatch):
    # Never install or alter the real nexus_expanse package on disk.
    data=Path(snapshot_quant.__file__).read_bytes()
    blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    assert blob=='31174e37aaab1adb7e8903b3061c6be39902170f'
    pkg=ModuleType('nexus_expanse');pkg.__path__=[]
    core=ModuleType('nexus_expanse.core');core.NexusExpanseByteCore=Parent
    monkeypatch.setitem(sys.modules,'nexus_expanse',pkg)
    monkeypatch.setitem(sys.modules,'nexus_expanse.core',core)
    monkeypatch.setitem(sys.modules,'nexus_expanse.snapshot_quant',snapshot_quant)

@pytest.mark.parametrize('jitter',[0.,.001])
def test_int8_codec_round_trip(codec,tmp_path,jitter):
    torch.manual_seed(165);m=ResidualCore(Parent(),full=False,router_jitter=jitter).eval()
    with torch.no_grad():
        m.motif.kernel.normal_(std=.01)
        for r in m.moe:
            for e in r.experts:e.down.weight.normal_(std=.01)
    before={k:v.clone() for k,v in m.state_dict().items()}
    a=tmp_path/'a.int8';b=tmp_path/'b.int8';source='a'*64
    digest=rs.save(m,a,source_sha256=source)
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    ref=rs.quantized_reference(m)
    restored=rs.load(a,expected_header=rs._header(m),expected_sha256=digest,expected_source_sha256=source)
    assert all(torch.equal(v,restored.state_dict()[k]) for k,v in ref.state_dict().items())
    for dtype in (torch.float32,torch.bfloat16):
        raw=b'abc.\xff\x00'+b'.'*17
        assert torch.equal(Session(ref,kv_dtype=dtype).prefill(raw),Session(restored,kv_dtype=dtype).prefill(raw))
    assert rs.save(restored,b,source_sha256=source)==digest
    assert a.read_bytes()==b.read_bytes()
    with pytest.raises(ValueError,match='SHA-256'):rs.load(a,expected_header=rs._header(m),expected_sha256='0'*64,expected_source_sha256=source)
    with pytest.raises(ValueError,match='source mismatch'):rs.load(a,expected_header=rs._header(m),expected_sha256=digest,expected_source_sha256='b'*64)
