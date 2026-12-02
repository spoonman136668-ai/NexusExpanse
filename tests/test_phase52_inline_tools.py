"""Offline bounded-tool and mid-decode regression checks."""
import pytest
import torch
from benchmarks.phase52_inline_tools import scripted_forecasts, seed_run
from nexus_expanse import cli
from nexus_expanse.inline_tools import InlineTools
from nexus_expanse.verified_search import VerifiedByteSearch, ungraded_candidate

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

@pytest.mark.parametrize('raw,expected',[
 (b'<calc>513*513 - 487*487</calc>',b'26000'),
 (b'<py>total = sum(range(1, 11))\nreturn total</py>',b'55'),
 (b'<py>import os</py>',b'ERROR'),(b'<py>while True: pass</py>',b'ERROR'),
 (b'<py>return open("x")</py>',b'ERROR'),(b'<py>return [0]*1000000000</py>',b'ERROR'),
 (b'<calc>1/0</calc>',b'ERROR'),(b'<py>return "a"*65</py>',b'ERROR')])
def test_bounded(raw,expected):
    state=InlineTools(1)
    assert state.trigger(raw,100)==b'<out>'+expected+b'</out>'
    assert state.calls==1 and state.errors==int(expected==b'ERROR')
    assert state.trigger(raw+b'<calc>2+2</calc>',100)==b''

@pytest.mark.parametrize('fast',[False,True])
def test_splice_advances_every_byte_and_obeys_budget(monkeypatch,fast):
    snapshot=cli.default_model().snapshot(snapshot_quant='int8')
    block=b'<calc>513*513 - 487*487</calc>';answer=b'\nDONE\n\n'
    observed=[]
    monkeypatch.setattr(VerifiedByteSearch,'_forecasts',scripted_forecasts(block,b'26000',answer,sink=observed))
    engine=VerifiedByteSearch(snapshot,inline_tools=True,fast_kv_cache=fast)
    result=engine.run(b'question',ungraded_candidate,candidates=1,max_bytes=100,stop_bytes=b'\n\n')
    raw=result.selected.raw
    assert raw==block+b'<out>26000</out>'+answer
    assert bytes(observed)==raw[:-1] and result.selected.inline==dict(inline_tool_calls=1,inline_tool_errors=0)
    short=engine.run(b'question',ungraded_candidate,candidates=1,max_bytes=len(block)+14,stop_bytes=b'\n\n')
    assert len(short.selected.raw)<=len(block)+14 and b'<out>' not in short.selected.raw
    assert short.selected.inline['inline_tool_calls']==0

def test_off_matches_explicit_false_and_snapshot():
    snapshot=cli.default_model().snapshot(snapshot_quant='int8')
    a=VerifiedByteSearch(snapshot,always_wake=True,no_episodic=True)
    b=VerifiedByteSearch(snapshot,always_wake=True,no_episodic=True,inline_tools=False)
    opts=dict(candidates=8,max_bytes=12,seed=6410)
    left=a.run(b'prefix',ungraded_candidate,**opts);right=b.run(b'prefix',ungraded_candidate,**opts)
    assert [(c.raw,c.logprob) for c in left.candidates]==[(c.raw,c.logprob) for c in right.candidates]
    assert left.donor_forward_calls==right.donor_forward_calls==0

@pytest.mark.parametrize('fast',[False,True])
def test_real_kv_observes_injected_bytes(monkeypatch,fast):
    import nexus_expanse.verified_search as search
    snapshot=cli.default_model().snapshot(snapshot_quant='int8')
    engine=VerifiedByteSearch(snapshot,always_wake=True,no_episodic=True,inline_tools=True,fast_kv_cache=fast)
    model=engine._restore();observed=[];step=model.step
    def counted(byte,**kwargs):
        observed.append(byte)
        return step(byte,**kwargs)
    model.step=counted
    monkeypatch.setattr(engine,'_restore',lambda:model)
    emitted=iter(b'<py>return sum(range(1,11))</py>\nDONE\n\n')
    monkeypatch.setattr(search,'_sample',lambda *args:next(emitted))
    result=engine.run(b'prefix',ungraded_candidate,candidates=1,max_bytes=100,stop_bytes=b'\n\n')
    assert result.selected.raw==b'<py>return sum(range(1,11))</py><out>55</out>\nDONE\n\n'
    # prefill may also traverse step, depending on the cache backend.
    assert bytes(observed).endswith(result.selected.raw[:-1])
    assert result.donor_forward_calls==0

def test_fixture_baseline_uses_same_emitter(monkeypatch):
    # Test the interface independently of both the model and final references.
    snapshot=cli.default_model().snapshot(snapshot_quant='int8')
    engine=VerifiedByteSearch(snapshot,batch_candidates=False)
    monkeypatch.setattr(VerifiedByteSearch,'_forecasts',scripted_forecasts(b'',b'',b'clean\n\n',clean=True))
    result=engine.run(b'fixture',ungraded_candidate,candidates=8,max_bytes=20,stop_bytes=b'\n\n')
    assert all(c.raw==b'clean\n\n' for c in result.candidates)
