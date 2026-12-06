import math
from unittest.mock import patch
import pytest
import torch
from nexus_expanse.dola import DoLa
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse import weight_surgery
from tests.test_phase75_nullspace_surgery import snapshot
from benchmarks.phase78_memit_and_dola_gate import fact_snapshot,FACTS,probe


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("cut,tap", [(-1,3),(4,3),(4,4)])
@pytest.mark.parametrize("fast", [False,True])
def test_cached_and_uncached_dola_are_bit_exact(cut,tap,fast):
    raw=snapshot(cut,24 if cut==4 else 0)
    a=NexusExpanseUnified.restore(raw,dola_layer=tap,fast_kv_cache=fast)
    b=NexusExpanseUnified.restore(raw,dola_layer=tap,fast_kv_cache=fast,cache_dola=False)
    sequence=b"alphabetical text?\n"+bytes(range(48))+b"\xff\x00"
    for byte in sequence:
        assert torch.equal(a.stream.append(byte),b.stream.append(byte))
    a.reset_context();b.reset_context()
    assert torch.equal(a.prefill(sequence,adapt=False).patch,b.prefill(sequence,adapt=False).patch)


def test_upper_projection_runs_only_on_boundary_updates():
    runtime=NexusExpanseUnified.restore(snapshot(4,24),dola_layer=4)
    calls=[]
    original=DoLa.shallow_log_probs
    def observe(self,*args):
        calls.append(runtime.stream.position)
        return original(self,*args)
    with patch.object(DoLa,"shallow_log_probs",observe):
        for byte in b"abcdefghijklmnopqrstuvwxyz abcdefghijklmnopqrstuvwxyz.":
            runtime.stream.append(byte)
    assert len(calls)==len(runtime.stream.boundary_positions)+sum(p<runtime.stream.position-runtime.max_seq_len for p in calls)
    assert len(calls)<runtime.stream.position/2
    assert runtime.stream.dola_log_probs.shape==(256,)
    assert runtime.stream.dola_log_probs.dtype==torch.float32
    runtime.reset_context()
    assert runtime.stream.dola_log_probs is None


def test_plateau_early_stop_and_hook_cleanup(monkeypatch):
    model=NexusExpanseUnified.restore(snapshot(-1)).backbone
    down=model.layers[-1].ffn.fc2
    monkeypatch.setattr(weight_surgery,"TARGET_LR",0.)
    statistics=[]
    result=weight_surgery._hidden_targets(model,down,[weight_surgery.Edit(b"Tag: ",b"A")],28,.005,
                                          statistics=statistics)
    assert not result.any()
    assert statistics[0]["early_stopped"] and statistics[0]["optimizer_steps"]==3
    assert not down._forward_hooks and not model.training


def test_controlled_facts_remain_ten_of_ten():
    correct=0
    for seed in range(9001,9006):
        raw=fact_snapshot(seed)
        runtime=NexusExpanseUnified.restore(raw,dola_layer=3)
        for prompt,wanted in FACTS:
            correct+=int(probe(runtime,prompt).argmax())==wanted
    assert correct==10


def test_default_twenty_eight_step_edit_preserves_controlled_anchor():
    from torch.nn import functional as F
    raw=snapshot(4,24)
    anchor=b"At the lake. A wet stone. The shore.\n"
    edited,report=weight_surgery.edit_snapshots(
        raw,[weight_surgery.Edit(b"Tag: ",b"A")],anchor,
        edit_layers=(4,5),null_reg=10.,device="cpu")["protected"]
    assert report["target_steps"]==28 and report["donor_forward_calls"]==0
    assert report["exact_state"] and report["int8_repack_exact"]
    def losses(payload):
        model=NexusExpanseUnified.restore(payload).backbone
        prompt=torch.tensor([list(b"Tag: ")])
        direct=F.cross_entropy(model.forward_neural(prompt)[0][:,-1],torch.tensor([65])).item()
        text=torch.tensor([list(anchor[:32])])
        retention=F.cross_entropy(model.forward_neural(text[:,:-1])[0].flatten(0,1),text[:,1:].flatten()).item()
        return direct,retention
    before,after=losses(raw),losses(edited)
    assert after[0]<before[0]
    assert (after[1]-before[1])/math.log(2)<=.01
