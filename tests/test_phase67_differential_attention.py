"""Formula, raw-byte causal cache, quantized state and opt-in CLI checks."""
import io
import json
import math
import subprocess
import sys

import pytest
import torch

from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.differential_attention import DifferentialAttention
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**options):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(67)
        config=dict(dim=32,n_layers=2,n_heads=4,ffn_mult=2,max_seq_len=32,dropout=0.0,
                    enable_skip=False,boundary_upper_start=1,diff_attn_upper=True)
        return NexusExpanseByteCore(**(config | options))


def test_formula_and_lambda_gradients_against_explicit_softmax():
    torch.manual_seed(67)
    module=DifferentialAttention(4,8,3)
    q,k,v=[torch.randn(2,4,9,8) for _ in range(3)]
    mask=torch.ones(9,9,dtype=torch.bool).triu(1)
    first,second=[(a @ b.transpose(-1,-2) / 2).masked_fill(mask,float('-inf')).softmax(-1)
                  for a,b in zip(q.chunk(2,-1),k.chunk(2,-1),strict=True)]
    lam=(module.lambda_q1 @ module.lambda_k1).exp()-(module.lambda_q2 @ module.lambda_k2).exp()+module.lambda_init
    context=(first-lam*second) @ v
    expected=context*torch.rsqrt(context.square().mean(-1,keepdim=True)+1e-5)
    expected=expected*module.rms_weight[None,:,None,:]*(1-module.lambda_init)
    actual=module(q,k,v,causal=True)
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=2e-6)
    actual.square().mean().backward()
    assert all(parameter.grad is not None and parameter.grad.abs().sum()>0 for parameter in module.parameters())
    assert module.lambda_init==0.8-0.6*math.exp(-0.9)


def test_rope_is_separate_per_half_and_uses_absolute_positions():
    module=DifferentialAttention(4,8,0)
    x=torch.randn(2,4,3,8)
    positions=torch.tensor([[0,2,17],[0,7,32]])
    rotated=module.rotary(x,positions)
    for b in range(2):
        for t in range(3):
            for half in (0,4):
                for pair in (0,2):
                    angle=positions[b,t].item()/(10000**(pair/4))
                    expected=x[b,:,t,half+pair]*math.cos(angle)-x[b,:,t,half+pair+1]*math.sin(angle)
                    torch.testing.assert_close(rotated[b,:,t,half+pair],expected,atol=1e-6,rtol=1e-6)
    torch.testing.assert_close(rotated.square().sum(-1),x.square().sum(-1))


@pytest.mark.parametrize('sdpa,checkpoint',[(False,False),(True,False),(True,True)])
def test_only_upper_layers_change_and_train_through_compacted_positions(sdpa,checkpoint):
    a,b=core(diff_attn_upper=False,use_sdpa=sdpa),core(use_sdpa=sdpa)
    assert all(torch.equal(t,b.state_dict()[name]) for name,t in a.state_dict().items())
    assert not hasattr(b.layers[0],'diff_attn') and hasattr(b.layers[1],'diff_attn')
    assert a.layers[1].attn.in_proj_weight.shape==b.layers[1].attn.in_proj_weight.shape
    b.grad_checkpoint=checkpoint
    data=torch.tensor([list(b'abcd efghijklmn.'),list(b'a...abcde fghi..')])
    out=b.forward_neural(data)[0]
    short=b.forward_neural(data[:,:9])[0]
    torch.testing.assert_close(out[:,:9],short,atol=1e-5,rtol=1e-5)
    out.square().mean().backward()
    assert b.layers[1].diff_attn.lambda_q1.grad.abs().sum()>0
    assert b.layers[0].attn.in_proj_weight.grad.abs().sum()>0


@torch.inference_mode()
def test_prefill_standard_fast_int8_and_cursor_replay_with_zero_extra_kv():
    a,b=core(diff_attn_upper=False).eval(),core().eval()
    caches=[a.new_kv_cache(),b.new_kv_cache(fast_kv_cache=True)]
    for byte in range(96):
        for cache in caches:
            cache.append(byte)
        assert caches[0].tensor_bytes==caches[1].tensor_bytes
        assert [tuple(k.shape) for k,v in caches[0].kv]==[tuple(k.shape) for k,v in caches[1].kv]
    raw,checks=snapshot_checks(NexusExpanseUnified(b,default_model().reader.counts),snapshot_quant='int8')
    assert checks['exact_state'] and checks['round_trip_probabilities']==0.0
    saved=torch.load(io.BytesIO(raw),weights_only=True)
    assert saved['config']['diff_attn_upper'] is True
    assert saved['backbone']['layers.1.diff_attn.lambda_q1'].dtype==torch.float32
    assert saved['backbone']['layers.1.diff_attn.rms_weight'].dtype==torch.int8
    sequence=list(range(256))
    for payload in (None,raw):
        models=[core().eval() for _ in range(2)] if payload is None else [NexusExpanseUnified.restore(payload,fast_kv_cache=fast).backbone for fast in (False,True)]
        full=models[0].forward_neural(torch.tensor([sequence]))[0][0]
        for fast,model in zip((False,True),models,strict=True):
            cache=model.new_kv_cache(fast_kv_cache=fast)
            for t,byte in enumerate(sequence):
                assert torch.equal(cache.append(byte),full[t])
    for fast in (False,True):
        runtime=NexusExpanseUnified.restore(raw,fast_kv_cache=fast)
        for t,byte in enumerate(sequence):
            runtime.step(byte,adapt=False)
            if t in (15,31,32,63,255):
                live=runtime.snapshot(snapshot_quant='int8')
                restored=NexusExpanseUnified.restore(live,fast_kv_cache=not fast)
                assert restored.snapshot(snapshot_quant='int8')==live
                assert torch.equal(restored.stream.append(255),runtime.stream.append(255))
                runtime=NexusExpanseUnified.restore(live,fast_kv_cache=fast)


def test_enabled_prefix_probes():
    report=run_boundary(True)
    assert report['seeds']==100 and report['max_diff']==0.0 and not report['fails']


def test_flag_off_omits_config_and_rejects_invalid_geometry():
    args=parser().parse_args(['train','--directory','out','--train-file','fit'])
    assert args.diff_attn_upper is False
    raw=NexusExpanseUnified(core(diff_attn_upper=False),default_model().reader.counts).snapshot(snapshot_quant='int8')
    assert 'diff_attn_upper' not in torch.load(io.BytesIO(raw),weights_only=True)['config']
    with pytest.raises(ValueError,match='boundary compute'):
        core(boundary_upper_start=-1)
    with pytest.raises(ValueError,match='divisible by four'):
        DifferentialAttention(4,6,0)


def test_cli_trains_exports_and_verifies_diff_int8(tmp_path):
    fit,held=tmp_path/'fit',tmp_path/'held'
    fit.write_bytes(b'far shore wind.\n'*24)
    held.write_bytes(b'long shelf ice.\n'*16)
    snapshot=tmp_path/'model.pt'
    base=[sys.executable,'-m','nexus_expanse.cli']
    subprocess.run([*base,'train','--device','cpu','--train-file',str(fit),'--eval-file',str(held),
                    '--directory',str(tmp_path/'run'),'--dim','32','--context','16','--layers','2',
                    '--epochs','1','--steps-per-epoch','2','--batch-per-domain','2','--eval-blocks','2',
                    '--boundary-upper-start','1','--diff-attn-upper','--use-sdpa',
                    '--save-snapshot',str(snapshot),'--snapshot-quant','int8'],check=True,stdout=subprocess.DEVNULL)
    report=json.loads(subprocess.check_output([*base,'verify','--snapshot',str(snapshot)]))
    assert report['status']=='PASS' and report['donor_forward_calls']==0
    assert NexusExpanseUnified.restore(snapshot.read_bytes()).backbone.diff_attn_upper
