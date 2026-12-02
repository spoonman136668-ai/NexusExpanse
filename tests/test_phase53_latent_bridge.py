import pytest
import torch
from nexus_expanse import cli
from nexus_expanse.latent_bridge import fit_map,mapped,fit_bridge,load_bridge,paired_logits
from nexus_expanse.verified_search import VerifiedByteSearch,ungraded_candidate

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

@pytest.mark.parametrize('a,b',[(8,8),(8,4),(4,8)])
def test_closed_form_rotation_scale(a,b):
    g=torch.Generator().manual_seed(53)
    x=torch.randn(300,a,generator=g,dtype=torch.float64)
    if a>=b: r,_=torch.linalg.qr(torch.randn(a,b,generator=g,dtype=torch.float64))
    else: r=torch.linalg.qr(torch.randn(b,a,generator=g,dtype=torch.float64))[0].T
    y=2.3*(x@r)+torch.arange(b)
    artifact=fit_map(x,y)
    eye=artifact['R'].T@artifact['R'] if a>=b else artifact['R']@artifact['R'].T
    torch.testing.assert_close(eye,torch.eye(min(a,b),dtype=torch.float64),atol=1e-10,rtol=0)
    if a==b:
        assert (mapped(x,artifact)-y).abs().max()<1e-5


def fixture(tmp_path):
    raw=cli.default_model().snapshot(snapshot_quant='int8')
    source,target,align,out=[tmp_path/name for name in ('source.pt','target.pt','anchors.bin','bridge.pt')]
    source.write_bytes(raw);target.write_bytes(raw);align.write_bytes(bytes(range(64)))
    fit_bridge(source,target,align,0,0,out)
    return raw,out,source


def test_pinning_causality_and_int8(tmp_path):
    raw,path,source_path=fixture(tmp_path)
    artifact,source,target=load_bridge(path,raw)
    with torch.inference_mode():
        x=torch.arange(20)[None]
        full=paired_logits(source,target,x,x,artifact)
        prefix=paired_logits(source,target,x[:,:7],x[:,:7],artifact)
        assert torch.equal(full[:,:7],prefix)
    left=VerifiedByteSearch(raw,always_wake=True,no_episodic=True,latent_bridge=path)
    a=left.forecast_trace(b'prefix',b'abcA');b=left.forecast_trace(b'prefix',b'abcB')
    assert torch.equal(a[:4],b[:4])
    assert left.run(b'prefix',ungraded_candidate,candidates=2,max_bytes=4).donor_forward_calls==0
    default=VerifiedByteSearch(raw,latent_bridge=path)._restore()
    default.prefill(b" "*20,adapt=False)
    assert default.reader.deep_calls >= 20
    assert bytes(default.stream.history) == b" "*20
    source_path.write_bytes(raw+b'bad')
    with pytest.raises(ValueError,match='SHA'):
        load_bridge(path,raw)


def test_target_pin_and_off_parity(tmp_path):
    raw,path,_=fixture(tmp_path)
    with pytest.raises(ValueError,match='target snapshot SHA'):
        load_bridge(path,raw+b'x')
    a=VerifiedByteSearch(raw,always_wake=True,no_episodic=True)
    b=VerifiedByteSearch(raw,always_wake=True,no_episodic=True,latent_bridge=None)
    opts=dict(candidates=8,max_bytes=8,seed=6530)
    assert [c.raw for c in a.run(b'abc',ungraded_candidate,**opts).candidates]==[c.raw for c in b.run(b'abc',ungraded_candidate,**opts).candidates]


def test_mismatched_native_widths_cli(tmp_path,capsys):
    from benchmarks.gate17_gpu_scaling_harness import Geometry,model_for,build_unified,STREAM
    raw=[]
    for dim in (32,64):
        core=model_for(Geometry(5300,dim,16,1,1,1,1),'causal_attention_skill',torch.device('cpu')).eval()
        raw.append(build_unified(core,{STREAM:b'Alignment anchors.'}).snapshot(snapshot_quant='int8'))
    source,target,align,bridge=[tmp_path/name for name in ('a.pt','b.pt','align.jsonl','bridge.pt')]
    source.write_bytes(raw[0]);target.write_bytes(raw[1]);align.write_text('{"prompt":"paired byte anchors"}\n')
    cli.main(['fit-latent-bridge','--source-snapshot',str(source),'--target-snapshot',str(target),
              '--align-file',str(align),'--source-layer','0','--target-layer','1','--out',str(bridge)])
    capsys.readouterr()
    artifact,a,b=load_bridge(bridge,raw[1])
    assert artifact['R'].shape==(32,64)
    tokens=torch.tensor([[2,4,6]])
    with torch.inference_mode():
        assert paired_logits(a,b,tokens,tokens,artifact).shape==(1,3,256)
    cli.main(['generate','--snapshot',str(target),'--latent-bridge',str(bridge),'--prompt-text','abc',
              '--max-bytes','3','--always-wake','--no-episodic'])
    import json
    assert json.loads(capsys.readouterr().out)['donor_forward_calls']==0
