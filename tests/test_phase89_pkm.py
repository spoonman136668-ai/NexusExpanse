import pytest
import torch
from torch.nn import functional as F
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.product_key_memory import ProductKeyMemory, configure_pkm
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize("side,k", [(4,3),(4,8),(8,8)])
def test_product_keys_match_cartesian_scores_and_indices(side,k,ties):
    module=ProductKeyMemory(32,side,k,16,89)
    if ties:
        with torch.no_grad():
            module.K1.zero_();module.K2.zero_()
    x=torch.randn(2,5,32,generator=torch.Generator().manual_seed(89))
    indices,weights=module.lookup(x)
    q1,q2=module.query_norm(module.W_q(x)).chunk(2,-1)
    scores=(F.linear(q1,module.K1).unsqueeze(-1)+F.linear(q2,module.K2).unsqueeze(-2)).flatten(-2)
    expected=scores.argsort(dim=-1,descending=True,stable=True)[...,:k]
    assert torch.equal(indices,expected)
    torch.testing.assert_close(weights,scores.gather(-1,expected).softmax(-1),rtol=0,atol=0)


def test_gradients_and_exactly_k_gathered_rows(monkeypatch):
    module=ProductKeyMemory(32,16,8,16,89)
    x=torch.randn(2,5,32,generator=torch.Generator().manual_seed(89))
    gathered=[]
    original=F.embedding
    def capture(indices, values, *args, **kwargs):
        if values is module.V:gathered.append(tuple(indices.shape))
        return original(indices, values, *args, **kwargs)
    monkeypatch.setattr(F,"embedding",capture)
    module(x).square().mean().backward()
    assert gathered==[(2,5,8)]
    for parameter in (module.K1,module.K2,module.V,module.W_q.weight,module.W_out.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum()>0
    assert (module.V.grad.abs().sum(-1)>0).sum()<=80


def model(side):
    torch.manual_seed(89)
    return NexusExpanseByteCore(dim=32,n_layers=4,n_heads=4,ffn_mult=2,ffn_kind="dense",
                               max_seq_len=16,dropout=0,enable_skip=False,pkm_num_keys=side)


@pytest.mark.parametrize("fast", [False,True])
def test_int8_key_value_repack_streaming_and_candidate_forks(fast):
    base=model(0)
    memory=model(16)
    assert all(torch.equal(v,memory.state_dict()[name]) for name,v in base.state_dict().items())
    runtime=NexusExpanseUnified(memory,CompactBigram.restore(b"BG01"))
    raw,proof=snapshot_checks(runtime,snapshot_quant="int8")
    assert proof["exact_state"] and not any(proof["parity"].values())
    a=NexusExpanseUnified.restore(raw,fast_decode=fast,fast_kv_cache=fast)
    b=NexusExpanseUnified.restore(raw,fast_decode=fast,fast_kv_cache=fast)
    baseline=NexusExpanseUnified(base,CompactBigram.restore(b"BG01"))
    assert a.stream.tensor_bytes==baseline.stream.tensor_bytes
    assert raw==a.snapshot(snapshot_quant="int8")
    for name in ("K1","K2","V"):
        assert torch.equal(getattr(a.backbone.layers[3].pkm,name),getattr(b.backbone.layers[3].pkm,name))
    for byte in bytes(range(24))+b"\xff\x00":
        assert torch.equal(a.step(byte,adapt=False).mixed,b.step(byte,adapt=False).mixed)
    warm=a.snapshot(snapshot_quant="int8")
    assert warm==NexusExpanseUnified.restore(warm,fast_decode=fast,fast_kv_cache=fast).snapshot(snapshot_quant="int8")
    cache=a.backbone.new_kv_cache(batched=True,fast_kv_cache=fast)
    cache.rebuild(range(8))
    candidates=cache.fork_candidates(2)
    for index in range(20):
        logits=candidates.append([index+30,index+50])
        reference=a.backbone.forward_neural(candidates.tokens)[0][:,-1]
        torch.testing.assert_close(logits,reference,rtol=0,atol=1e-4)


def test_warm_snapshot_configuration_rejects_second_layer():
    source=model(16)
    with pytest.raises(ValueError,match="layer"):
        configure_pkm(source,16,8,0,2)


def test_optional_zero_init_bolt_on_is_exact():
    base=model(0)
    treated=model(0)
    configure_pkm(treated,16,8,0,-1,zero_init=True)
    x=torch.randint(256,(2,16),generator=torch.Generator().manual_seed(89))
    assert torch.equal(base.forward_neural(x)[0],treated.forward_neural(x)[0])
