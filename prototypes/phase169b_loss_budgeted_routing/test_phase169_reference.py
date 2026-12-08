import hashlib
import struct
import pytest
import torch
import phase169_reference as m

torch.set_num_threads(1)

@pytest.fixture
def setup():
    torch.manual_seed(7)
    base=m.Base().eval().requires_grad_(False)
    r=m.Router(base)
    x=torch.full((5,64),65,dtype=torch.long)
    y=torch.full((5,64),66,dtype=torch.long)
    a=torch.full((5,64),67,dtype=torch.long)
    bank=m.Cartridge.quantize(torch.randn(256,m.HIDDEN),r.core)
    return base,r,x,y,a,bank

def test_no_banks_exact(setup):
    b,r,x,*_=setup
    assert torch.equal(b(x),r.logits(x))
    assert (r.select(x)==-1).all()

def test_zero_output_initialization():
    layer=torch.nn.Linear(m.HIDDEN,256,bias=False)
    torch.nn.init.zeros_(layer.weight)
    assert torch.count_nonzero(layer(torch.randn(3,m.HIDDEN)))==0

def test_bit_exact_disk(tmp_path,setup):
    b,r,x,_,_,bank=setup
    p=tmp_path/'bank.bin'; p.write_bytes(bank.pack()); restored=m.Cartridge.unpack(p.read_bytes())
    assert bank.pack()==restored.pack()
    assert torch.equal(bank.weight(),restored.weight())
    assert torch.equal(m.fixed_logits(b,x,bank.weight()),m.fixed_logits(b,x,restored.weight()))

@pytest.mark.parametrize('mode',['truncated','extended','bad_magic','bad_checksum','nan_scale','negative_scale'])
def test_reject_corruption(setup,mode):
    bank=setup[-1]; raw=bank.pack()
    if mode=='truncated': raw=raw[:-1]
    elif mode=='extended': raw+=b'0'
    elif mode=='bad_magic': raw=b'X'+raw[1:]
    elif mode=='bad_checksum': raw=raw[:-1]+bytes([raw[-1]^1])
    else:
        off=len(m.MAGIC)+32
        body=raw[:off]+struct.pack('<f',float('nan') if mode=='nan_scale' else -1)+raw[off+4:-32]
        raw=body+hashlib.sha256(body).digest()
    with pytest.raises(ValueError): m.Cartridge.unpack(raw)

def test_router_rejection_and_selection(setup):
    b,r,x,y,a,bank=setup
    r.add('a',bank,x,a); r.add('b',bank,y,a)
    assert (r.select(x)==0).all() and (r.select(y)==1).all() and (r.select(a)==-1).all()
    assert torch.equal(r.logits(a),b(a))
    assert torch.equal(r.logits(x[:,:m.WARM-1]),b(x[:,:m.WARM-1]))

def test_hot_swap_and_wrong_base(setup):
    b,r,x,y,a,bank=setup
    r.add('a',bank,x,a); before=r.logits(x).clone(); frozen=bank.pack(); core=m.digest_model(b)
    with pytest.raises(ValueError): r.add('a',bank,x,a)
    alien=m.Cartridge.quantize(torch.randn(256,m.HIDDEN),'0'*64)
    with pytest.raises(ValueError): r.add('alien',alien,y,a)
    r.add('b',m.Cartridge.quantize(torch.randn(256,m.HIDDEN),core),y,a)
    assert bank.pack()==frozen and m.digest_model(b)==core
    r.remove('b'); assert torch.equal(before,r.logits(x))

def test_prefix_causal_with_route_change(setup):
    b,r,x,y,a,bank=setup
    r.add('a',bank,x,a); r.add('b',bank,y,a)
    for k in (1,10,19,20,21,40,63):
        z=x.clone(); z[:,k:]=y[:,k:]
        assert torch.equal(r.logits(x)[:,:k],r.logits(z)[:,:k])
    assert m.prefix100(r,torch.Generator().manual_seed(4))==0

def test_corpus_disjoint():
    data,manifest=m.corpus(m.SEEDS[0]); used=set(); docs=set()
    for key,t in data.items():
        assert t.dtype==torch.long and t.min()>=0 and t.max()<=255
        for row in t.tolist():
            raw=bytes(row); raw.decode('utf-8'); w=m.windows(raw)
            assert raw not in docs and not w&used
            docs.add(raw); used.update(w)
    assert m.corpus(m.SEEDS[0])[1]==manifest

def test_bpb_is_bits():
    assert m.bpb(torch.zeros(2,3,256),torch.zeros(2,3,dtype=torch.long))==pytest.approx(8.)

def test_independent_bank_training(setup):
    b,r,x,y,a,bank=setup
    core=m.digest_model(b); old=bank.pack()
    new=m.train_bank(b,y,torch.Generator().manual_seed(4))
    assert m.digest_model(b)==core and bank.pack()==old and new.core==core
    assert all(p.grad is None for p in b.parameters())
