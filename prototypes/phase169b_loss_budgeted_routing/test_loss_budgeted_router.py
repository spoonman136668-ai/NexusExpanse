import torch
import pytest
import phase169_reference as m
import loss_budgeted_router as b

torch.set_num_threads(1)

@pytest.fixture
def fixture():
    torch.manual_seed(22)
    base=m.Base().eval().requires_grad_(False)
    r=b.Router(base)
    a=torch.full((12,64),65,dtype=torch.long)
    c=torch.full((12,64),66,dtype=torch.long)
    d=torch.full((12,64),67,dtype=torch.long)
    # Positive same-byte prediction without needing a training run.
    def bank(x):
        h=base.features(x)[0,m.WARM-1:].mean(0); w=torch.zeros(256,m.HIDDEN); w[x[0,0]]=h*10
        return m.Cartridge.quantize(w,r.core)
    return base,r,a,c,d,bank

def test_alpha_smooth():
    a=b.alpha(torch.tensor([.1,.2,.25,.3,.4]),.2,.1)
    assert torch.allclose(a,torch.tensor([0.,0.,.5,1.,1.]),atol=1e-6)

def test_admission_and_swap(fixture):
    base,r,a,c,d,bank=fixture
    k=bank(c); receipt=r.add('c',k,c,a)
    assert receipt['admitted'] and receipt['actual_positive_damage']<=b.BUDGET
    assert torch.equal(r.logits(a),base(a))
    before=r.logits(c).clone(); old=k.pack(); core=m.digest_model(base); key=r.keys['c']
    assert r.add('d',bank(d),d,a)['admitted']
    assert r.keys['c'][1:]==key[1:] and torch.equal(r.keys['c'][0],key[0])
    assert k.pack()==old and m.digest_model(base)==core
    assert torch.equal(before,r.logits(c))
    r.remove('d'); assert torch.equal(before,r.logits(c))

def test_reject_zero_gain(fixture):
    base,r,a,c,d,bank=fixture
    zero=m.Cartridge.quantize(torch.zeros(256,m.HIDDEN),r.core)
    assert not r.add('zero',zero,c,a)['admitted'] and not r.banks

def test_harmful_overlap_rejected(fixture):
    base,r,a,c,d,bank=fixture
    # Same routing key for anchor and domain, strongly harming anchors.
    anchor=a.clone(); anchor[:,m.WARM:]=66
    out=r.add('overlap',bank(a),a,anchor)
    assert not out['admitted'] or out['actual_positive_damage']<=b.BUDGET

def test_prefix(fixture):
    base,r,a,c,d,bank=fixture
    assert r.add('c',bank(c),c,a)['admitted']
    assert r.add('d',bank(d),d,a)['admitted']
    for k in [1,19,20,21,63]:
        x=c.clone(); x[:,k:]=d[:,k:]
        assert torch.equal(r.logits(c)[:,:k],r.logits(x)[:,:k])
    assert m.prefix100(r,torch.Generator().manual_seed(9))==0

def test_no_banks(fixture):
    base,r,a,*_=fixture
    assert torch.equal(r.logits(a),base(a))
    ix,alpha=r.select_alpha(a[:,:19]); assert (ix==-1).all() and (alpha==0).all()

def test_risk_cal_disjoint():
    data,a,manifest=b.corpus(123); used=set()
    for t in [*data.values(),a]:
        for row in t.tolist():
            w=m.windows(bytes(row)); assert not (w & used); used.update(w)
    assert manifest['risk_cal/Anchor']['records']==b.ANCHOR_N
