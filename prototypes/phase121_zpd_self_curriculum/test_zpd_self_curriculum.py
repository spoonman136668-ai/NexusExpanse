import json
import random
import statistics
import pytest
import torch
from zpd_self_curriculum import (DOMAINS, RESTRICTED, SEEDS, Budget, BytePilot,
    ZPDCurriculumController, generate, heldout, batch, run)

@pytest.fixture(scope='session', autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_budget_prefix_and_bytes():
    rng = random.Random(1)
    b = Budget()
    c = ZPDCurriculumController(2)
    for _ in range(1000):
        t = c.choose([generate(d,10 if d in RESTRICTED else 1,rng) for d in DOMAINS],b)
        assert 100*b.restricted <= 15*b.count
        assert 100*b.restricted_bytes <= 15*b.bytes
        assert len(t.wire) > 0
    assert 0 < b.restricted < b.count
    with pytest.raises(ValueError):
        Budget().add(generate('math',1,rng))


def test_disjoint_tasks_and_raw_bytes():
    h = heldout()
    ids = {t.prompt for t in h}
    assert len(ids) == len(h) == 448
    assert h == heldout()
    rng = random.Random(91)
    for d in DOMAINS:
        for l in range(1,9):
            for _ in range(50):
                t = generate(d,l,rng)
                assert t.prompt not in ids
                assert 0 <= t.answer <= 255
                assert t.prompt.decode('utf8').encode('utf8') == t.prompt
    assert max(len(t.prompt) for t in h) <= 30


def test_difficulty_moves_and_stays_in_band():
    rng = random.Random(3)
    c = ZPDCurriculumController(5)
    def observe(level, outcomes):
        c.observe([generate('string',level,rng) for _ in outcomes],outcomes)
    observe(1,[1]*16)
    assert c.level['string']==2
    observe(2,[1]*16)
    assert c.level['string']==3
    observe(3,[0]*16)
    assert c.level['string']==2
    for _ in range(5):
        observe(2,[0,1]*8)
    assert c.level['string']==2 and c.in_band('string',2)
    b = Budget()
    for _ in range(20):
        assert c.choose([generate('string',2,rng),generate('code',1,rng)],b).domain=='string'
    assert c.frontier==20 and c.fallback==0


def test_strict_no_frontier_fails_closed_and_reproducible():
    c = ZPDCurriculumController(2,strict=True)
    rng = random.Random(2)
    b = Budget()
    options = [generate(d,1,rng) for d in DOMAINS]
    with pytest.raises(RuntimeError,match='frontier'):
        c.choose(options,b)
    assert b.count==0
    c.observe([options[0]]*16,[0,1]*8)
    assert c.choose(options,b)==options[0]
    a,z = ZPDCurriculumController(4),ZPDCurriculumController(4)
    ba,bz = Budget(),Budget()
    assert [a.choose(options,ba) for _ in range(50)] == [z.choose(options,bz) for _ in range(50)]


def test_no_inference_changes():
    torch.manual_seed(7)
    model = BytePilot().eval()
    x,m,_ = batch(heldout()[:8])
    before = model(x,m).detach().clone()
    state = {k:v.clone() for k,v in model.state_dict().items()}
    params = sum(p.numel() for p in model.parameters())
    controller = ZPDCurriculumController(1)
    controller.choose([generate('string',1,random.Random(0))],Budget())
    assert torch.equal(before,model(x,m))
    assert params == sum(p.numel() for p in model.parameters())
    assert all(torch.equal(v,model.state_dict()[k]) for k,v in state.items())
    assert not list(model.buffers())
    assert not isinstance(controller,torch.nn.Module)


def test_five_seed_comparison():
    rows = [run(seed,arm) for seed in SEEDS for arm in ('uniform','fixed','adaptive')]
    for r in rows:
        assert r['episodes']==2880 and r['overlap']==0
        assert r['math_share']<=.15 and r['math_byte_share']<=.15
        assert len(r['curve'])==4 and all(0<=x<=1 for x in r['curve'])
    assert len({r['eval_sha256'] for r in rows})==1
    print('PILOT_ROWS='+json.dumps(rows,sort_keys=True))
    # Scientific superiority is deliberately not an engineering assertion.
    for arm in ('uniform','fixed','adaptive'):
        sub = [r for r in rows if r['arm']==arm]
        print(arm, 'final', statistics.mean(r['final'] for r in sub),
              'auc',statistics.mean(r['auc'] for r in sub))
