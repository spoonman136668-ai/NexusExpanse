import copy
import io
import json
import math

import pytest
import torch
from torch.nn import functional as F

from freezeout_layerdrop_trainer import (
    ARMS, DOMAINS, SEEDS, ByteModel, Config, Trainer, benchmark,
    pack_int8, prepare, restore_int8, smoke_corpus, tiled_project,
)


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def batch():
    return torch.randint(0, 256, (3, 19), generator=torch.Generator().manual_seed(84))


def test_progressive_freeze_exact_and_backward_cut():
    torch.manual_seed(7)
    model = ByteModel()
    trainer = Trainer(model, Config(20, freeze=True))
    assert trainer.cut_steps == (6, 9, 12, 15)
    snapshots = {}
    graph = {}
    handles = [layer.register_forward_hook(lambda m, i, o, j=j: graph.update({j: o.requires_grad}))
               for j, layer in enumerate(model.lower)]
    try:
        for step in range(23):
            for j, cut in enumerate(trainer.cut_steps):
                if step == cut:
                    snapshots[j] = [p.detach().clone() for p in trainer.groups[j]]
            trainer.train_batch(batch())
            for j, cut in enumerate(trainer.cut_steps):
                group = trainer.groups[j]
                expected = 0. if step >= cut else .003 * (1 + math.cos(math.pi * step / cut)) / 2
                assert trainer.optimizer.param_groups[j]["lr"] == expected
                if step >= cut:
                    assert not graph[j]
                    assert all(p.grad is None and not p.requires_grad for p in group)
                    assert all(p not in trainer.optimizer.state for p in group)
                    assert all(torch.equal(p, before) for p, before in zip(group, snapshots[j]))
                else:
                    assert graph[j] and all(p.grad is not None for p in group)
            assert all(p.grad is not None for p in model.head.parameters())
        assert trainer.donor_forward_calls == 0
    finally:
        for handle in handles:
            handle.remove()


def test_flag_off_bit_parity_against_plain_adamw():
    torch.manual_seed(9)
    a = ByteModel()
    b = copy.deepcopy(a)
    t = Trainer(a, Config())
    opt = torch.optim.AdamW(b.parameters(), lr=.003, foreach=False)
    rng = t.mask_rng.get_state().clone()
    ids = batch()
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        expected = b(ids[:, :-1])
        loss = F.cross_entropy(expected.reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        assert t.train_batch(ids) == float(loss.detach()) / math.log(2.)
        assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
        assert torch.equal(a(ids), b(ids))
    assert torch.equal(rng, t.mask_rng.get_state())


def test_layerdrop_bypass_and_scaled_residual():
    torch.manual_seed(13)
    model = ByteModel()
    ids = batch()
    seen = []
    handles = [layer.mix.register_forward_hook(lambda m, i, o, j=j: seen.append(j))
               for j, layer in enumerate(model.upper)]
    mask = tuple(i % 2 == 0 for i in range(12))
    actual = model(ids, mask, .2)
    assert seen == [i for i in range(12) if mask[i]]
    for h in handles:
        h.remove()
    x = model.embedding(ids)
    for layer in model.lower:
        x = layer(x)
    for i, layer in enumerate(model.upper):
        if mask[i]:
            x = x + layer.delta(x) / .8
    assert torch.equal(actual, tiled_project(x, model.head))
    actual.sum().backward()
    for i, layer in enumerate(model.upper):
        assert all((p.grad is not None) == mask[i] for p in layer.parameters())


def test_seeded_masks_and_skipped_weights():
    torch.manual_seed(19)
    a = ByteModel()
    b = copy.deepcopy(a)
    ta = Trainer(a, Config(drop_prob=.2))
    tb = Trainer(b, Config(drop_prob=.2))
    dropped = 0
    for _ in range(32):
        before = [[p.detach().clone() for p in l.parameters()] for l in a.upper]
        ta.train_batch(batch())
        tb.train_batch(batch())
        assert ta.last_keep == tb.last_keep
        dropped += ta.last_keep.count(False)
        for i, keep in enumerate(ta.last_keep):
            if not keep:
                assert all(p.grad is None and torch.equal(p, q)
                           for p, q in zip(a.upper[i].parameters(), before[i]))
        assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert 0 < dropped < 32 * 12


def test_inference_no_added_parameters_or_cache_and_eval_parity():
    model = ByteModel()
    original = copy.deepcopy(model)
    before = {k: v.numel() for k, v in model.state_dict().items()}
    trainer = Trainer(model, Config(1, freeze=True, drop_prob=.2))
    trainer.step_index = 1
    trainer.schedule()
    model.eval()
    original.eval()
    assert {k: v.numel() for k, v in model.state_dict().items()} == before
    assert list(model.named_buffers()) == list(original.named_buffers()) == []
    assert set(vars(model)) == set(vars(original))
    with torch.inference_mode():
        assert torch.equal(model(batch(), (False,) * 12, .2), original(batch()))
    assert trainer.donor_forward_calls == 0


@pytest.mark.parametrize("training", [False, True])
def test_prefix_causality_100_probes(training):
    model = ByteModel().train(training)
    rng = torch.Generator().manual_seed(91)
    mask = (True, False) * 6
    with torch.no_grad():
        for i in range(100):
            a = torch.randint(0, 256, (2, 65), generator=rng)
            k = i % 64 + 1
            b = a.clone()
            b[:, k:] = (b[:, k:] + 1) % 256
            assert torch.equal(model(a, mask, .2)[:, :k], model(b, mask, .2)[:, :k])
            # Compare literal truncated prefixes too, not just same-shape suffix mutations.
            assert torch.equal(model(a, mask, .2)[:, :k], model(a[:, :k], mask, .2))


def test_int8_serialization_bit_exact():
    torch.manual_seed(29)
    model = ByteModel()
    t = Trainer(model, Config(5, freeze=True, drop_prob=.2))
    for _ in range(6):
        t.train_batch(batch())
    packed = pack_int8(model)
    f = io.BytesIO()
    torch.save(packed, f)
    f.seek(0)
    loaded = torch.load(f, weights_only=True)
    a = restore_int8(ByteModel(), loaded).eval()
    b = restore_int8(ByteModel(), packed).eval()
    again = pack_int8(a)
    for k, (q, s) in packed.items():
        assert q.dtype == torch.int8
        assert torch.equal(q, loaded[k][0]) and s == loaded[k][1]
        assert torch.equal(q, again[k][0]) and s == again[k][1]
    assert torch.equal(a(batch()), b(batch()))


@pytest.mark.parametrize("kwargs", [{"steps": 0}, {"lr": 0}, {"drop_prob": 1}, {"drop_prob": -1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        Config(**kwargs)


def test_corpus_negative_controls():
    corpus = smoke_corpus()
    corpus["train"]["math"] = ["é" * 500]
    with pytest.raises(ValueError, match="math byte cap"):
        prepare(corpus)
    corpus = smoke_corpus()
    corpus["heldout"]["prose"] = corpus["train"]["prose"]
    with pytest.raises(ValueError, match="shared"):
        prepare(corpus)


def test_five_seed_matched_step_and_wall_smoke(tmp_path):
    receipt = benchmark()
    rows = receipt["rows"]
    assert len(rows) == 30
    assert receipt["corpus_math_share"] <= .15
    assert {(r["seed"], r["regime"], r["arm"]) for r in rows} == {
        (s, m, a) for s in SEEDS for m in ("steps", "wall") for a in ARMS}
    for r in rows:
        assert r["steps"] > 0 and r["seconds"] > 0
        assert r["math_share"] <= .15 and r["donor_forward_calls"] == 0
        assert set(r["bpb"]) == set(DOMAINS)
        assert all(math.isfinite(v) and v >= 0 for v in r["bpb"].values())
        if r["regime"] == "steps":
            assert r["steps"] == receipt["planned_steps"]
        else:
            assert r["seconds"] >= receipt["wall_budget"]
    for s in SEEDS:
        assert len({r["raw_bytes"] for r in rows if r["seed"] == s and r["regime"] == "steps"}) == 1
    (tmp_path / "smoke.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))
