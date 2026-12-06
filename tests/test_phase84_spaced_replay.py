import pytest
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from nexus_expanse.spaced_replay import MAX_REVIEWS, ReplayConfig, SpacedReplay


def test_mid_band_admission_capacity_and_raw_bytes():
    raw = bytes(range(130)) + bytes((255, 0))
    replay = SpacedReplay(ReplayConfig(1.0, 1, 2), {"code": raw}, 2)
    replay.observe(0, [[(raw, 0)] * 32], [list(range(32))])
    replay.observe(1, [[(raw, i) for i in (1, 2, 3, 4)]], [[-10.0, 100.0, 19.0, 20.0]])
    assert replay.metrics()["admissions"] == 2
    assert replay.metrics()["evictions"] == 1
    assert list(replay.entries) == [("code", raw[8:11])]


def test_exact_expanding_intervals_including_restore_and_expiry():
    raw = bytes(range(100))
    corpus = {"code": raw}
    config = ReplayConfig(1.0, 3, 2)
    replay = SpacedReplay(config, corpus, 2)
    replay.observe(0, [[(raw, 0)] * 32], [list(range(32))])
    replay.observe(1, [[(raw, 8)]], [[20.0]])
    batch = [[(raw, 3)]]
    assert replay.select(2, batch) is None
    assert replay.select(3, batch) == [[(raw[16:19], 0)]]
    restored = SpacedReplay(config, corpus, 2)
    restored.load_state_dict(replay.state_dict(), 3)
    assert restored.state_dict() == replay.state_dict()
    assert restored.select(6, batch) is None
    assert restored.select(7, batch) == [[(raw[16:19], 0)]]
    assert restored.select(14, batch) is None
    assert restored.select(15, batch) == [[(raw[16:19], 0)]]
    assert restored.select(100, batch) is None
    assert restored.metrics()["reviews_by_number"] == [1] * MAX_REVIEWS
    assert restored.metrics()["mean_spacing_by_review"] == [2, 4, 8]


def test_replacement_is_atomic_and_matches_domain_and_window_length():
    code, prose = bytes(range(65)), bytes(range(255, 189, -1))
    replay = SpacedReplay(ReplayConfig(.5, 3, 1), {"code": code, "prose": prose}, 2)
    replay.observe(0, [[(code, 0)] * 32, [(prose, 0)] * 32], [list(range(32))] * 2)
    replay.observe(1, [[(code, 3)], [(prose, 32)]], [[20.0], [20.0]])
    assert replay.select(2, [[(code, 0)], [(prose, 32)]]) is None
    assert replay.select(3, [[(code, 0)], [(prose, 2)]]) is None
    assert replay.metrics()["reviews"] == 0
    assert replay.select(3, [[(code, 0)], [(prose, 32)]]) == [[(code[6:9], 0)], [(prose[64:], 0)]]


@pytest.mark.parametrize("config", [{"ratio": float("nan")}, {"ratio": 1.1},
                                    {"capacity": 0}, {"min_gap": -1}])
def test_reject_invalid_replay_config(config):
    with pytest.raises(ValueError, match="spaced replay"):
        ReplayConfig(**config)


def test_named_corpus_math_byte_cap_and_batch_geometry():
    train = {"math": bytes(17), "code": bytes(19), "prose": bytes(23)}
    geometry = scaling.Geometry(42, 32, 8, 1, 25, 1, 1)
    rows = []
    for step in range(25):
        batch = scaling.capped_training_rows(train, geometry, step)
        assert len(batch) == len(scaling.training_rows(train, geometry, step))
        rows.extend(batch)
        assert sum(raw is train["math"] for raw, _ in rows) * 100 <= len(rows) * 15
        assert all(len(raw) - index * geometry.context > geometry.context for raw, index in batch)


def test_accumulation_reviews_in_place_and_updates_once():
    raw = bytes(range(160))
    replay = SpacedReplay(ReplayConfig(1.0, 64, 1), {"stream": raw}, 8)
    replay.observe(0, [[(raw, 0)] * 32], [list(range(32))])
    replay.observe(1, [[(raw, 1), (raw, 2), (raw, 3), (raw, 4)]], [[0.0, 21.0, 22.0, 40.0]])
    geometry = scaling.Geometry(42, 32, 8, 1, 1, 1, 1, grad_accum=2)
    device = torch.device("cpu")
    model = scaling.model_for(geometry, "causal_attention_monarch", device)
    optimizer = torch.optim.AdamW(model.parameters())
    loss, targets = scaling.training_update(model, optimizer, [[(raw, 0)], [(raw, 1)]],
                                             geometry, "fp32", device, step=2, replay=replay)
    assert loss > 0 and targets == 2 * geometry.context
    assert replay.metrics()["reviews"] == 2 and replay.metrics()["replay_steps"] == 1
    assert {int(state["step"]) for state in optimizer.state.values()} == {1}


def test_mid_band_keeps_admitting_during_rapid_loss_decline():
    raw = bytes(range(256)) * 4
    replay = SpacedReplay(ReplayConfig(1.0, 64, 2), {"code": raw}, 2)
    for step in range(10):
        rows = [(raw, step * 8 + i) for i in range(8)]
        replay.observe(step, [rows], [[100.0 - step * 10 + i * .1 for i in range(8)]])
    assert replay.metrics()["admissions"] >= 8
    assert replay.select(12, [[(raw, i) for i in range(8)]]) is not None
