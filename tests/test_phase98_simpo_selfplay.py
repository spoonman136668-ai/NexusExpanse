"""Response-byte objectives, exact opt-out, and transactional rollback gates."""
from copy import deepcopy
import math
from pathlib import Path

import pytest
import torch

from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.simpo_selfplay import (BytePreference, SimPOSelfPlayTrainer,
    augment_sft_loss, fw128_bpb, preference_scores, response_log_probability,
    simpo_loss, validate_preferences)


@pytest.fixture(autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def core():
    torch.manual_seed(98)
    return NexusExpanseByteCore(dim=32, n_heads=4, n_layers=2, max_seq_len=32,
                               dropout=0.0, enable_skip=False).eval()


def rows():
    return [BytePreference(b'Q:', b'clear', b'wrong', 'instruction')]


def test_response_only_masked_fp32_score_and_gradients():
    logits = torch.randn(2, 9, 256, dtype=torch.bfloat16, requires_grad=True)
    targets = torch.randint(0, 256, (2, 9))
    mask = torch.zeros(2, 9, dtype=torch.bool)
    mask[:, 3:7] = True
    score = response_log_probability(logits, targets, mask)
    expected = logits.float().log_softmax(-1).gather(-1, targets[...,None]).squeeze(-1)[:, 3:7].mean(-1)
    assert score.dtype == torch.float32 and torch.equal(score, expected)
    score.sum().backward()
    assert torch.count_nonzero(logits.grad[:, :3]) == 0
    assert torch.count_nonzero(logits.grad[:, 7:]) == 0
    assert torch.count_nonzero(logits.grad[:, 3:7]) > 0


def test_byte_normalization_counts_multibyte_utf8():
    model = core()
    row = BytePreference('é:'.encode(), '猫'.encode(), b'xx', 'prose')
    scores = preference_scores(model, row)
    for index, response in enumerate((row.chosen, row.rejected)):
        values = torch.tensor([list(row.prompt+response)])
        logits = model.forward_neural(values[:, :-1])[0].float()
        logs = logits.log_softmax(-1).gather(-1, values[:,1:,None]).squeeze(-1)
        assert torch.allclose(scores[index], logs[0, len(row.prompt)-1:].sum()/len(response), atol=1e-6)


def test_stable_margin_and_sft_anchor():
    chosen = torch.tensor([-0.1, -1000.0], requires_grad=True)
    rejected = torch.tensor([-1000.0, -0.1], requires_grad=True)
    loss = simpo_loss(chosen, rejected)
    expected = torch.nn.functional.softplus(.5-2*(chosen-rejected)).mean()-chosen.mean()
    assert loss.dtype == torch.float32 and torch.equal(loss, expected) and torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(chosen.grad).all() and torch.isfinite(rejected.grad).all()


def test_flag_off_is_same_loss_object_and_graph():
    x = torch.randn(3, requires_grad=True)
    loss = x.square().mean()
    assert augment_sft_loss(loss, weight=0.0) is loss
    assert torch.equal(torch.autograd.grad(loss, x, retain_graph=True)[0],
                       torch.autograd.grad(augment_sft_loss(loss), x)[0])


@pytest.mark.parametrize('kwargs', [{'beta':0}, {'gamma':-1}, {'sft_weight':float('nan')}])
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        simpo_loss(torch.zeros(1), torch.zeros(1), **kwargs)


def test_math_cap_raw_bytes_and_firewall_before_training():
    good = [BytePreference(b'P', b'a'*96, b'b'*96, 'prose'), BytePreference(b'M', b'2', b'3', 'math')]
    report = validate_preferences(good)
    assert report['training_bytes'] == 198 and report['math_bytes'] == 4
    with pytest.raises(ValueError, match='math'):
        validate_preferences([BytePreference(b'Q', b'2', b'3', 'math')])
    raw = b'this anchor shares a complete thirty-two byte span'
    with pytest.raises(ValueError, match='overlap'):
        validate_preferences([BytePreference(raw, b'Y', b'N', 'prose')], blocked=[raw])


def test_guard_restores_weights_buffers_optimizer_gradients_and_rng():
    model = core()
    opt = torch.optim.AdamW(model.parameters(), lr=.01, foreach=False)
    calls = []
    def score(_model, _raw):
        calls.append(1)
        return 8.0 if len(calls) < 3 else 8.011
    trainer = SimPOSelfPlayTrainer(model, opt, rows(), b'unrelated anchor', score=score)
    before = {key:value.clone() for key,value in model.state_dict().items()}
    optimizer_before = deepcopy(opt.state_dict())
    rng_before = torch.get_rng_state().clone()
    result = trainer.step(0)
    assert not result['accepted'] and result['rollback_bit_exact'] and trainer.stopped
    assert all(torch.equal(before[key],value) for key,value in model.state_dict().items())
    assert opt.state_dict() == optimizer_before
    assert all(p.grad is None for p in model.parameters())
    assert torch.equal(torch.get_rng_state(), rng_before)
    with pytest.raises(RuntimeError, match='stopped'):
        trainer.step(0)


def test_guard_compares_cumulative_drift_to_initial_anchor():
    model=core(); opt=torch.optim.AdamW(model.parameters(), lr=1e-6, foreach=False)
    measurements=iter([8.0,8.0,8.006,8.006,8.012])
    trainer=SimPOSelfPlayTrainer(model,opt,rows(),b'held anchor',score=lambda *_:next(measurements))
    assert trainer.step(0)['accepted']
    accepted = {key:value.clone() for key,value in model.state_dict().items()}
    assert not trainer.step(0)['accepted']
    assert all(torch.equal(accepted[key],value) for key,value in model.state_dict().items())


def test_real_fw128_guard_and_no_added_model_state():
    model=core(); opt=torch.optim.AdamW(model.parameters(), lr=1e-7, foreach=False)
    keys = set(model.state_dict())
    params=sum(p.numel() for p in model.parameters())
    trainer=SimPOSelfPlayTrainer(model,opt,rows(),b'Independent held prose.',weight=1.0)
    result=trainer.step(0)
    assert result['accepted'] and result['anchor_drift'] <= .01
    assert set(model.state_dict()) == keys and sum(p.numel() for p in model.parameters()) == params
    assert math.isfinite(fw128_bpb(model,b'Independent held prose.'))


def test_cli_zero_weight_dispatch_matches_original(tmp_path, monkeypatch):
    from nexus_expanse import cli
    calls=[]
    monkeypatch.setattr(cli.scaling,'main',lambda argv:calls.append(argv))
    train=tmp_path/'train';held=tmp_path/'held'
    train.write_bytes(b'fit');held.write_bytes(b'held')
    command=['train','--train-file',str(train),'--eval-file',str(held),'--directory',str(tmp_path/'run')]
    cli.main(command)
    cli.main(command+['--simpo-weight','0.0','--simpo-beta','2.0','--simpo-gamma','0.5','--simpo-sft-weight','1.0'])
    assert calls[0] == calls[1]


def test_cli_restored_int8_model_is_trainable_and_exports_exactly(tmp_path, monkeypatch, capsys):
    import json
    from nexus_expanse import cli
    monkeypatch.setattr(cli.scaling, 'git', lambda *_: b'')
    snapshot=tmp_path/'base.pt';snapshot.write_bytes(cli.default_model().snapshot(snapshot_quant='int8'))
    pair=tmp_path/'pairs.jsonl'
    pair.write_text(json.dumps(dict(prompt_hex=b'Q:'.hex(),chosen_hex=b'clear'.hex(),rejected_hex=b'wrong'.hex(),domain='instruction'))+'\n')
    anchor=tmp_path/'fw128';anchor.write_bytes(b'Independent held prose.')
    output=tmp_path/'out.pt'
    cli.main(['train','--simpo-pairs',str(pair),'--simpo-weight','1','--simpo-fw128-file',str(anchor),
              '--init-snapshot',str(snapshot),'--save-snapshot',str(output),'--snapshot-quant','int8',
              '--directory',str(tmp_path/'unused_run'),'--simpo-steps','1','--lr','0.0000001','--device','cpu'])
    report=json.loads(capsys.readouterr().out)
    assert report['status'] == 'PASS' and report['ledger'][0]['accepted']
    assert report['ledger'][0]['anchor_drift'] <= .01
    assert report['exact_state'] and report['round_trip_probabilities'] == 0.0
    assert report['reference_models'] == report['donor_forward_calls'] == 0
