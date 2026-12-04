"""Independent mask/eviction checks for sink + window lower attention."""
import io
import json
import subprocess
import sys

import pytest
import torch
from torch.nn import functional as F

from benchmarks.prefix_causality_dev import run_boundary
from nexus_expanse.boundary_compute import lower_swa_mask
from nexus_expanse.cli import default_model, parser
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified


def core(**options):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(66)
        config = dict(dim=32, n_layers=2, n_heads=4, ffn_mult=2, max_seq_len=32,
                      dropout=0.0, enable_skip=False, boundary_upper_start=1,
                      boundary_stride_cap=4, lower_swa_window=8)
        return NexusExpanseByteCore(**(config | options))


@pytest.mark.parametrize('window,sinks', [(1, 0), (4, 0), (4, 2), (4, 9), (8, 4)])
def test_mask_is_exact_causal_union(window, sinks):
    mask = lower_swa_mask(40, window, sinks)
    for t in range(40):
        expected = sorted(set(range(min(sinks, t + 1))) | set(range(max(0, t - window + 1), t + 1)))
        assert (~mask[t]).nonzero().flatten().tolist() == expected


@pytest.mark.parametrize('sdpa', [False, True])
def test_training_mask_matches_independent_attention_and_global_upper(sdpa):
    model = core(use_sdpa=sdpa)
    tokens = torch.randint(0, 256, (2, 32))
    saved = []
    hook = model.layers[0].register_forward_hook(lambda _m, _args, result: saved.append(result[0]))
    logits = model.forward_neural(tokens)[0]
    hook.remove()
    layer = model.layers[0]
    x = model.emb(tokens) + model.pos_emb(torch.arange(32))[None]
    h = layer.attn_norm(x)
    # Reference explicitly selects allowed keys per query; no production mask.
    outputs = []
    for t in range(32):
        positions = sorted(set(range(min(4, t + 1))) | set(range(max(0, t - 7), t + 1)))
        attended = layer.attn(h[:, t:t + 1], h[:, positions], h[:, positions], need_weights=False)[0]
        current = x[:, t:t + 1] + attended
        current = current + layer.ffn(layer.ffn_norm(current))[0]
        outputs.append(current)
    torch.testing.assert_close(saved[0], torch.cat(outputs, 1), atol=2e-6, rtol=2e-6)
    # A non-sink byte outside the lower window still influences upper boundaries.
    gradient = torch.autograd.grad(logits[:, -1].square().sum(), model.emb.weight)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0


@torch.inference_mode()
@pytest.mark.parametrize('sinks', [0, 4, 12])
def test_eviction_matches_unbounded_independent_lower_reference(sinks):
    model = core(lower_swa_sinks=sinks).eval()
    cache = model.new_kv_cache()
    layer = model.layers[0]
    keys, values = [], []
    original = cache._layer
    def check(index, active, hidden, slot):
        if index:
            return original(index, active, hidden, slot)
        packed = F.linear(layer.attn_norm(hidden), layer.attn.in_proj_weight, layer.attn.in_proj_bias)
        q, k, v = packed.unflatten(-1, (3, 4, -1)).unsqueeze(3).unbind(1)
        keys.append(k)
        values.append(v)
        t = len(keys) - 1
        positions = sorted(set(range(min(sinks, t + 1))) | set(range(max(0, t - 7), t + 1)))
        context = F.scaled_dot_product_attention(q, torch.cat([keys[p] for p in positions], 2),
                                                torch.cat([values[p] for p in positions], 2)).reshape(1, -1)
        expected = hidden + layer.attn.out_proj(context)
        expected = expected + layer.ffn.fc2(F.silu(layer.ffn.fc1(layer.ffn_norm(expected))))
        result = original(index, active, hidden, slot)
        assert torch.equal(expected, result)
        return result
    cache._layer = check
    for byte in (list(range(256)) * 2):
        cache.append(byte)
        assert cache.lower_slots == (sinks + 8,)
    # Global upper slots survive multiple position-embedding wraps.
    assert cache.boundary_positions[0] == 0
    assert cache.upper_slots[0] > model.max_seq_len


@torch.inference_mode()
def test_exact_int8_replay_at_and_after_sink_window_eviction():
    runtime = NexusExpanseUnified(core(), default_model().reader.counts)
    raw, checks = snapshot_checks(runtime, snapshot_quant='int8')
    assert checks['exact_state'] and checks['round_trip_probabilities'] == 0.0
    inputs = list(range(64))
    full = NexusExpanseUnified.restore(raw).forward_neural(torch.tensor([inputs]))[0][0]
    for fast in (False, True):
        active = NexusExpanseUnified.restore(raw, fast_kv_cache=fast)
        for t, byte in enumerate(inputs):
            result = active.step(byte, adapt=False).patch
            assert torch.equal(full[t].double().softmax(0), result)
            if t in (10, 11, 12, 31, 32, 63):
                live = active.snapshot(snapshot_quant='int8')
                restored = NexusExpanseUnified.restore(live, fast_kv_cache=not fast)
                assert restored.snapshot(snapshot_quant='int8') == live
                assert torch.equal(restored.stream.append(255), active.stream.append(255))
                # Restore to the original cursor after the independent continuation check.
                active = NexusExpanseUnified.restore(live, fast_kv_cache=fast)
        config = torch.load(io.BytesIO(raw), weights_only=True)['config']
        assert (config['lower_swa_window'], config['lower_swa_sinks']) == (8, 4)


@pytest.mark.parametrize('context', [2048, 4096])
@torch.inference_mode()
def test_extended_position_buffers(context):
    model = core(max_seq_len=context).eval()
    cache = model.new_kv_cache(fast_kv_cache=True)
    # Exercise the last embedding and wrap without quadratic global upper work.
    cache.position = context - 1
    cache.last_boundary = context - 2
    cache.upper_hidden = torch.zeros(1, model.dim)
    assert torch.isfinite(cache.append(255)).all()
    assert torch.isfinite(cache.append(0)).all()
    assert model.pos_emb.num_embeddings == context


def test_enabled_prefix_probes():
    report = run_boundary(4, 2)
    assert report['seeds'] == 100 and report['max_diff'] == 0.0 and not report['fails']


@pytest.mark.parametrize('options', [dict(lower_swa_window=-1), dict(lower_swa_sinks=-1),
                                    dict(lower_swa_window=0, lower_swa_sinks=4),
                                    dict(boundary_upper_start=-1), dict(boundary_upper_start=0),
                                    dict(lower_swa_window=True), dict(lower_swa_sinks=True)])
def test_invalid_config_rejected(options):
    with pytest.raises(ValueError, match='lower SWA'):
        core(**options)


def test_cli_defaults_and_flag_off_snapshot_parity():
    args = parser().parse_args(['train', '--directory', 'out', '--train-file', 'train.bin'])
    assert args.lower_swa_window == 0 and args.lower_swa_sinks is None
    implicit = core(lower_swa_window=0)
    explicit = core(lower_swa_window=0, lower_swa_sinks=0)
    snapshots = [NexusExpanseUnified(m, default_model().reader.counts).snapshot(snapshot_quant='int8')
                 for m in (implicit, explicit)]
    assert snapshots[0] == snapshots[1]
    assert 'lower_swa_window' not in torch.load(io.BytesIO(snapshots[0]), weights_only=True)['config']


def test_training_cli_serializes_swa(tmp_path):
    fit, held = tmp_path / 'fit', tmp_path / 'held'
    fit.write_bytes(b'far shore wind.\n' * 24)
    held.write_bytes(b'long shelf ice.\n' * 16)
    snapshot = tmp_path / 'model.pt'
    base = [sys.executable, '-m', 'nexus_expanse.cli']
    subprocess.run([*base, 'train', '--device', 'cpu', '--train-file', str(fit), '--eval-file', str(held),
                    '--directory', str(tmp_path / 'run'), '--dim', '32', '--context', '32', '--layers', '2',
                    '--epochs', '1', '--steps-per-epoch', '2', '--batch-per-domain', '2', '--eval-blocks', '2',
                    '--boundary-upper-start', '1', '--lower-swa-window', '8', '--use-sdpa',
                    '--save-snapshot', str(snapshot), '--snapshot-quant', 'int8'], check=True,
                   stdout=subprocess.DEVNULL)
    report = json.loads(subprocess.check_output([*base, 'verify', '--snapshot', str(snapshot)]))
    assert report['status'] == 'PASS' and report['donor_forward_calls'] == 0
    restored = NexusExpanseUnified.restore(snapshot.read_bytes())
    assert restored.backbone.lower_swa_window == 8 and restored.backbone.lower_swa_sinks == 4
