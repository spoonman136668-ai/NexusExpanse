"""Preregistered five-seed CPU long-context SWA/boundary comparison."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic, digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import cli_parity, training_parity
from benchmarks.phase65_corpus import DOMAINS, WEIGHTS, build, windows
from benchmarks.prefix_causality_dev import run, run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE = '54c243dfbffe9a9f3efff72e38706d9640ffb7b0'
RELEASE = 'cfd3308d988a2901ef4f95a454d0f6ab42f8439c'
PROTOCOL = ROOT / 'docs/PHASE66_SWA_BOUNDARY_CONTEXT_PREREG.md'
MANIFEST = ROOT / 'docs/PHASE66_CORPUS_MANIFEST.json'
SEEDS = (7801, 7802, 7803, 7804, 7805)
W, S, T, STEPS = 64, 4, 256, 64


def corpus():
    fit, check, manifest = build()
    streams = {f'{split}/{domain}': windows(raw) for split, group in [('fit', fit), ('check', check)]
               for domain, raw in group.items()}
    overlaps = {f'{left}:{right}': len(streams[left] & streams[right])
                for left, right in itertools.combinations(streams, 2)}
    if any(overlaps.values()):
        raise ValueError('shared 32-byte windows between corpus streams')
    manifest['all_stream_pair_shared_32_byte_windows'] = overlaps
    manifest['math_byte_share'] = {split: len(group['math']) / sum(map(len, group.values()))
                                   for split, group in [('fit', fit), ('check', check)]}
    if any(share > 0.15 for share in manifest['math_byte_share'].values()):
        raise ValueError('math byte cap exceeded')
    # No external pack/anchor is consumed. Absence is explicit, never a verified comparison.
    manifest['external_packs'] = 'not supplied or consumed; no external leakage qualification'
    return fit, check, manifest


def batches(seed, fit):
    rng = random.Random(f'phase66-batches:{seed}')
    result = []
    for _ in range(STEPS):
        batch = []
        for domain, raw in fit.items():
            for _ in range(WEIGHTS[domain] // 5):
                start = rng.randrange(len(raw) - T)
                batch.append(list(raw[start:start + T + 1]))
        result.append(torch.tensor(batch))
    return result


def init(seed, window):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(dim=64, n_layers=4, n_heads=4, ffn_mult=2,
                               max_seq_len=T, dropout=0.0, enable_skip=False, use_sdpa=True,
                               boundary_upper_start=2, boundary_stride_cap=16,
                               lower_swa_window=window)


def train(seed, window, data, count):
    model = init(seed, window)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    times = []
    for batch in data[:count]:
        start = time.perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        logits = model.forward_neural(batch[:, :-1])[0]
        F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1)).backward()
        optimizer.step()
        times.append(time.perf_counter_ns() - start)
    return model.eval(), times


@torch.inference_mode()
def measure(model, check):
    scores, total_nll, total_targets = {}, 0.0, 0
    for domain, raw in check.items():
        nll, count = 0.0, 0
        for start in range(0, len(raw) - 1, T):
            row = raw[start:start + T + 1]
            active = len(row) - 1
            data = torch.tensor([list(row.ljust(T + 1, b'\0'))])
            logits = model.forward_neural(data[:, :-1])[0]
            nll += float(F.cross_entropy(logits[0, :active], data[0, 1:active + 1], reduction='sum'))
            count += active
        scores[domain] = nll / (count * math.log(2))
        total_nll += nll
        total_targets += count
    return dict(aggregate=total_nll / (total_targets * math.log(2)), domains=scores, bytes=total_targets)


@torch.inference_mode()
def efficiency(control, candidate, check):
    rows = {}
    lower_start = candidate.boundary_upper_start
    for domain, raw in check.items():
        reference, active = control.new_kv_cache(), candidate.new_kv_cache()
        max_lower, max_upper = 0, 0
        peak_lower_bytes, control_lower_bytes = 0, 0
        for byte in raw[:T]:
            reference.append(byte)
            active.append(byte)
            max_lower = max(max_lower, *active.lower_slots)
            max_upper = max(max_upper, *active.upper_slots)
            peak_lower_bytes = max(peak_lower_bytes, sum(t.nbytes for pair in active.kv[:lower_start] for t in pair))
            control_lower_bytes = max(control_lower_bytes, sum(t.nbytes for pair in reference.kv[:lower_start] for t in pair))
        rows[domain] = dict(raw_bytes=T, peak_lower_slots=max_lower,
                            upper_slots=active.upper_slots, upper_slot_ratio=max_upper / T,
                            peak_lower_kv_bytes=peak_lower_bytes, control_lower_kv_bytes=control_lower_bytes,
                            lower_kv_reduction_pct=100 * (1 - peak_lower_bytes / control_lower_bytes))
    return dict(domains=rows, lower_bound=S + W,
                max_lower_slots=max(row['peak_lower_slots'] for row in rows.values()),
                max_upper_slot_ratio=max(row['upper_slot_ratio'] for row in rows.values()),
                mean_upper_slot_ratio=sum(row['upper_slot_ratio'] for row in rows.values()) / len(rows),
                peak_lower_kv_reduction_pct=min(row['lower_kv_reduction_pct'] for row in rows.values()))


@torch.inference_mode()
def verification(model, directory):
    sequence = list(range(256))  # all byte values, T == 4W
    tokens = torch.tensor([sequence])
    full = model.forward_neural(tokens)[0][0]
    fp32_diff = 0.0
    for fast in (False, True):
        cache = model.new_kv_cache(fast_kv_cache=fast)
        for t, byte in enumerate(sequence):
            fp32_diff = max(fp32_diff, float((full[t] - cache.append(byte)).abs().max()))
    raw, checks = snapshot_checks(NexusExpanseUnified(model, default_model().reader.counts), snapshot_quant='int8')
    path = directory / 'model-int8.pt'
    path.write_bytes(raw)
    report = json.loads(subprocess.check_output([sys.executable, '-m', 'nexus_expanse.cli',
                                                 'verify', '--snapshot', str(path)], cwd=ROOT))
    reference, fast = [NexusExpanseUnified.restore(raw, fast_kv_cache=flag) for flag in (False, True)]
    full = reference.forward_neural(tokens)[0][0]
    int8_diff, repacks = 0.0, []
    for t, byte in enumerate(sequence):
        for active in (reference, fast):
            result = active.step(byte, adapt=False).patch
            int8_diff = max(int8_diff, float((result - full[t].double().softmax(0)).abs().max()))
        if t in (S + W - 2, S + W - 1, S + W, T - 1):
            live = reference.snapshot(snapshot_quant='int8')
            restored = NexusExpanseUnified.restore(live, fast_kv_cache=True)
            repacks.append(restored.snapshot(snapshot_quant='int8') == live)
            int8_diff = max(int8_diff, float((restored.stream.append(255) - fast.stream.append(255)).abs().max()))
            # The isolated append changed fast only: reconstruct its original live cursor.
            fast = NexusExpanseUnified.restore(live, fast_kv_cache=True)
    # Also verify a live global cursor after the reader's full-context history evicts.
    for byte in range(32):
        reference.step(byte, adapt=False)
    live = reference.snapshot(snapshot_quant='int8')
    restored = NexusExpanseUnified.restore(live, fast_kv_cache=True)
    repacks.append(restored.snapshot(snapshot_quant='int8') == live)
    int8_diff = max(int8_diff, float((restored.stream.append(255) - reference.stream.append(255)).abs().max()))
    return dict(snapshot_sha256=hashlib.sha256(raw).hexdigest(), snapshot_bytes=len(raw), checks=checks,
                cli_verify=report, fp32_cached_max_diff=fp32_diff, int8_cached_max_diff=int8_diff,
                int8_live_repacks_exact=all(repacks))


def compare_seed(seed, fit, check, artifacts):
    data = batches(seed, fit)
    order = (0, W) if seed % 2 else (W, 0)
    for window in order:
        train(seed, window, data, 2)
    arms = {window: train(seed, window, data, STEPS) for window in order}
    reports = {window: dict(step_times_ns=times, train_seconds=sum(times) / 1e9, heldout=measure(model, check))
               for window, (model, times) in arms.items()}
    control, candidate = reports[0], reports[W]
    delta = {'aggregate': candidate['heldout']['aggregate'] - control['heldout']['aggregate'],
             **{domain: candidate['heldout']['domains'][domain] - control['heldout']['domains'][domain]
                for domain in DOMAINS}}
    ratio = candidate['train_seconds'] / control['train_seconds']
    compression = efficiency(arms[0][0], arms[W][0], check)
    artifacts.mkdir()
    review = verification(arms[W][0], artifacts)
    criteria = dict(bounded_lower=compression['max_lower_slots'] <= S + W,
                    global_upper_compression=compression['max_upper_slot_ratio'] <= 0.40,
                    no_collapse=delta['aggregate'] <= 0.02,
                    protected_domains=all(delta[d] <= 0.0 for d in ('prose', 'code', 'instruction')),
                    speed=ratio <= 1.00,
                    exact_replay=review['fp32_cached_max_diff'] == 0.0 and review['int8_cached_max_diff'] == 0.0
                    and review['int8_live_repacks_exact'] and review['cli_verify']['status'] == 'PASS')
    return dict(seed=seed, control=control, swa=candidate, bpb_deltas=delta, step_time_ratio=ratio,
                context_efficiency=compression, verification=review, criteria=criteria, passed=all(criteria.values()))


def boundary_flag_off(work, base, env):
    program = """
import sys
from pathlib import Path
import torch
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified
torch.manual_seed(66)
extra = dict(lower_swa_window=0, lower_swa_sinks=0) if sys.argv[2] == 'candidate' else {}
m = NexusExpanseByteCore(dim=32,n_layers=2,n_heads=4,ffn_mult=2,max_seq_len=32,
                         dropout=0.0,enable_skip=False,boundary_upper_start=1,**extra).eval()
r = NexusExpanseUnified(m,default_model().reader.counts)
p = Path(sys.argv[1]); p.mkdir()
with torch.inference_mode():
    torch.save(m.forward_neural(torch.arange(64).reshape(1,-1))[0],p/'logits.pt')
for quant in ('fp32','int8'):
    (p/(quant+'.pt')).write_bytes(r.snapshot(snapshot_quant=quant))
"""
    paths = [work / name for name in ('base', 'candidate')]
    for repo, path in zip((base, ROOT), paths, strict=True):
        subprocess.run([sys.executable, '-c', program, str(path), path.name], cwd=repo, env=env, check=True)
    results = {name: (paths[0] / name).read_bytes() == (paths[1] / name).read_bytes()
               for name in ('logits.pt', 'fp32.pt', 'int8.pt')}
    training = work / 'training'
    training.mkdir()
    results.update(training_parity(training, base))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--release', type=Path, required=True)
    args = parser.parse_args()
    out, base, release = args.out.resolve(), args.base.resolve(), args.release.resolve()
    if (git(ROOT, 'status', '--porcelain') or git(base, 'rev-parse', 'HEAD') != BASE
            or git(release, 'rev-parse', 'HEAD') != RELEASE or git(base, 'status', '--porcelain')
            or git(release, 'status', '--porcelain') or out.is_relative_to(ROOT) or out.exists()
            or out.with_suffix('.intent.json').exists()):
        parser.error('use clean frozen checkouts and a new external receipt')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, 'HEAD'], cwd=ROOT, check=True)
    if os.environ.get('PYTHONHASHSEED') != '0':
        parser.error('set PYTHONHASHSEED=0')
    fit, check, manifest = corpus()
    if manifest != json.loads(MANIFEST.read_bytes()):
        raise ValueError('corpus differs from frozen manifest')
    binding = dict(frozen_commit=git(ROOT, 'rev-parse', 'HEAD'), source_tree=git(ROOT, 'rev-parse', 'HEAD^{tree}'),
                   base_commit=BASE, release_commit=RELEASE, protocol_sha256=digest(PROTOCOL),
                   runner_sha256=digest(Path(__file__)), manifest_sha256=digest(MANIFEST))
    atomic(out.with_suffix('.intent.json'), binding)
    artifacts = out.parent / (out.stem + '-artifacts')
    artifacts.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = os.environ.copy()
    with tempfile.TemporaryDirectory(prefix='phase66-') as tmp:
        work = Path(tmp)
        off_base = boundary_flag_off(work, base, env)
    with tempfile.TemporaryDirectory(prefix='phase66-release-') as tmp:
        off_release = cli_parity(Path(tmp), release, env)
        off_release.update(training_parity(Path(tmp), release))
    prefixes = dict(legacy=run(), boundary_off=run_boundary(), boundary_swa=run_boundary(W, S))
    with forbid_donor_forward() as guard:
        rows = []
        for seed in SEEDS:
            row = compare_seed(seed, fit, check, artifacts / str(seed))
            rows.append(row)
            atomic(artifacts / f'{seed}.json', row)
            print(json.dumps({key: row[key] for key in ('seed', 'step_time_ratio', 'bpb_deltas', 'criteria')}), flush=True)
    engineering_checks = dict(prefix_exact=all(p['max_diff'] == 0.0 and not p['fails'] for p in prefixes.values()),
                              base_flag_off=all(off_base.values()), release_flag_off=all(off_release.values()),
                              replay_exact=all(row['criteria']['exact_replay'] for row in rows),
                              zero_donor=guard.donor_forward_calls == 0)
    passes = sum(row['passed'] for row in rows)
    # Full pytest is attached separately, bound to this frozen source; never inferred here.
    atomic(out, dict(schema='nexus-phase66-swa-boundary-context-dev-v1', **binding,
                     device='cpu', torch=str(torch.__version__), threads=1, window=W, sinks=S, context=T, steps=STEPS,
                     corpus=manifest, prefixes=prefixes, flag_off_base=off_base, flag_off_release=off_release,
                     rows=rows, engineering_checks=engineering_checks, donor_forward_calls=guard.donor_forward_calls,
                     seeds_passed=passes, accuracy_seeds_passed=sum(r['criteria']['no_collapse'] and r['criteria']['protected_domains'] for r in rows),
                     speed_seeds_passed=sum(r['criteria']['speed'] for r in rows),
                     mean_bpb_deltas={key: sum(row['bpb_deltas'][key] for row in rows) / len(rows) for key in ('aggregate', *DOMAINS)},
                     mean_step_time_ratio=sum(row['step_time_ratio'] for row in rows) / len(rows),
                     measured_gate='PASS' if passes >= 4 and all(engineering_checks.values()) else 'FAIL',
                     deployment='NOT_PROMOTED; synthetic CPU development only'))


if __name__ == '__main__':
    main()
