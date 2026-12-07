#!/usr/bin/env python3
"""One-command engineering qualification; scientific promotion requires frozen real data.

RTX 5070 Ti: python scripts/qualify_phase98_gpu.py --out ../nexus_out/phase98-gpu.json
CPU evidence: add --device cpu. Existing receipts are never overwritten.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--out', type=Path, default=ROOT.parent / 'nexus_out/phase98-gpu.json')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('receipt already exists; choose a fresh output')
    import torch
    from nexus_expanse.simpo_selfplay import BytePreference, SimPOSelfPlayTrainer, simpo_loss
    torch.set_num_threads(1)
    receipt = dict(schema='nexus-phase98-dev-v1',
                   source_sha=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                   base_sha='f2be574d721b4e677d3d2fe2eeaa585c3e0ef032',
                   device=args.device, python=sys.version, torch=str(torch.__version__),
                   raw_byte_ids=[0, 255], tokenizer=False, donor_forward_calls=0,
                   training_corpus=None, math_share=None, math_share_status='NO_LM_TRAINING',
                   scientific_gate='REVIEW_PENDING', deployment='UNVERIFIED',
                   scientific_gain_verified=False, commands=[])
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    failures = []
    log_dir = ROOT.parent / 'nexus_out' / ('phase98-' + str(os.getpid()))
    log_dir.mkdir(parents=True, exist_ok=False)
    print(json.dumps(dict(log_directory=str(log_dir))), flush=True)
    for command in ([sys.executable, '-m', 'pytest', '-q', '-W', 'error'],
                    [sys.executable, 'benchmarks/prefix_causality_dev.py'],
                    [sys.executable, 'benchmarks/prefix_causality_dev.py', '--boundary'],
                    [sys.executable, 'benchmarks/prefix_causality_dev.py', '--boundary', '--lower-dim', '16', '--lower-heads', '2']):
        log_path = log_dir / ('command-' + str(len(receipt['commands'])) + '.log')
        with log_path.open('x') as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        output = log_path.read_text()
        record = dict(argv=command[1:], returncode=result.returncode, stdout=output, stderr='',
                      output_sha256=hashlib.sha256(output.encode()).hexdigest())
        if 'prefix_causality_dev.py' in command:
            try:
                probe = json.loads(output)
                if probe['max_diff'] != 0.0 or probe['seeds'] != 100 or probe['fails']:
                    failures.append('strict prefix causality')
            except (ValueError, KeyError):
                failures.append('missing prefix evidence')
        if result.returncode:
            failures.append(command[1:])
        receipt['commands'].append(record)
        print(json.dumps(dict(argv=command[1:], returncode=result.returncode)), flush=True)
    receipt['reference_models'] = 0
    receipt['simpo_defaults'] = dict(beta=2.0, gamma=0.5, sft_weight=1.0)
    receipt['added_base_parameters'] = receipt['added_kv_bytes'] = 0
    receipt['gpu'] = None
    if args.device == 'cuda':
        if not torch.cuda.is_available() or '5070 Ti' not in torch.cuda.get_device_name():
            failures.append('RTX 5070 Ti required')
        else:
            from nexus_expanse.core import NexusExpanseByteCore
            torch.cuda.reset_peak_memory_stats()
            with torch.random.fork_rng(devices=[0]):
                torch.manual_seed(0)
                model = NexusExpanseByteCore(dim=1024, n_heads=16, n_layers=16, max_seq_len=128,
                                             dropout=0, enable_skip=False).cuda().eval()
                optimizer = torch.optim.AdamW(model.parameters(), lr=1e-7, foreach=False)
                row = BytePreference(b'Q:', b'clear', b'wrong', 'instruction')
                trainer = SimPOSelfPlayTrainer(model, optimizer, [row], b'Independent held prose.')
                result = trainer.step(0)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    from nexus_expanse.simpo_selfplay import preference_scores
                    scores = preference_scores(model, row)
                    loss = simpo_loss(scores[:1], scores[1:])
                if loss.dtype != torch.float32 or not torch.isfinite(loss):
                    failures.append('GPU FP32 loss under BF16 autocast')
                receipt['gpu_training_step'] = result
                peak = torch.cuda.max_memory_allocated()
                receipt['gpu'] = dict(name=torch.cuda.get_device_name(), peak_bytes=peak, bf16=True)
                if peak > 12 * 1024**3:
                    failures.append('12 GiB memory cap')
    receipt['engineering'] = 'PASS' if not failures else 'FAIL'
    receipt['failures'] = failures
    receipt['five_pillar_scores'] = None
    receipt['limitations'] = ['No frozen scientific corpus/snapshot supplied; no capability claim.',
                              'GPU deployment remains UNVERIFIED; this runner qualifies engineering only.']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as target:
        json.dump(receipt, target, indent=2, allow_nan=False)
        target.write('\n')
    print(json.dumps(dict(receipt=str(args.out), engineering=receipt['engineering'])))
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
