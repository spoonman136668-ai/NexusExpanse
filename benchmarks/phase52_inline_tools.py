"""Frozen offline CPU integration gate for reference-blind inline tools."""
import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmarks.dev_artifacts import atomic, digest
from benchmarks.gate17_gpu_scaling_harness import git
from nexus_expanse import cli
from nexus_expanse.inline_tools import InlineTools
from nexus_expanse.verified_search import VerifiedByteSearch, Verification
BASE = '42d673ee8e49f1742caca3d78bbe8f7e5b4668a7'
PREREG = 'docs/PHASE52_INLINE_TOOLS_PREREG.md'


def scripted_forecasts(block, result, answer, *, clean=False, sink=None):
    """Synthetic emitter conditions its final answer on bytes actually observed."""
    def forecasts(self, prompt, tap=None):
        observed = bytearray()
        while True:
            pos = len(observed)
            if clean:
                target = answer
            elif pos < len(block):
                target = block
            elif bytes(observed).startswith(block + b'<out>' + result + b'</out>'):
                target = block + b'<out>' + result + b'</out>' + answer
            elif bytes(observed).startswith(block) and b'<out>'.startswith(bytes(observed)[len(block):]):
                target = block + b'WRONG\n\n'
            else:
                target = bytes(observed) + b'WRONG\n\n'
            byte = target[pos] if pos < len(target) else 10
            probs = torch.zeros(256, dtype=torch.float64)
            probs[byte] = 1.
            received = yield probs
            observed.append(received)
            if sink is not None:
                sink.append(received)
    return forecasts


def seed_run(snapshot, seed):
    rng = random.Random(seed)
    rows = []
    for tag in ('calc', 'py', 'clean'):
        a = rng.randrange(100, 200)
        result = str(a + 7).encode()
        block = (b'<calc>' + str(a).encode() + b'+7</calc>' if tag == 'calc' else
                 b'<py>total = sum(range(1, 11))\nreturn total</py>')
        if tag == 'py': result = b'55'
        answer = b'\nANSWER=' + result + b'\n\n'
        verify = lambda raw: Verification(raw.endswith(answer), int(raw.endswith(answer)), 1, None)
        outcomes = []
        for enabled in (False, True):
            engine = VerifiedByteSearch(snapshot, always_wake=True, no_episodic=True,
                                        inline_tools=enabled, max_inline_tools=3, batch_candidates=False)
            with patch.object(VerifiedByteSearch, '_forecasts', scripted_forecasts(block, result, answer, clean=tag=='clean')):
                report = engine.run(b'fixture', verify, candidates=8, max_bytes=160, stop_bytes=b'\n\n', seed=seed)
                replay = engine.run(b'fixture', verify, candidates=8, max_bytes=160, stop_bytes=b'\n\n', seed=seed)
            assert [(c.raw,c.logprob,c.inline) for c in report.candidates] == [(c.raw,c.logprob,c.inline) for c in replay.candidates]
            assert report.donor_forward_calls == 0
            outcomes.append(dict(correct=report.selected.verification.passed, raw=report.selected.raw.hex(),
                                 telemetry=report.selected.inline))
        rows.append(dict(kind=tag, baseline=outcomes[0], inline=outcomes[1]))
    unsafe = []
    for payload in ('import os', 'while True: pass', 'return open("secret")', 'return [0]*1000000000'):
        state = InlineTools(3)
        raw = ('<py>'+payload+'</py>').encode()
        unsafe.append(state.trigger(raw, 100) == b'<out>ERROR</out>' and state.calls == state.errors == 1)
    return dict(seed=seed, rows=rows, baseline_correct=sum(r['baseline']['correct'] for r in rows),
                inline_tools_correct=sum(r['inline']['correct'] for r in rows), unsafe_rejected=all(unsafe),
                clean_preserved=rows[-1]['baseline']['raw']==rows[-1]['inline']['raw'])


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);out=p.parse_args().out.resolve()
    sha=git('rev-parse','HEAD').decode().strip()
    if git('status','--porcelain') or git('merge-base',BASE,'HEAD').decode().strip()!=BASE or out.exists() or out.is_relative_to(ROOT):
        p.error('run the clean frozen commit with fresh external output')
    binding=dict(source_commit=sha,source_tree=git('rev-parse','HEAD^{tree}').decode().strip(),prereg_sha256=digest(ROOT/PREREG))
    atomic(out.with_suffix('.intent.json'),binding)
    torch.set_num_threads(1)
    snapshot=cli.default_model().snapshot(snapshot_quant='int8')
    rows=[seed_run(snapshot,seed) for seed in range(6401,6406)]
    engine=VerifiedByteSearch(snapshot,always_wake=True,no_episodic=True,inline_tools=True)
    maximum=0.
    for seed in range(100):
        lead=random.Random(seed).randbytes(4)
        a=engine.forecast_trace(b'probe',lead+b'A')[:5];b=engine.forecast_trace(b'probe',lead+b'B')[:5]
        maximum=max(maximum,(a-b).abs().max().item())
    restored=cli.NexusExpanseUnified.restore(snapshot)
    _,checks=cli.snapshot_checks(restored)
    wins=sum(r['inline_tools_correct']>r['baseline_correct'] and r['unsafe_rejected'] and r['clean_preserved'] for r in rows)
    result=dict(schema='nexus-phase52-inline-tools-dev-v1',**binding,seeds=rows,wins=wins,
                gate='PASS' if wins>=4 and maximum==0. and checks['exact_state'] else 'FAIL',
                prefix_max_diff=maximum,int8=checks,donor_forward_calls=0,
                scope='Scripted byte-emitter integration fixture. No learned-model accuracy claim.')
    atomic(out,result);print(json.dumps(result))
if __name__=='__main__':main()
