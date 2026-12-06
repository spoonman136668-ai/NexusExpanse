"""Deterministic development check for existing gated-backbone prefix instability."""
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from benchmarks.ablation_dev import CONFIG, TRAIN
from nexus_expanse.core import NexusExpanseByteCore


def run():
    torch.set_num_threads(1)
    fails=[]
    max_diff = 0.0
    for seed in range(100):
        torch.manual_seed(seed)
        m=NexusExpanseByteCore(**CONFIG,ffn_kind='monarch',enable_skip=True)
        x=torch.tensor(list(TRAIN[:32]))[None]
        m.calibrate_gates([(x[:,:-1],x[:,1:])]); m.eval()
        with torch.inference_mode():
            a=m.forward_neural(x)[0]; b=m.forward_neural(x[:,:13])[0]
        diff = float((a[:,:13]-b).abs().max())
        max_diff = max(max_diff, diff)
        if not torch.allclose(a[:,:13],b,atol=1e-5):
            fails.append({'seed':seed,'max_diff':diff})
    return {'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'torch':str(torch.__version__),'seeds':100,'fails':fails,'max_diff':max_diff}

def run_snapshot_probes(directory, seeds, templates=None):
    """Check each runtime on 100 exact comparisons, including high and NUL bytes."""
    from nexus_expanse.unified import NexusExpanseUnified

    if templates is None:
        templates = {"flag_off": "seed-{seed}-dense.fp32", "folded_int8": "seed-{seed}.int8"}
    models = {arm: [NexusExpanseUnified.restore(
        (directory / pattern.format(seed=seed)).read_bytes()).backbone for seed in seeds]
        for arm, pattern in templates.items()}
    results = {}
    with torch.inference_mode():
        for arm, backbones in models.items():
            fails = []
            for probe in range(100):
                model = backbones[probe % len(backbones)]
                rng = torch.Generator().manual_seed(16700 + probe)
                x = torch.randint(0, 256, (1, model.max_seq_len), generator=rng)
                prefix = 1 + ((probe * 7) % (model.max_seq_len - 1))
                a = model.forward_neural(x)[0][:, :prefix]
                b = model.forward_neural(x[:, :prefix])[0]
                if not torch.equal(a, b):
                    fails.append(dict(probe=probe, max_diff=(a - b).abs().max().item()))
            results[arm] = dict(probes=100, exact=100 - len(fails), fails=fails,
                                max_diff=max((row["max_diff"] for row in fails), default=0.0))
    return results


if __name__=='__main__':
    result=run()
    print(json.dumps(result))
    sys.exit(bool(result['fails']))
