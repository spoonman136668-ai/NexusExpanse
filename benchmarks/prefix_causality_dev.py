"""Deterministic development check for existing gated-backbone prefix instability."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from benchmarks.ablation_dev import CONFIG, TRAIN
from nexus_expanse.core import NexusExpanseByteCore


def run(*, patch_size=1):
    torch.set_num_threads(1)
    fails=[]
    max_diff = 0.0
    for seed in range(100):
        torch.manual_seed(seed)
        m=NexusExpanseByteCore(**CONFIG,ffn_kind='monarch',enable_skip=patch_size == 1, patch_size=patch_size)
        x=torch.tensor(list(TRAIN[:32]))[None]
        if patch_size == 1:
            m.calibrate_gates([(x[:,:-1],x[:,1:])])
        else:
            x = torch.randint(256, (1, 37))
        m.eval()
        with torch.inference_mode():
            a = m.forward_neural(x)[0]
            if patch_size == 1:
                b = m.forward_neural(x[:, :13])[0]
                diff = float((a[:, :13] - b).abs().max())
                failed = not torch.allclose(a[:, :13], b, atol=1e-5)
            else:
                cuts = (1, patch_size - 1, patch_size, patch_size + 1, 31, 32, 33, 36)
                diff = max(float((a[:, :cut] - m.forward_neural(x[:, :cut])[0]).abs().max()) for cut in cuts)
                failed = diff != 0.0
        max_diff = max(max_diff, diff)
        if failed:
            fails.append({'seed':seed,'max_diff':diff})
    return {'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'torch':str(torch.__version__),'seeds':100,'fails':fails,'max_diff':max_diff}

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch-size", type=int, default=1)
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result))
    sys.exit(bool(result['fails']))
