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


def run(*, recur_layers=0, recur_steps=1):
    torch.set_num_threads(1)
    fails=[]
    max_diff = 0.0
    for seed in range(100):
        torch.manual_seed(seed)
        m=NexusExpanseByteCore(**CONFIG, ffn_kind='monarch', enable_skip=True,
                              recur_layers=recur_layers, recur_steps=recur_steps)
        x=torch.tensor(list(TRAIN[:32]))[None]
        if m.recur_layers:
            x = torch.randint(256, (1, 32))
            for layer in m.layers:
                layer.ffn.tau_eval.fill_(-torch.inf)
        else:
            m.calibrate_gates([(x[:,:-1],x[:,1:])])
        m.eval()
        with torch.inference_mode():
            a=m.forward_neural(x)[0]; b=m.forward_neural(x[:,:13])[0]
        diff = float((a[:,:13]-b).abs().max())
        max_diff = max(max_diff, diff)
        if (diff != 0.0 if m.recur_layers else not torch.allclose(a[:,:13],b,atol=1e-5)):
            fails.append({'seed':seed,'max_diff':diff})
    return {'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'torch':str(torch.__version__),'seeds':100,'fails':fails,'max_diff':max_diff}

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recur-layers", type=int, default=0)
    parser.add_argument("--recur-steps", type=int, default=1)
    result = run(**vars(parser.parse_args()))
    print(json.dumps(result))
    sys.exit(bool(result['fails']))
