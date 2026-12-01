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


def run(*, fast_weight_layers=0, fast_weight_dim=32):
    torch.set_num_threads(1)
    fails=[]
    max_diff = 0.0
    for seed in range(100):
        torch.manual_seed(seed)
        m = NexusExpanseByteCore(**CONFIG, ffn_kind="monarch", enable_skip=not fast_weight_layers,
                                fast_weight_layers=fast_weight_layers, fast_weight_dim=fast_weight_dim)
        if fast_weight_layers:
            x = torch.randint(0, 256, (1, 48))
            cut = 37
            with torch.no_grad():
                for memory in m.fast_weight_memory:
                    memory.output_gate.fill_(1)
        else:
            x = torch.tensor(list(TRAIN[:32]))[None]
            cut = 13
            m.calibrate_gates([(x[:, :-1], x[:, 1:])])
        m.eval()
        with torch.inference_mode():
            a, b = m.forward_neural(x)[0][:, :cut], m.forward_neural(x[:, :cut])[0]
        diff = float((a - b).abs().max())
        max_diff = max(max_diff, diff)
        if (diff != 0.0 if fast_weight_layers else not torch.allclose(a, b, atol=1e-5)):
            fails.append({'seed':seed,'max_diff':diff})
    return {'source_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'torch':str(torch.__version__),'seeds':100,'fails':fails,'max_diff':max_diff}

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-weight-layers", type=int, choices=range(3), default=0)
    parser.add_argument("--fast-weight-dim", type=int, choices=range(1, 65), default=32)
    args = parser.parse_args()
    result = run(fast_weight_layers=args.fast_weight_layers, fast_weight_dim=args.fast_weight_dim)
    print(json.dumps(result))
    sys.exit(bool(result['fails']))
