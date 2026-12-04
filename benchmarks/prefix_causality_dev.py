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

@torch.inference_mode()
def run_boundary(lower_swa_window=0, lower_swa_sinks=None, sequence_length=None):
    """Check all prefix logits and hidden states before and after the rolling byte window fills."""
    torch.set_num_threads(1)
    failures = []
    max_diff = 0.0
    if sequence_length is not None and (type(sequence_length) is not int or sequence_length < 32):
        raise ValueError("boundary probe sequence length must be at least 32")
    length = max(32, 4 * lower_swa_window, sequence_length or 0)
    cuts = tuple(sorted({cut for cut in (1, 4, 5, 6, 8, 15, 20, lower_swa_window - 1,
                                         lower_swa_window, lower_swa_window + 1, 3 * lower_swa_window)
                         if 0 < cut < length}))
    if sequence_length is not None:
        cuts = tuple(sorted(set(cuts) | {length // 4, length // 4 + 1,
                                        length // 2, length // 2 + 1, 3 * length // 4}))
    with torch.random.fork_rng(devices=[]):
        for seed in range(100):
            torch.manual_seed(seed)
            model = NexusExpanseByteCore(
                dim=32, n_layers=2, n_heads=4, ffn_mult=2, max_seq_len=max(16, length // 2),
                enable_skip=False, dropout=0.0, boundary_upper_start=1, boundary_stride_cap=4,
                lower_swa_window=lower_swa_window, lower_swa_sinks=lower_swa_sinks,
            ).eval()
            tokens = torch.randint(0, 256, (1, length))
            tokens[0, [3, 7, 14, 16]] = torch.tensor([32, 10, 61, 59])
            full = model.forward_neural(tokens)[:2]
            diff = max(
                float((a - b[:, :cut]).abs().max())
                for cut in cuts for a, b in zip(model.forward_neural(tokens[:, :cut])[:2], full, strict=True)
            )
            max_diff = max(max_diff, diff)
            if diff != 0.0:
                failures.append(dict(seed=seed, max_diff=diff))
    report = dict(source_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  torch=str(torch.__version__), seeds=100, fails=failures, max_diff=max_diff)
    if sequence_length is not None:
        report.update(sequence_length=length, probe_cuts=cuts, lower_swa_window=lower_swa_window,
                      lower_swa_sinks=model.lower_swa_sinks)
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundary", action="store_true", help="probe boundary-selective compute")
    parser.add_argument("--lower-swa-window", type=int, default=0)
    parser.add_argument("--lower-swa-sinks", type=int, default=None)
    parser.add_argument("--sequence-length", type=int, default=None,
                        help="minimum boundary probe length, at least 32")
    args = parser.parse_args()
    result = run_boundary(args.lower_swa_window, args.lower_swa_sinks, args.sequence_length) if args.boundary else run()
    print(json.dumps(result))
    sys.exit(bool(result["fails"]))
