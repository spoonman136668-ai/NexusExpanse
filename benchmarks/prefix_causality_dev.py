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
def run_boundary(lower_dim=0, lower_heads=0):
    """Check all prefix logits and hidden states before and after the rolling byte window fills."""
    torch.set_num_threads(1)
    failures = []
    max_diff = 0.0
    cuts = (1, 4, 5, 6, 8, 15, 20)
    with torch.random.fork_rng(devices=[]):
        for seed in range(100):
            torch.manual_seed(seed)
            model = NexusExpanseByteCore(
                dim=32, n_layers=2, n_heads=4, ffn_mult=2, max_seq_len=16,
                enable_skip=False, dropout=0.0, boundary_upper_start=1, boundary_stride_cap=4,
                lower_dim=lower_dim, lower_heads=lower_heads,
            ).eval()
            tokens = torch.randint(0, 256, (1, 32))
            tokens[0, [3, 7, 14, 16]] = torch.tensor([32, 10, 61, 59])
            full = model.forward_neural(tokens)[:2]
            diff = max(
                float((a - b[:, :cut]).abs().max())
                for cut in cuts for a, b in zip(model.forward_neural(tokens[:, :cut])[:2], full, strict=True)
            )
            max_diff = max(max_diff, diff)
            if diff != 0.0:
                failures.append(dict(seed=seed, max_diff=diff))
    return dict(source_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                torch=str(torch.__version__), seeds=100, fails=failures, max_diff=max_diff)


@torch.inference_mode()
def run_snapshots(snapshots):
    from nexus_expanse.unified import NexusExpanseUnified

    torch.set_num_threads(1)
    models = [NexusExpanseUnified.restore(raw).backbone for raw in snapshots]
    if not models:
        raise ValueError("supply at least one snapshot")
    maximum, failures = 0.0, []
    for seed in range(100):
        model = models[seed % len(models)]
        limit = min(32, model.max_seq_len)
        tokens = torch.randint(0, 256, (1, limit), generator=torch.Generator().manual_seed(seed))
        full = model.forward_neural(tokens)[0]
        diff = max(float((model.forward_neural(tokens[:, :cut])[0] - full[:, :cut]).abs().max())
                   for cut in {1, limit // 2, limit - 1})
        maximum = max(maximum, diff)
        if diff:
            failures.append(dict(seed=seed, max_diff=diff))
    return dict(seeds=100, max_diff=maximum, fails=failures)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--boundary", action="store_true", help="probe boundary-selective compute")
    parser.add_argument("--lower-dim", type=int, default=0)
    parser.add_argument("--lower-heads", type=int, default=0)
    args = parser.parse_args()
    if (args.lower_dim or args.lower_heads) and not args.boundary:
        parser.error("lower geometry requires --boundary")
    result = run_boundary(args.lower_dim, args.lower_heads) if args.boundary else run()
    print(json.dumps(result))
    sys.exit(bool(result["fails"]))
