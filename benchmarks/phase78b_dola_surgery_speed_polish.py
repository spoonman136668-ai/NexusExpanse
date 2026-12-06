"""Matched Phase 78 CPU comparison for target optimization and cached readout."""

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch

from benchmarks.phase71_narrow_byte_stem_gate import batches
from benchmarks.phase75_nullspace_surgery_gate import build_base, scores, replay
from benchmarks.phase75_surgery_fixture import sources, sha
from benchmarks.phase78_memit_and_dola_gate import FACTS, fact_snapshot, probe, LATENCY_PROMPT, LATENCY_SUFFIX
from benchmarks.prefix_causality_dev import run, run_snapshots
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.weight_surgery import edit_snapshots, parse_edits

ROOT=Path(__file__).resolve().parents[1]
BASE="d4c30f14caf169bcfbb83dfb1255908fa710d285"
SEEDS=tuple(range(9001,9006))


def git(path,*args):
    return subprocess.check_output(["git",*args],cwd=path,text=True).strip()


@torch.inference_mode()
def timed(raw,tap,cached=None,seed=0):
    options=dict(dola_layer=tap,fast_kv_cache=True)
    if cached is not None:
        options["cache_dola"]=cached
    engine=NexusExpanseUnified.restore(raw,**options)
    for _ in range(2):
        probe(engine,LATENCY_PROMPT)
        for byte in LATENCY_SUFFIX:
            engine.stream.append(byte)
    trials=[]
    for _ in range(8):
        probe(engine,LATENCY_PROMPT)
        start=time.perf_counter_ns()
        for byte in LATENCY_SUFFIX:
            engine.stream.append(byte)
        trials.append(time.perf_counter_ns()-start)
    return trials


def worker(input_path,output):
    raw=input_path.read_bytes()
    _,data,anchor,heldout,_=sources()
    module=sys.modules[edit_snapshots.__module__]
    original=module._hidden_targets
    target_times=[]
    def timed_targets(*args,**kwargs):
        start=time.perf_counter()
        try:
            return original(*args,**kwargs)
        finally:
            target_times.append(time.perf_counter()-start)
    module._hidden_targets=timed_targets
    try:
        edited,report=edit_snapshots(raw,parse_edits(data),anchor,edit_layers=(4,5),device="cpu")["protected"]
    finally:
        module._hidden_targets=original
    report["target_optimization_seconds"]=sum(target_times)
    path=output.with_suffix(".int8")
    path.write_bytes(edited)
    output.write_text(json.dumps(dict(source_sha=git(Path(module.__file__).resolve().parents[1],"rev-parse","HEAD"),surgery=report,
                                     upper_decode_ns=timed(raw,4),plain_decode_ns=timed(raw,-1),
                                     scores=scores(edited,heldout),replay=replay(path)),indent=2)+"\n")


@torch.inference_mode()
def caching(raw):
    results=[]
    for fast in (False,True):
        for tap in (3,4):
            left=NexusExpanseUnified.restore(raw,dola_layer=tap,fast_kv_cache=fast)
            right=NexusExpanseUnified.restore(raw,dola_layer=tap,fast_kv_cache=fast,cache_dola=False)
            differences=[]
            for byte in b"alphabetical sequence then more words?\n"+bytes(range(110))+b"\xff\x00":
                a,b=left.stream.append(byte),right.stream.append(byte)
                assert torch.equal(a,b)
                finite=torch.isfinite(a)&torch.isfinite(b)
                differences.append(float((a[finite]-b[finite]).abs().max()))
            results.append(dict(fast=fast,tap=tap,max_logit_diff=max(differences),exact=True))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--worker",type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.worker:
        worker(args.worker,args.out)
        return
    if git(ROOT,"status","--porcelain") or git(args.parent,"status","--porcelain"):
        raise ValueError("use frozen clean source")
    assert git(args.parent,"rev-parse","HEAD")==BASE
    args.out.mkdir()
    fit,_,_,heldout,manifest=sources()
    rows=[]
    artifacts=[]
    with forbid_donor_forward() as guard:
        for seed in SEEDS:
            raw=build_base(seed,"cut4_narrow",batches(seed,fit))
            path=args.out/f"{seed}-base.int8"
            path.write_bytes(raw)
            arms=("before","after") if seed%2 else ("after","before")
            measurements={}
            for arm in arms:
                receipt=args.out/f"{seed}-{arm}.json"
                if arm=="before":
                    # Execute this frozen worker against the original import root.
                    code=("import runpy,sys;sys.path.insert(0,"+repr(str(args.parent.resolve()))+
                          ");runpy.run_path("+repr(str(Path(__file__).resolve()))+",run_name='__main__')")
                    command=[sys.executable,"-c",code,"--worker",str(path.resolve()),"--out",str(receipt.resolve())]
                    cwd=args.parent
                else:
                    command=[sys.executable,"-m","benchmarks.phase78b_dola_surgery_speed_polish",
                             "--worker",str(path.resolve()),"--out",str(receipt.resolve())]
                    cwd=ROOT
                subprocess.run(command,cwd=cwd,check=True)
                measurements[arm]=json.loads(receipt.read_text())
            # Alternate pairs and include a disabled contrast arm for overhead reporting.
            traces={"baseline":[],"uncached":[],"cached":[]}
            for trial in range(4):
                order=("baseline","uncached","cached") if (trial+seed)%2 else ("cached","uncached","baseline")
                for name in order:
                    traces[name].extend(timed(raw,-1 if name=="baseline" else 4,
                                              None if name=="baseline" else name=="cached"))
            factual=0
            for prompt,wanted in FACTS:
                fixture=NexusExpanseUnified.restore(fact_snapshot(seed),dola_layer=3)
                factual+=int(probe(fixture,prompt).argmax())==wanted
            before,after=measurements["before"],measurements["after"]
            times={key:sum(value) for key,value in traces.items()}
            drift_before=before["scores"]["anchor"]["aggregate"]-scores(raw,heldout)["anchor"]["aggregate"]
            drift_after=after["scores"]["anchor"]["aggregate"]-scores(raw,heldout)["anchor"]["aggregate"]
            row=dict(seed=seed,measurements=measurements,surgery_compute_ratio=after["surgery"]["edit_compute_seconds"]/before["surgery"]["edit_compute_seconds"],
                     direct_bpb_change=after["scores"]["direct"]["bpb"]-before["scores"]["direct"]["bpb"],
                     direct_exact_before=before["scores"]["direct"]["exact_rate"],direct_exact_after=after["scores"]["direct"]["exact_rate"],
                     protected_anchor_drift_before=drift_before,protected_anchor_drift_after=drift_after,
                     factual_correct=factual,cache_parity=caching(raw),decode_times_ns=traces,
                     cached_to_uncached_ratio=times["cached"]/times["uncached"],
                     cached_dola_to_disabled_ratio=times["cached"]/times["baseline"],
                     uncached_dola_to_disabled_ratio=times["uncached"]/times["baseline"])
            rows.append(row)
            artifacts.append((args.out/f"{seed}-after.int8").read_bytes())
            (args.out/f"seed-{seed}.json").write_text(json.dumps(row,indent=2)+"\n")
            print(json.dumps(dict(seed=seed,compute_ratio=row["surgery_compute_ratio"],cache_ratio=row["cached_to_uncached_ratio"])),flush=True)
        prefix=dict(legacy=run(),edited=run_snapshots(artifacts),
                    lower_dola=run_snapshots(artifacts,dola_layer=3),upper_dola=run_snapshots(artifacts,dola_layer=4))
    result=dict(source_sha=git(ROOT,"rev-parse","HEAD"),base_sha=BASE,fixtures=manifest,rows=rows,
                prefix=prefix,donor_forward_calls=guard.donor_forward_calls)
    (args.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
