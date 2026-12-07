"""Nexus Expanse raw-byte developer CLI."""
import argparse
from collections import deque
from contextlib import nullcontext
import hashlib
from io import BytesIO
import itertools
import json
import math
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks import gate17_gpu_scaling_harness as scaling
from benchmarks.dev_artifacts import atomic_bytes, digest
from benchmarks.gate_custody import EpochRun
from nexus_expanse.byte_decode import engram_forecast, nucleus_byte
from nexus_expanse.expr_verifier import EXPRESSIONS, MAX_LENGTH, run_pipeline, verify as verify_expression
from nexus_expanse.jepa import state_hash
from nexus_expanse.livebench_eval import VERIFIERS, builtin_dev_suite, evaluate_budgets, load_tasks_jsonl
from nexus_expanse.patching import CompactBigram
from nexus_expanse.snapshot_io import read_snapshot, snapshot_checks
from nexus_expanse.specialist_bank import ROUTE_MODES, RoutedSearch, load_bank as load_specialist_bank, pack_bank
from nexus_expanse.snapshot_quant import SNAPSHOT_QUANTS
from nexus_expanse.self_distill import builtin_train_suite, harvest_verified_traces, load_harvest_tasks, write_harvest
from nexus_expanse.ssd_engram import SSDEngramStore
from nexus_expanse.structured_verifiers import strict_json
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.verifier_agent import VerifierGatedNexusAgent
from nexus_expanse.checkpoint_transport import CONFIG as SKILL_CONFIG, CorrectedLinear, ImportedSkill, METHODS as SKILL_METHODS, load_skill
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.multi_skill_router import MultiSkillBank, load_bank
from nexus_expanse.cache_assimilation import assimilate
from nexus_expanse.shard_stream_assimilation import STUDENT_DIMS, STUDENT_LAYERS, assimilate_zero_exec
from nexus_expanse.weight_editing import (
    SCHEMA as STANDALONE_SKILL_SCHEMA, SKILL_SNAPSHOT_LIMIT, apply_surgical_edit, exact_skill_receipt,
    inspect_fault_direction, restore_skill, restore_skill_payload, verify_skill,
)
from nexus_expanse.verified_search import (
    MAX_CASE_BYTES, MAX_OUTPUT, VerifiedByteSearch, grade_process, make_verifier, ungraded_candidate,
)

VERSION = "2.3.0-dev"
TRAIN_OPTIONS = ("device", "dtype", "epoch_limit", "seed", "dim", "context",
                 "epochs", "steps_per_epoch", "batch_per_domain", "eval_blocks", "layers", "lr", "lr_schedule",
                 "n_heads", "grad_accum", "wsd_warmup_frac", "wsd_decay_frac", "min_lr_ratio", "ema_decay", "vicreg_weight", "vicreg_var_weight", "vicreg_cov_weight")
EXPRESSION_LIBRARY = dict(zip(b"amdrvX", EXPRESSIONS, strict=True))
MAX_STREAM_CHUNK = 4096
MAX_REPEAT_WINDOW = 512


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def parsed_hex(text, limit):
    data = bytes.fromhex(text)
    if not 1 <= len(data) <= limit:
        raise ValueError(f"expected between 1 and {limit} raw bytes")
    return data


def default_model():
    geometry = scaling.Geometry(42, 32, 32, 1, 1, 1, 1)
    model = scaling.model_for(geometry, "causal_attention_monarch", torch.device("cpu"))
    counts = CompactBigram.from_dense(np.zeros((256, 256), dtype="<u4"))
    return NexusExpanseUnified(model, counts)


def verify_command(args):
    if args.snapshot_sha256 is not None and not args.snapshot:
        raise ValueError("--snapshot-sha256 requires --snapshot")
    if args.snapshot_quant is not None and not args.save_snapshot:
        raise ValueError("--snapshot-quant requires --save-snapshot")
    with forbid_donor_forward() as guard:
        if args.snapshot:
            raw = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
            saved = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
            if saved.get("schema") == STANDALONE_SKILL_SCHEMA:
                if len(raw) > SKILL_SNAPSHOT_LIMIT:
                    raise ValueError("standalone skill exceeds the snapshot size limit")
                skill = restore_skill_payload(saved)
                mode = saved.get("snapshot_quant", "fp32")
                del saved
                output_mode = args.snapshot_quant or mode
                snapshot, checks = verify_skill(skill, snapshot_quant=output_mode)
                if not exact_skill_receipt(checks):
                    raise ValueError("standalone skill failed exact qualification")
                if output_mode == mode:
                    snapshot = raw
                if args.save_snapshot:
                    atomic_bytes(args.save_snapshot, snapshot)
                emit(dict(command="verify", status="PASS", snapshot_kind="standalone_skill",
                          snapshot_quant=output_mode, snapshot_bytes=len(snapshot),
                          snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
                          donor_forward_calls=guard.donor_forward_calls, **checks))
                return
            model = NexusExpanseUnified._restore_payload(saved, len(raw))
            del saved
        else:
            raw = None
            model = default_model()
        snapshot, report = snapshot_checks(model, snapshot_quant=args.snapshot_quant)
        if raw is not None and report["snapshot_quant"] == model.snapshot_quant:
            snapshot = raw
    if args.save_snapshot:
        atomic_bytes(args.save_snapshot, snapshot)
    emit(dict(command="verify", status="PASS", snapshot_bytes=len(snapshot),
              snapshot_sha256=hashlib.sha256(snapshot).hexdigest(), donor_forward_calls=guard.donor_forward_calls,
              **report))


def raw_chunks(args):
    if args.input_hex is not None:
        for line in args.input_hex:
            yield parsed_hex(line, MAX_STREAM_CHUNK)
        return
    while line := sys.stdin.readline(8194):
        if len(line) >= 8194:
            raise ValueError("hex input line too long")
        if line.strip():
            yield parsed_hex(line, MAX_STREAM_CHUNK)


def parse_repetition_penalty(text):
    penalty = float(text)
    if not math.isfinite(penalty) or penalty < 1.0:
        raise argparse.ArgumentTypeError("repetition penalty must be finite and at least 1.0")
    return penalty


def repetition_adjusted_logs(probabilities, recent, penalty):
    logs = probabilities.log()
    if recent:
        indices = sorted(set(recent))
        repeated = logs[indices]
        logs[indices] = repeated * penalty
        if torch.isneginf(logs.max()):
            # All positive-mass bytes were penalized and multiplication
            # overflowed. A common shift preserves their relative scores.
            logs[indices] = (repeated - repeated.max()) * penalty
    return logs


def continuation(model, forecast, length, *, adapt=False, temperature=0.0, top_p=1.0, seed=42,
                 repetition_penalty=1.0, repeat_window=64, prompt=b"", forecast_filter=None, monitor=None, hidden_tap=None):
    if not math.isfinite(repetition_penalty) or repetition_penalty < 1.0:
        raise ValueError("repetition penalty must be finite and at least 1.0")
    if type(repeat_window) is not int or not 1 <= repeat_window <= MAX_REPEAT_WINDOW:
        raise ValueError("repeat window must be between 1 and 512 bytes")
    recent = deque(prompt[-repeat_window:], maxlen=repeat_window) if repetition_penalty > 1.0 else None
    generator = torch.Generator().manual_seed(seed) if temperature else None
    output = bytearray()
    for _ in range(length):
        forecast_probs = forecast.mixed
        if forecast_filter is not None:
            forecast_probs = forecast_filter(forecast_probs, output)
        if generator is None:
            scores = (forecast_probs if recent is None else
                      repetition_adjusted_logs(forecast_probs, recent, repetition_penalty))
            byte = int(scores.argmax())
        else:
            logs = (forecast_probs.log() if recent is None else
                    repetition_adjusted_logs(forecast_probs, recent, repetition_penalty))
            byte = nucleus_byte(logs, temperature, top_p, generator)
        if monitor is not None:
            monitor.observe(byte, forecast_probs, hidden_tap.current())
        output.append(byte)
        if recent is not None:
            recent.append(byte)
        forecast = model.step(byte, adapt=adapt)
    return bytes(output)


def stream_command(args):
    data = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
    snapshot_checks(NexusExpanseUnified.restore(data))
    model = NexusExpanseUnified.restore(data)
    observed = 0
    for chunk in raw_chunks(args):
        for byte in chunk:
            forecast = model.step(byte, adapt=not args.no_adapt)
        observed += len(chunk)
        indices = torch.argsort(forecast.mixed, descending=True, stable=True)[:5]
        predicted = [dict(byte=int(b), probability=float(forecast.mixed[b])) for b in indices]
        speculative = b""
        if args.continuation:
            shadow = NexusExpanseUnified.restore(model.snapshot())
            speculative = continuation(shadow, forecast, args.continuation)
        emit(dict(command="stream", observed_hex=chunk.hex(), next=predicted,
                  continuation_hex=speculative.hex(), arbitration_updates=model.arbitrator.updates))
    if not observed:
        raise ValueError("provide at least one observed hex byte")
    if args.save_snapshot:
        snapshot, report = snapshot_checks(model)
        atomic_bytes(args.save_snapshot, snapshot)
        emit(dict(command="stream", saved_snapshot=str(args.save_snapshot),
                  snapshot_sha256=hashlib.sha256(snapshot).hexdigest(), **report))


def build_engram_command(args):
    report = SSDEngramStore.build(args.input, args.out, min_order=args.min_order,
                                  max_order=args.max_order, min_support=args.min_support)
    emit(dict(command="build-engram", **report, donor_forward_calls=0))


def parse_engram_alpha(text):
    value = float(text)
    if not math.isfinite(value) or not 0 <= value <= 0.9:
        raise argparse.ArgumentTypeError("engram alpha must be finite and in [0.0, 0.9]")
    return value


def open_engram(args):
    if args.engram_index_sha256 is not None and args.engram_index is None:
        raise ValueError("--engram-index-sha256 requires --engram-index")
    if args.engram_index is None:
        return nullcontext()
    return SSDEngramStore(args.engram_index, expected_sha256=args.engram_index_sha256)


def add_engram_arguments(parser):
    parser.add_argument("--engram-index", type=Path, help="read-only byte suffix index")
    parser.add_argument("--engram-index-sha256", help="verify the index against a pinned digest")
    parser.add_argument("--engram-alpha", type=parse_engram_alpha, default=0.35)


def decode_monitor_options(args, raw):
    if not args.self_monitor:
        if args.monitor is not None or args.monitor_sha256 is not None:
            raise ValueError("monitor artifacts require --self-monitor")
        return None, None
    if args.monitor is None:
        if args.monitor_sha256 is not None:
            raise ValueError("--monitor-sha256 requires --monitor")
        return None, None
    from nexus_expanse.monitor_probe import load_monitor

    return load_monitor(args.monitor, hashlib.sha256(raw).hexdigest(), expected_sha=args.monitor_sha256)


def add_monitor_arguments(parser):
    parser.add_argument("--self-monitor", action="store_true", help="report causal anomalies without changing decoding")
    parser.add_argument("--monitor", type=Path, help="load a calibrated .monitor.pt error probe")
    parser.add_argument("--monitor-sha256")


def selected_bank(args):
    if args.specialist_bank is None:
        if args.route_mode is not None:
            raise ValueError("--route-mode requires --specialist-bank")
        return None
    if getattr(args, "snapshot_sha256", None) is not None:
        raise ValueError("--snapshot-sha256 requires --snapshot")
    return load_specialist_bank(args.specialist_bank)


def pack_specialist_bank_command(args):
    report = pack_bank(args.out, args.specialist, default=args.default_specialist)
    emit(dict(command="pack-specialist-bank", status="PASS", **report))


def generate_command(args):
    if (not math.isfinite(args.temperature) or args.temperature < 0
            or not math.isfinite(args.top_p) or not 0 < args.top_p <= 1):
        raise ValueError("temperature must be finite and nonnegative and top-p must be in (0, 1]")
    if args.prompt_text is not None:
        prompt = args.prompt_text.encode("utf-8")
        if not 1 <= len(prompt) <= MAX_STREAM_CHUNK:
            raise ValueError(f"expected between 1 and {MAX_STREAM_CHUNK} prompt bytes")
    else:
        prompt = parsed_hex(args.prompt_hex, MAX_STREAM_CHUNK)
    if args.best_of_n != 1 and not args.value_critic:
        raise ValueError('--best-of-n requires --value-critic')
    if args.value_critic != (args.critic is not None):
        raise ValueError('--value-critic requires --critic, and vice versa')
    bank = selected_bank(args)
    if args.route_domain is not None and (bank is None or args.route_mode != "explicit"):
        raise ValueError("--route-domain requires --specialist-bank and --route-mode explicit")
    with open_engram(args) as engram, forbid_donor_forward() as guard:
        hits = 0
        forecast_filter = None
        if engram is not None:
            tail = prompt[-engram.max_order:]

            def forecast_filter(probabilities, output):
                nonlocal hits
                observed = tail + bytes(output[-engram.max_order:])
                mixed, gain = engram_forecast(probabilities, observed, engram, args.engram_alpha)
                hits += int(gain > 0)
                return mixed

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        device = scaling.device_for(args.device, "fp32")
        routing = {}
        if bank is None:
            data = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
        else:
            mode = args.route_mode or "prompt_bpb"
            labels = () if args.route_domain is None else (args.route_domain,)
            route = bank.route(prompt, mode=mode, labels=labels, device=device,
                               always_wake=args.always_wake, no_episodic=args.no_episodic)
            data = bank.snapshot(route)
            routing = dict(specialist_bank_sha256=bank.sha256, route_mode=mode, routing=route.report())
        model = NexusExpanseUnified.restore(data, fast_decode=True, decode_device=device)
        model.no_episodic = args.no_episodic
        if args.always_wake:
            model.reader.minimum_probability = 2.0
        artifact, monitor_sha = decode_monitor_options(args, data)
        monitor, scope, options = None, nullcontext(), {}
        if args.self_monitor:
            from nexus_expanse.self_monitor import DecodeMonitor, HiddenTap

            monitor, tap = DecodeMonitor(artifact), HiddenTap()
            scope = tap.attach(model)
            options = dict(monitor=monitor, hidden_tap=tap)
        with scope:
            start = time.perf_counter()
            forecast = model.prefill(prompt, adapt=args.adapt)
            prefill_elapsed = time.perf_counter() - start
            start = time.perf_counter()
            advanced = {}
            if args.sandbox_verify or args.value_critic:
                if args.self_monitor:
                    raise ValueError('advanced selection requires a separate monitor run')
                generated, advanced = advanced_byte_decode(data, prompt, args, forecast_filter)
            else:
                generated = continuation(model, forecast, args.max_bytes, adapt=args.adapt,
                                     temperature=args.temperature, top_p=args.top_p, seed=args.seed, prompt=prompt,
                                     repetition_penalty=args.repetition_penalty, repeat_window=args.repeat_window,
                                     forecast_filter=forecast_filter, **options)
            elapsed = time.perf_counter() - start
        engram_report = ({} if engram is None else dict(engram_hits=hits, engram_hit_rate=hits / len(generated),
                                                       engram_index_sha256=engram.index_sha256))
        monitor_report = {} if monitor is None else dict(self_monitor=monitor.report(), monitor_sha256=monitor_sha)
        emit(dict(
            command="generate", prompt_bytes=len(prompt), generated_bytes=len(generated),
            generated_hex=generated.hex(), generated_text=generated.decode("utf-8", errors="replace"),
            device=device.type, prefill_ms=prefill_elapsed * 1000,
            ms_per_byte=elapsed * 1000 / len(generated), snapshot_sha256=hashlib.sha256(data).hexdigest(),
            repetition_penalty=args.repetition_penalty, repeat_window=args.repeat_window,
            always_wake=bool(args.always_wake), no_episodic=bool(args.no_episodic),
            donor_forward_calls=guard.donor_forward_calls,
            **engram_report, **monitor_report, **routing, **advanced,
        ))


def advanced_byte_decode(data, prompt, args, forecast_filter=None):
    from nexus_expanse.safe_python_sandbox import VerificationLoopController
    from nexus_expanse.value_critic import load_critic, best_of_n_select
    from nexus_expanse.concept_sae import collect_residuals
    from nexus_expanse.diagnostic_archive import backbone_of, context_of

    critic = load_critic(args.critic, hashlib.sha256(data).hexdigest()) if args.value_critic else None
    candidates, hidden, checks = [], [], []

    def sample(context, seed):
        session = NexusExpanseUnified.restore(data, fast_decode=True, decode_device=scaling.device_for(args.device, 'fp32'))
        session.no_episodic = args.no_episodic
        if args.always_wake:
            session.reader.minimum_probability = 2.0
        forecast = session.prefill(context, adapt=args.adapt)
        output = continuation(session, forecast, args.max_bytes, adapt=args.adapt, temperature=args.temperature,
                              top_p=args.top_p, seed=seed, prompt=context,
                              repetition_penalty=args.repetition_penalty, repeat_window=args.repeat_window,
                              forecast_filter=forecast_filter)
        return output

    for index in range(args.best_of_n if critic is not None else 1):
        candidate = sample(prompt, args.seed + index)
        if args.sandbox_verify:
            controller = VerificationLoopController(max_rounds=args.sandbox_max_rounds)
            candidate, history = controller.run(candidate, lambda feedback: sample((prompt + feedback)[-4096:], args.seed + index))
            checks.append([dict(passed=r.passed, output_hex=r.output.hex(), reason=r.reason) for r in history])
        candidates.append(candidate)
        if critic is not None:
            session = NexusExpanseUnified.restore(data, fast_decode=True)
            layer = len(backbone_of(session).layers) - 1
            window = context_of(session)
            hidden.append(collect_residuals(session, (prompt + candidate)[-window:], (layer,), window)[layer][-1].float())
    selected, index, scores = (candidates[0], 0, None) if critic is None else best_of_n_select(critic, torch.stack(hidden), candidates)
    return selected, dict(sandbox_verifications=checks, selected_candidate=index,
                         critic_scores=None if scores is None else scores.tolist(), added_kv_bytes=0)


def train_value_critic_command(args):
    from nexus_expanse.value_critic import train_critic_only
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot
    data = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)

    def rows(path):
        raw = path.read_bytes()
        if len(raw) > 4_000_000:
            raise ValueError('trace file exceeds byte limit')
        result = []
        for line in raw.splitlines():
            row = strict_json(line)
            if row.get('domain') not in ('prose', 'code', 'instruction', 'math', 'safety'):
                raise ValueError('critic traces require a known domain')
            trace = bytes.fromhex(row['trace_hex'])
            trace.decode('utf-8', errors='strict')
            result.append((trace, row['passed'], row['domain']))
        return result

    training, calibration = rows(args.traces), rows(args.calibration_traces)
    # Exact 32-byte eval firewall before feature extraction or optimization.
    excluded = set()
    for path in args.exclude_file:
        raw = path.read_bytes()
        excluded.update(raw[i:i+32] for i in range(max(1, len(raw)-31)))
    if any(excluded.intersection(raw[i:i+32] for i in range(max(1, len(raw)-31)))
           for raw, _, _ in training + calibration):
        raise ValueError('critic trace overlaps excluded evaluation bytes')
    if args.out.exists() or args.out.resolve() in {p.resolve() for p in (args.snapshot, args.traces, args.calibration_traces, *args.exclude_file)}:
        raise ValueError('critic output must be a fresh artifact')
    model = restore_diagnostic_snapshot(data)
    artifact, report = train_critic_only(model, data, training, calibration, steps=args.steps, seed=args.seed)
    atomic_bytes(args.out, artifact)
    emit(dict(command='train-critic', status='PASS', critic_sha256=hashlib.sha256(artifact).hexdigest(), **report))


def read_verifier_json(value):
    if value is None:
        return None
    if value.lstrip().startswith(("[", "{")):
        raw = value.encode("utf-8")
    else:
        with Path(value).open("rb") as source:
            raw = source.read(MAX_CASE_BYTES + 1)
    if len(raw) > MAX_CASE_BYTES:
        raise ValueError("verifier JSON exceeds its size limit")
    try:
        return strict_json(raw)
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ValueError("invalid verifier JSON") from exc


def replay_context(args, *sources, grading_sha=None):
    log, policy = getattr(args, "replay_log", None), getattr(args, "search_policy", None)
    allow_synthetic = getattr(args, "allow_synthetic_policy", False)
    if log is None and policy is None:
        if allow_synthetic:
            raise ValueError("--allow-synthetic-policy requires --search-policy")
        return None
    from nexus_expanse.dream_replay import ReplayContext
    if log is not None:
        for source in (*sources, policy):
            if source is None:
                continue
            source = Path(source)
            if (source.resolve() == log.resolve()
                    or (source.exists() and log.exists() and source.samefile(log))):
                raise ValueError("replay log must not overwrite an input or another output")
    source_sha = scaling.git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
    if scaling.git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("replay requires a clean tracked source")
    return ReplayContext(source_sha=source_sha, log=log, policy=policy,
                         grading_sha=grading_sha, allow_synthetic=allow_synthetic)


def dream_replay_command(args):
    from nexus_expanse.dream_replay import canonical, optimize, read_log

    source_sha = scaling.git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
    if scaling.git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("dream-replay requires a clean tracked source")
    rows, digest = read_log(args.replay_log)
    policy = optimize(rows, replay_sha256=digest, optimizer_source_sha=source_sha, seed=args.seed,
                      objective=args.objective, max_accuracy_drop=args.max_accuracy_drop)
    atomic_bytes(args.out_policy, canonical(policy) + b"\n")
    emit(policy)


def add_replay_arguments(parser, *, record=False):
    parser.add_argument("--search-policy", type=Path, help="apply a SHA-bound offline replay policy")
    parser.add_argument("--allow-synthetic-policy", action="store_true", help="explicit DEV fixture-only policy use")
    if record:
        parser.add_argument("--replay-log", type=Path, help="append baseline candidate features and grades")


def add_process_repair_arguments(parser):
    parser.add_argument("--process-repair", action="store_true", help="repair arithmetic steps before process voting")
    parser.add_argument("--max-repairs", type=int, default=2, help="maximum repairs per candidate (default: 2)")


def process_repair_options(args):
    if not getattr(args, "process_repair", False):
        return {}
    if args.max_repairs < 0:
        raise ValueError("--max-repairs must be nonnegative")
    return dict(process_repair=True, max_repairs=args.max_repairs)


def add_code_repair_arguments(parser):
    parser.add_argument("--code-repair", action="store_true", help="use prompt-only Python execution feedback")
    parser.add_argument("--max-code-repairs", type=int, choices=range(5), default=2)


def code_repair_options(args):
    return (dict(code_repair=True, max_code_repairs=args.max_code_repairs)
            if getattr(args, "code_repair", False) else {})


def add_kv_decode_arguments(parser):
    parser.add_argument("--fast-kv-cache", action="store_true", help="use unified per-lane KV and SDPA")
    parser.add_argument("--kv-evict-stride", type=int, default=1, help="bytes evicted at each full window")
    parser.add_argument("--fast-bf16-decode", action="store_true", help="keep active decode weights in BF16")


def add_inline_arguments(parser):
    parser.add_argument("--inline-tools", action="store_true")
    parser.add_argument("--max-inline-tools", type=int, default=3)
    add_data_firewall_argument(parser)


def add_data_firewall_argument(parser):
    parser.add_argument("--data-firewall", action="store_true", help="isolate untrusted data from tool control")


def add_abstention_arguments(parser):
    parser.add_argument("--abstain-max-bpb", type=float)
    parser.add_argument("--abstain-min-consensus", type=float)


def abstention_thresholds(args):
    if args.abstain_max_bpb is None and args.abstain_min_consensus is None:
        return None
    from nexus_expanse.abstention import Thresholds

    return Thresholds(args.abstain_max_bpb, args.abstain_min_consensus)


def add_entropy_branching_arguments(parser):
    parser.add_argument("--entropy-branching", action="store_true", help="share a greedy prefix before forking")
    parser.add_argument("--branch-entropy-threshold", type=float, default=1.0, help="fork at this entropy in bits")
    parser.add_argument("--branch-boundary-only", action=argparse.BooleanOptionalAction, default=True,
                        help="fork only after an observed boundary")


def kv_decode_options(args):
    options = dict(fast_kv_cache=getattr(args, "fast_kv_cache", False),
                   kv_evict_stride=getattr(args, "kv_evict_stride", 1),
                   fast_bf16_decode=getattr(args, "fast_bf16_decode", False))
    options = options if options["fast_kv_cache"] or options["kv_evict_stride"] != 1 or options["fast_bf16_decode"] else {}
    if getattr(args, "inline_tools", False):
        options.update(inline_tools=True, max_inline_tools=args.max_inline_tools)
        if getattr(args, "data_firewall", False):
            options["data_firewall"] = True
    if getattr(args, "entropy_branching", False):
        options.update(entropy_branching=True, branch_entropy_threshold=args.branch_entropy_threshold,
                       branch_boundary_only=args.branch_boundary_only)
    return options


def search_verified_command(args):
    prompt = args.prompt_text.encode("utf-8")
    thresholds = abstention_thresholds(args)
    repair = process_repair_options(args)
    process = args.process_verify or bool(repair)
    if process and args.verifier != "arithmetic":
        raise ValueError("--process-verify requires the arithmetic verifier for search-verified")
    if args.verifier == "arithmetic" and args.tests_json is not None:
        raise ValueError("arithmetic does not take test cases")
    code_options = code_repair_options(args)
    decode_options = kv_decode_options(args)
    tests = spec = None
    if code_options:
        from nexus_expanse.code_repair import PublicPython
        if args.verifier != "python_fn" or args.spec_json is not None:
            raise ValueError("--code-repair requires the python_fn verifier without a structured spec")
        public = PublicPython(prompt, args.allow_think)
        public.signature
        verifier = public.bind_hidden(lambda: read_verifier_json(args.tests_json))
    else:
        tests, spec = read_verifier_json(args.tests_json), read_verifier_json(args.spec_json)
        verifier = make_verifier(args.verifier, prompt, tests, spec=spec, allow_think=args.allow_think)
    stop = (args.stop_text.encode("utf-8") if args.stop_text is not None else
            b"\n" if args.verifier == "arithmetic" else b"\n\n")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    data = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT)
    start = time.perf_counter()
    artifact, monitor_sha = decode_monitor_options(args, data)
    grading_sha = None
    references = ()
    if getattr(args, "replay_log", None) is not None:
        from nexus_expanse.dream_replay import canonical, sha

        grading_sha = (sha(prompt) if code_options else
                       sha(canonical(dict(verifier=args.verifier, tests=tests, spec=spec))))
        references = tuple(Path(value) for value in (args.tests_json, args.spec_json)
                           if value is not None and not value.lstrip().startswith(("[", "{")))
    replay = replay_context(args, args.snapshot, getattr(args, "engram_index", None), args.monitor,
                            *references, grading_sha=grading_sha)
    if replay is not None and args.monitor is not None:
        raise ValueError("replay does not yet support a calibrated monitor artifact")
    options = {}
    if args.self_monitor:
        from nexus_expanse.self_monitor import DecodeMonitor

        options["monitor_factory"] = lambda: DecodeMonitor(artifact)
    with open_engram(args) as engram:
        engine = VerifiedByteSearch(data, expected_sha256=args.snapshot_sha256, device=device,
                                    always_wake=args.always_wake, no_episodic=args.no_episodic,
                                    engram=engram, engram_alpha=args.engram_alpha, adapt=args.adapt,
                                    **options, **decode_options)
        allow_think = args.allow_think or process
        if replay is None and code_options:
            from nexus_expanse.code_repair import run

            result = run(engine, prompt, verifier, candidates=args.candidates, max_bytes=args.max_bytes,
                         seed=args.seed, stop_bytes=stop, temperature=args.temperature, top_p=args.top_p,
                         allow_think=allow_think, max_code_repairs=code_options["max_code_repairs"])
        elif replay is None:
            result = engine.run(prompt, ungraded_candidate if process and not repair else verifier,
                                candidates=args.candidates, max_bytes=args.max_bytes, temperature=args.temperature,
                                top_p=args.top_p, seed=args.seed, stop_bytes=stop, allow_think=allow_think, **repair)
            if process and not repair:
                result = grade_process(result, verifier, stop)
        else:
            result = replay.run(engine, prompt, verifier, candidates=args.candidates,
                                max_bytes=args.max_bytes, temperature=args.temperature, top_p=args.top_p,
                                seed=args.seed, stop_bytes=stop, allow_think=allow_think,
                                process=process, math_task=args.verifier == "arithmetic",
                                verifier_kind=args.verifier, **repair, **code_options)
        selected = result.selected
        report = dict(command="search-verified", verified=selected.verification.passed,
                      candidates_tried=len(result.candidates), verified_count=sum(c.verification.passed for c in result.candidates),
                      selected_text=selected.raw.decode("utf-8", errors="replace"), selected_hex=selected.raw.hex(),
                      selected_logprob=selected.logprob, passed_tests=selected.verification.passed_tests,
                      total_tests=selected.verification.total_tests, error=selected.verification.error,
                      snapshot_sha256=engine.snapshot_sha256, device=device.type, always_wake=args.always_wake,
                      no_episodic=bool(args.no_episodic), adapt=bool(args.adapt), allow_think=allow_think,
                      donor_forward_calls=result.donor_forward_calls, wall_ms=(time.perf_counter() - start) * 1000)
        if result.branching is not None:
            report["branching"] = result.branching
        if result.process is not None and "staged" in result.process:
            report["staged_replay"] = result.process["staged"]
        if engram is not None:
            report["engram_index_sha256"] = engram.index_sha256
        if args.inline_tools:
            report.update(selected.inline or {})
            if args.data_firewall:
                from nexus_expanse.data_firewall import candidate_events

                report["firewall_events"] = candidate_events(result.candidates)
        if thresholds is not None:
            from functools import partial
            from nexus_expanse.abstention import REFUSAL, assess, canonical_answer, reference_blind_pool

            pool = reference_blind_pool(engine, prompt, replay, result, candidates=args.candidates,
                                        max_bytes=args.max_bytes, temperature=args.temperature, top_p=args.top_p,
                                        seed=args.seed, stop_bytes=stop, allow_think=allow_think)
            report.update(assess(engine, prompt, pool, thresholds,
                                 partial(canonical_answer, math_task=args.verifier == "arithmetic",
                                         allow_think=allow_think, code=args.verifier.startswith("python"),
                                         numeric=args.verifier == "arithmetic")))
            if report["abstained"]:
                report.update(verified=False, selected_text=REFUSAL.decode("ascii"), selected_hex=REFUSAL.hex(),
                              selected_logprob=None, passed_tests=0, error=report["abstention_reason"])
                report.pop("staged_replay", None)
                if result.branching is not None:
                    report.update(decode_options)
                emit(report)
                return
        if args.self_monitor:
            report.update(monitor_sha256=monitor_sha, self_monitor=selected.monitor,
                          candidate_monitors=[candidate.monitor for candidate in result.candidates])
        if code_options:
            report["code_repair"] = result.process
        if process:
            report["process_verification"] = result.process
        if replay is not None and replay.config is not None:
            report["search_policy_sha256"] = replay.policy_sha
        report.update(decode_options)
        emit(report)

def eval_livebench_command(args):
    started = time.perf_counter()
    suite = (builtin_dev_suite(allow_think=args.allow_think) if args.builtin_dev_suite
             else load_tasks_jsonl(args.tasks_jsonl, allow_think=args.allow_think))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    bank = selected_bank(args)
    replay = replay_context(args)
    with open_engram(args) as engram:
        options = dict(device=device, always_wake=args.always_wake, no_episodic=args.no_episodic,
                       engram=engram, engram_alpha=args.engram_alpha, adapt=args.adapt)
        engine, router = None, None
        if bank is None:
            data = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT)
            engine = VerifiedByteSearch(data, expected_sha256=args.snapshot_sha256, **options)
        else:
            router = RoutedSearch(bank, args.route_mode or "prompt_bpb", **options)
        boards, _ = evaluate_budgets(engine, suite, (args.candidates,), seed=args.seed, max_bytes=args.max_bytes,
                                     temperature=args.temperature, top_p=args.top_p, allow_think=args.allow_think,
                                     router=router, process_verify=args.process_verify,
                                     **({} if replay is None else {"replay": replay}))
        report = boards[args.candidates]
        if replay is not None:
            report["search_policy_sha256"] = replay.policy_sha
            report["candidates"] = replay.config["K"]
        if args.process_verify:
            report["process_verify"] = True
        if engram is not None:
            report["engram_index_sha256"] = engram.index_sha256
        emit(dict(command="eval-livebench", scope="local_objective", device=device.type,
                  source="builtin_dev_suite" if args.builtin_dev_suite else "tasks_jsonl",
                  no_episodic=bool(args.no_episodic), adapt=bool(args.adapt), allow_think=args.allow_think,
                  wall_seconds=time.perf_counter() - started, **report))


def _agent_engine(snapshot, device, args):
    options = {}
    if args.self_monitor:
        from nexus_expanse.self_monitor import DecodeMonitor
        options["monitor_factory"] = DecodeMonitor
    return VerifiedByteSearch(snapshot, device=device, always_wake=args.always_wake,
                              no_episodic=args.no_episodic, **options, **kv_decode_options(args))


def agent_run_command(args):
    from nexus_expanse.bounded_agent import ScriptedPolicy, SearchPolicy, run_agent, script_rows

    if not args.workdir.is_dir() or args.workdir.is_symlink():
        raise ValueError("--workdir must be an existing ordinary directory")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    snapshot = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
    engine = _agent_engine(snapshot, device, args)
    thresholds = abstention_thresholds(args)
    context = {}
    if args.epistemic_store is not None:
        from nexus_expanse.epistemic_memory import EpistemicStore, render_epistemic_context

        rows = EpistemicStore(args.epistemic_store).query(task=args.task)
        context["epistemic_context"] = render_epistemic_context(rows, max_bytes=1024)
        if args.data_firewall:
            from nexus_expanse.data_firewall import observation_events

            context["epistemic_events"] = observation_events(rows, "epistemic_store")
    with forbid_donor_forward() as guard:
        if args.script_jsonl is None:
            source = {"policy": "model"}
            policy = SearchPolicy(engine, candidates=args.candidates, seed=args.seed, abstention=thresholds,
                                  data_firewall=args.data_firewall)
        else:
            NexusExpanseUnified.restore(snapshot)
            actions, sha = script_rows(args.script_jsonl)
            source = {"policy": "scripted", "script_sha256": sha}
            policy = ScriptedPolicy(actions, confidence_engine=engine, abstention=thresholds)
        report = run_agent(args.task, args.workdir, policy, max_steps=args.max_steps,
                           tool_timeout=args.tool_timeout, self_monitor=args.self_monitor,
                           data_firewall=args.data_firewall, **context)
        report["donor_forward_calls"] = guard.donor_forward_calls
    emit(dict(command="agent-run", snapshot_sha256=engine.snapshot_sha256, device=device.type,
              candidates=args.candidates, max_steps=args.max_steps, seed=args.seed, self_monitor=args.self_monitor,
              **source, **report))


def epistemic_ingest_command(args):
    from nexus_expanse.epistemic_memory import EpistemicStore, read_claims_jsonl

    claims = read_claims_jsonl(args.claims_jsonl)
    added = EpistemicStore(args.store).ingest(claims)
    emit(dict(command="epistemic-ingest", added=added, duplicates=len(claims) - added))


def harbor_bridge_command(args):
    from contextlib import contextmanager, nullcontext

    from nexus_expanse.bounded_agent import SearchPolicy
    from nexus_expanse.harbor_bridge import DOMAINS, serve
    from nexus_expanse.self_monitor import DecodeMonitor

    bank = selected_bank(args)
    if args.receipt_jsonl is not None:
        inputs = [args.snapshot] if bank is None else [args.specialist_bank, *(m.path for m in bank.members.values())]
        for path in inputs:
            if (path.resolve() == args.receipt_jsonl.resolve()
                    or (args.receipt_jsonl.exists() and path.samefile(args.receipt_jsonl))):
                raise ValueError("receipt path must differ from the snapshot and specialist bank inputs")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    thresholds = abstention_thresholds(args)
    monitor = DecodeMonitor if args.self_monitor else None
    decode_options = kv_decode_options(args)
    options = dict(device=device, always_wake=args.always_wake, no_episodic=args.no_episodic,
                   **decode_options)
    settings = dict(options, device=device.type, seed=args.seed, candidates=args.candidates,
                    abstain_max_bpb=args.abstain_max_bpb, abstain_min_consensus=args.abstain_min_consensus)
    engine, router = None, None
    if bank is None:
        snapshot = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
        engine = VerifiedByteSearch(snapshot, monitor_factory=monitor, **options)
    else:
        router = RoutedSearch(bank, args.route_mode or "prompt_bpb", **options)

    @contextmanager
    def session(task):
        labels = (task.suite, DOMAINS[task.suite])
        route = (nullcontext((engine, None)) if router is None
                 else router.session(task.instruction.encode("utf-8"), labels, monitor_factory=monitor))
        with route as (active, routing):
            identity = dict(snapshot_sha256=active.snapshot_sha256)
            if routing is not None:
                identity.update(routing=routing, **router.source())
            policy = SearchPolicy(active, candidates=args.candidates, seed=args.seed, abstention=thresholds,
                                  data_firewall=args.data_firewall, action_validator=task.validate)
            yield policy, identity

    serve(sys.stdin.buffer, sys.stdout.buffer, session, suite=args.suite, harness_mode=args.harness_mode,
          git_commit_sha=scaling.git("rev-parse", "HEAD").decode("ascii").strip(),
          git_dirty=bool(scaling.git("status", "--porcelain", "--untracked-files=no")), max_steps=args.max_steps,
          data_firewall=args.data_firewall, self_monitor=args.self_monitor, receipt_path=args.receipt_jsonl,
          decode_settings=settings)


def epistemic_query_command(args):
    from nexus_expanse.epistemic_memory import EpistemicStore, render_epistemic_context

    rows = EpistemicStore(args.store).query(entity=args.entity, attribute=args.attribute)
    if not args.data_firewall:
        emit(dict(command="epistemic-query", claims=rows,
                  context=render_epistemic_context(rows, args.max_bytes).decode("utf-8")))
        return
    from nexus_expanse.data_firewall import frame, observation_events

    remaining = args.max_bytes - len(frame(b""))
    if not 0 <= remaining or args.max_bytes > 4096:
        raise ValueError("data firewall context budget must fit a data frame and be at most 4096 bytes")
    content = render_epistemic_context(rows, remaining)
    while len(rendered := frame(content)) > args.max_bytes:
        content = render_epistemic_context(rows, len(content) - 1)
    emit(dict(command="epistemic-query", claim_count=len(rows), context=rendered.decode("utf-8"),
              firewall_events=observation_events(rows, "epistemic_store")))


def add_agent_monitor_arguments(parser):
    parser.add_argument("--self-monitor", action="store_true", help="stop an agent run on repeated calls or decode collapse")
    parser.add_argument("--tool-timeout", type=float, default=2.0, help="hard per-tool timeout in seconds")


def eval_perplexity_command(args):
    from nexus_expanse import perplexity
    from nexus_expanse.corpus_firewall import exclusion_receipt, load_exclusions

    bank = selected_bank(args)
    sources = [args.snapshot, args.specialist_bank, args.pack_jsonl, *args.exclude_jsonl]
    if bank is not None:
        sources.extend(member.path for member in bank.members.values())
    if args.ledger_jsonl is not None:
        ledger = args.ledger_jsonl
        if any(path is not None and (path.resolve() == ledger.resolve() or
               (path.exists() and ledger.exists() and path.samefile(ledger))) for path in sources):
            raise ValueError("perplexity ledger must differ from every input")
    git_sha = scaling.git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
    git_dirty = bool(scaling.git("status", "--porcelain", "--untracked-files=no"))
    blocked, exclusion_sources = load_exclusions(args.exclude_jsonl)
    rows, checksum = perplexity.load_pack(args.pack_jsonl, blocked=blocked)
    device = scaling.device_for(args.device, "fp32")
    snapshot = None if bank is not None else read_snapshot(
        args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
    started = time.perf_counter()
    scores = perplexity.evaluate(rows, snapshot=snapshot, bank=bank, route_mode=args.route_mode or "prompt_bpb",
                                device=device, always_wake=args.always_wake, no_episodic=args.no_episodic)
    if scores["donor_forward_calls"]:
        raise ValueError("perplexity forbids donor forwards")
    report = dict(command="eval-perplexity", schema=perplexity.SCHEMA, pack_sha256=checksum,
                  git_commit_sha=git_sha, git_dirty=git_dirty, source="builtin" if args.pack_jsonl is None else "jsonl",
                  device=device.type, always_wake=args.always_wake, no_episodic=args.no_episodic,
                  wall_seconds=time.perf_counter() - started, **scores)
    exclusion = exclusion_receipt(exclusion_sources)
    if exclusion is not None:
        report.update(exclusion=exclusion, shared_32_byte_windows=0)
    if args.ledger_jsonl is not None:
        with args.ledger_jsonl.open("ab") as ledger:
            ledger.write((json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n").encode())
    emit(report)


def eval_ladder_command(args):
    from nexus_expanse import eval_ladder

    started = time.perf_counter()
    thresholds = abstention_thresholds(args)
    bank = selected_bank(args)
    if args.ledger_jsonl is not None:
        bank_sources = () if bank is None else (args.specialist_bank, *(m.path for m in bank.members.values()))
        for source in (args.tasks_jsonl, args.snapshot, args.agent_script_jsonl, *bank_sources):
            if source is None:
                continue
            if (source.resolve() == args.ledger_jsonl.resolve()
                    or (args.ledger_jsonl.exists() and source.exists() and source.samefile(args.ledger_jsonl))):
                if bank is not None:
                    raise ValueError("ledger path must differ from its task pack, script, bank and snapshots")
                raise ValueError("ledger path must differ from the task pack, snapshot and script")
    code_options = code_repair_options(args)
    if getattr(args, "data_analytics_proxy", False):
        from nexus_expanse.analytics_proxy import rows

        data = rows()
        tasks_sha256 = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        pack = eval_ladder.pack_from_rows(data, allow_think=args.allow_think, code_repair=bool(code_options))
    else:
        tasks_sha256 = digest(args.tasks_jsonl)
        pack = eval_ladder.load_pack(args.tasks_jsonl, allow_think=args.allow_think,
                                     **({"code_repair": True} if code_options else {}))
        if digest(args.tasks_jsonl) != tasks_sha256:
            raise ValueError("task pack changed while loading")
    try:
        git_sha = scaling.git("rev-parse", "--verify", "HEAD").decode("ascii").strip()
        git_dirty = bool(scaling.git("status", "--porcelain", "--untracked-files=no"))
    except subprocess.CalledProcessError as exc:
        raise ValueError("eval-ladder requires Git source provenance") from exc
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    decode_options = kv_decode_options(args)
    options = dict(device=device, always_wake=args.always_wake, no_episodic=args.no_episodic, **decode_options)
    engine, router = None, None
    if bank is None:
        snapshot = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT)
        engine = VerifiedByteSearch(snapshot, **options)
    else:
        router = RoutedSearch(bank, args.route_mode or "prompt_bpb", **options)
    agent_fields, agent_options = {}, {}
    if pack.agent_tasks:
        agent_fields = {"agent_policy": "model", "agent_self_monitor": args.self_monitor}
        agent_options.update(agent_monitor=args.self_monitor, tool_timeout=args.tool_timeout)
        if args.self_monitor and bank is None:
            agent_options["agent_engine"] = _agent_engine(snapshot, device, args)
    if args.agent_script_jsonl is not None:
        from nexus_expanse.agentic_eval import load_agent_scripts

        scripts, script_sha = load_agent_scripts(args.agent_script_jsonl, pack.agent_tasks)
        if not pack.tasks and bank is None:
            with forbid_donor_forward():
                NexusExpanseUnified.restore(snapshot)
        agent_options["agent_scripts"] = scripts
        agent_fields.update(agent_policy="scripted", agent_script_sha256=script_sha)
    bank_sources = () if bank is None else (args.specialist_bank, *(m.path for m in bank.members.values()))
    replay = replay_context(args, args.tasks_jsonl, args.snapshot, args.agent_script_jsonl,
                            args.ledger_jsonl, *bank_sources, grading_sha=tasks_sha256)
    if replay is None and (args.replay_temperature, args.replay_top_p) != (0.7, 0.9):
        raise ValueError("replay sampling profiles require --replay-log or --search-policy")
    if replay is not None and pack.agent_tasks:
        raise ValueError("Phase 39 policies are single-turn only; agentic tiers remain isolated")
    scores = eval_ladder.evaluate(engine, pack, candidates=args.candidates, allow_think=args.allow_think,
                                  router=router, process_verify=args.process_verify, **agent_options,
                                  abstention=thresholds, data_firewall=args.data_firewall,
                                  **process_repair_options(args), **code_options,
                                  **({} if replay is None else dict(replay=replay,
                                      temperature=args.replay_temperature, top_p=args.replay_top_p)))
    wall = time.perf_counter() - started
    summary = dict(command="eval-ladder", schema=eval_ladder.SCHEMA, git_commit_sha=git_sha,
                   git_dirty=git_dirty, tasks_sha256=tasks_sha256, device=device.type, seed=eval_ladder.SEED,
                   candidates=args.candidates, always_wake=args.always_wake, no_episodic=args.no_episodic,
                   allow_think=args.allow_think, wall_seconds=wall, bytes_per_second=scores["decoded_bytes"] / wall,
                   **agent_fields, **{key: value for key, value in scores.items() if key not in ("tasks", "unsupported")})
    if bank is not None:
        summary["routing"] = [dict(suite=task["suite"], id=task["id"], **task["routing"])
                              for task in scores["tasks"] if "routing" in task]
    if args.process_verify or getattr(args, "process_repair", False):
        summary["process_verify"] = True
    if replay is not None and replay.config is not None:
        summary.update(search_policy_sha256=replay.policy_sha, candidates=replay.config["K"])
    summary.update(decode_options)
    if args.ledger_jsonl is not None:
        row = (json.dumps(summary, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with args.ledger_jsonl.open("ab") as ledger:
            ledger.write(row)
    emit(dict(**summary, tasks=scores["tasks"], unsupported=scores["unsupported"]))


def fit_sae_command(args):
    from nexus_expanse import concept_sae as concepts
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot

    with forbid_donor_forward() as guard:
        snapshot = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
        model = restore_diagnostic_snapshot(snapshot)
        corpus = read_diagnostic_corpus(args.corpus, concepts.MAX_CORPUS)
        sae = concepts.fit_sae(model, snapshot, corpus, layer=args.layer, window=args.window,
                               features=args.features, top_k=args.top_k, steps=args.steps, seed=args.seed)
        data = concepts.pack_sae(sae)
        atomic_bytes(args.out, data)
    emit(dict(command="fit-sae", artifact=str(args.out), artifact_sha256=concepts.sha256(data),
              donor_forward_calls=guard.donor_forward_calls,
              **{key: sae[key] for key in ("snapshot_sha256", "corpus_sha256", "layer", "window",
                                          "fit_rows", "features", "top_k", "steps", "seed")}))


def read_diagnostic_corpus(path, limit):
    with path.open("rb") as source:
        raw = source.read(limit + 1)
    if not 1 <= len(raw) <= limit:
        raise ValueError(f"diagnostic corpus must contain 1..{limit} bytes")
    return raw


def read_concept_artifact(args, model, snapshot_sha):
    from nexus_expanse import concept_sae as concepts

    with args.sae.open("rb") as source:
        raw = source.read(concepts.MAX_SAE_BYTES + 1)
    sae = concepts.load_sae(raw, model, snapshot_sha, expected_sha=args.sae_sha256)
    return sae, concepts.sha256(raw)


def inspect_concepts_command(args):
    from nexus_expanse import concept_sae as concepts
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot

    with forbid_donor_forward() as guard:
        raw = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
        snapshot_sha = concepts.sha256(raw)
        model = restore_diagnostic_snapshot(raw)
        sae, artifact_sha = read_concept_artifact(args, model, snapshot_sha)
        corpus = read_diagnostic_corpus(args.corpus, concepts.MAX_CORPUS)
        report = concepts.inspect_sae(model, sae, corpus, top_spans=args.top_spans, span_bytes=args.span_bytes)
    emit(dict(command="inspect-concepts", snapshot_sha256=snapshot_sha, artifact_sha256=artifact_sha,
              fit_corpus_sha256=sae["corpus_sha256"], donor_forward_calls=guard.donor_forward_calls, **report))


def trace_decision_command(args):
    from nexus_expanse.concept_sae import sha256
    from nexus_expanse.decision_trace import trace_decision
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot

    raw = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
    snapshot_sha = sha256(raw)
    if args.sae is None:
        if args.sae_sha256 is not None:
            raise ValueError("--sae-sha256 requires --sae")
        sae, artifact_sha = None, None
    else:
        with forbid_donor_forward():
            sae, artifact_sha = read_concept_artifact(args, restore_diagnostic_snapshot(raw), snapshot_sha)
    prompt = args.prompt.encode("utf-8") if args.prompt is not None else parsed_hex(args.prompt_hex, MAX_STREAM_CHUNK)
    with open_engram(args) as engram:
        report = trace_decision(raw, prompt, sae=sae, engram=engram, engram_alpha=args.engram_alpha,
                                always_wake=args.always_wake, no_episodic=args.no_episodic, control_seed=args.seed)
    emit(dict(command="trace-decision", snapshot_sha256=snapshot_sha, artifact_sha256=artifact_sha,
              prompt_sha256=sha256(prompt), prompt_bytes=len(prompt), always_wake=args.always_wake,
              no_episodic=args.no_episodic, **report))


def diff_snapshots_command(args):
    from nexus_expanse.concept_sae import MAX_CORPUS
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot
    from nexus_expanse.snapshot_drift import diff_snapshots

    evaluation = None if args.eval_file is None else read_diagnostic_corpus(args.eval_file, MAX_CORPUS)
    with forbid_donor_forward() as guard:
        before = read_snapshot(args.before, NexusExpanseUnified.SNAPSHOT_LIMIT)
        after = read_snapshot(args.after, NexusExpanseUnified.SNAPSHOT_LIMIT)
        left = restore_diagnostic_snapshot(before)
        right = left if before == after else restore_diagnostic_snapshot(after)
        report = diff_snapshots(left, right, before, after, evaluation=evaluation, window=args.window)
    emit(dict(command="diff-snapshots", donor_forward_calls=guard.donor_forward_calls, **report))


def repair_feature_command(args):
    from nexus_expanse.checkpoint_transport import ImportedSkill
    from nexus_expanse.concept_sae import MAX_CORPUS, sha256
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot
    from nexus_expanse.feature_repair import DEFAULT_EVAL, DEFAULT_PROMPT, repair_feature, repair_metrics

    with forbid_donor_forward() as guard:
        raw = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
        source_sha = sha256(raw)
        model = restore_diagnostic_snapshot(raw)
        sae, sae_sha = read_concept_artifact(args, model, source_sha)
        prompt = (args.prompt.encode("utf-8") if args.prompt is not None
                  else parsed_hex(args.prompt_hex, MAX_STREAM_CHUNK) if args.prompt_hex is not None else DEFAULT_PROMPT)
        if not 1 <= len(prompt) <= MAX_STREAM_CHUNK:
            raise ValueError("repair prompt must contain 1..4096 bytes")
        holdout = DEFAULT_EVAL if args.eval_file is None else read_diagnostic_corpus(args.eval_file, MAX_CORPUS)
        audit = repair_feature(model, sae, args.feature_id, args.scale)
        previous = repair_metrics(restore_diagnostic_snapshot(raw), sae, args.feature_id, prompt, holdout,
                                  target_byte=args.target_byte)
        if isinstance(model, ImportedSkill):
            archive, receipt = verify_skill(model, snapshot_quant=args.snapshot_quant)
            if not exact_skill_receipt(receipt):
                raise ValueError("repaired standalone skill failed exact verification")
            mode = torch.load(BytesIO(raw), weights_only=True, map_location="cpu").get("snapshot_quant", "fp32")
        else:
            mode = model.snapshot_quant
            # Actual edits are FP32 until the requested export is decoded again.
            if args.scale != 1.0:
                model.snapshot_quant = "fp32"
            archive, receipt = snapshot_checks(model, snapshot_quant=args.snapshot_quant)
        if args.scale == 1.0 and mode == args.snapshot_quant:
            archive = raw
        current = repair_metrics(restore_diagnostic_snapshot(archive), sae, args.feature_id, prompt, holdout,
                                 target_byte=previous["target_byte"])
        atomic_bytes(args.save_snapshot, archive)
    emit(dict(command="repair-feature", status="PASS", source_snapshot_sha256=source_sha,
              snapshot_sha256=sha256(archive), sae_sha256=sae_sha, snapshot_quant=args.snapshot_quant,
              saved_snapshot=str(args.save_snapshot), before=previous, after=current, verification=receipt,
              feature_activation_delta=current["feature_activation"] - previous["feature_activation"],
              target_logit_delta=current["target_logit"] - previous["target_logit"],
              heldout_bpb_delta=current["heldout_bpb"] - previous["heldout_bpb"],
              builtin_prompt=args.prompt is None and args.prompt_hex is None, builtin_eval=args.eval_file is None,
              donor_forward_calls=guard.donor_forward_calls, **audit))


def fit_monitor_command(args):
    from nexus_expanse.concept_sae import sha256
    from nexus_expanse.diagnostic_archive import restore_diagnostic_snapshot
    from nexus_expanse.monitor_probe import fit_monitor, load_traces, pack_monitor, split_traces

    raw = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT, args.snapshot_sha256)
    train, train_sha = load_traces(args.traces_jsonl)
    if args.calibration_jsonl is None:
        train, calibration = split_traces(train, args.seed)
        calibration_sha = None
    else:
        calibration, calibration_sha = load_traces(args.calibration_jsonl)
    evaluation, eval_sha = (None, None) if args.eval_jsonl is None else load_traces(args.eval_jsonl)
    provenance = dict(traces_sha256=train_sha, calibration_sha256=calibration_sha, eval_sha256=eval_sha,
                      split_seed=args.seed, steps=args.steps)
    with forbid_donor_forward() as guard:
        artifact, report = fit_monitor(restore_diagnostic_snapshot(raw), raw, train, calibration, evaluation,
                                       provenance=provenance, steps=args.steps)
        packed = pack_monitor(artifact)
        atomic_bytes(args.out, packed)
    emit(dict(command="fit-monitor", snapshot_sha256=sha256(raw), artifact_sha256=sha256(packed),
              artifact=str(args.out), donor_forward_calls=guard.donor_forward_calls, **provenance, **report))


def harvest_verified_command(args):
    from nexus_expanse.corpus_firewall import exclusion_receipt, load_exclusions
    from nexus_expanse.eval_ladder import LadderPack

    started = time.perf_counter()
    tasks_sha256 = digest(args.tasks_jsonl) if args.tasks_jsonl is not None else None
    code_options = code_repair_options(args)
    decode_options = kv_decode_options(args)
    suite = builtin_train_suite() if args.builtin_train_suite else load_harvest_tasks(
        args.tasks_jsonl, **({"code_repair": True} if code_options else {}))
    repair = process_repair_options(args)
    if getattr(args, "replay_log", None) is not None and tasks_sha256 is None:
        raise ValueError("harvest replay recording requires a JSONL task pack")
    replay = replay_context(args, args.snapshot, args.tasks_jsonl, args.out_bin, args.out_jsonl,
                            args.eval_file, *args.exclude_jsonl, grading_sha=tasks_sha256)
    blocked, exclusions = load_exclusions(args.exclude_jsonl)
    evaluation = args.eval_file.read_bytes() if args.eval_file is not None else None
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = scaling.device_for(args.device, "fp32")
    raw = read_snapshot(args.snapshot, NexusExpanseUnified.SNAPSHOT_LIMIT)
    with open_engram(args) as engram:
        engine = VerifiedByteSearch(raw, expected_sha256=args.snapshot_sha256, device=device,
                                    always_wake=args.always_wake, no_episodic=args.no_episodic,
                                    engram=engram, engram_alpha=args.engram_alpha, adapt=args.adapt, **decode_options)
        harvest = harvest_verified_traces(engine, suite, candidates=args.candidates, max_bytes=args.max_bytes,
                                          temperature=args.temperature, top_p=args.top_p, seed=args.seed, blocked=blocked,
                                          process_verify=getattr(args, "process_verify", False), replay=replay, **repair, **code_options)
        if tasks_sha256 is not None and digest(args.tasks_jsonl) != tasks_sha256:
            raise ValueError("task pack changed during harvesting")
        exclusion = exclusion_receipt(exclusions)
        write_harvest(harvest, args.out_bin, out_jsonl=args.out_jsonl, evaluation=evaluation)
        report = harvest.report()
        if isinstance(suite, LadderPack):
            report["tasks_sha256"] = tasks_sha256
        if engram is not None:
            report["engram_index_sha256"] = engram.index_sha256
        if evaluation is not None:
            report.update(heldout_sha256=hashlib.sha256(evaluation).hexdigest(), shared_32_byte_windows=0)
        if exclusion is not None:
            report.update(exclusion=exclusion, shared_32_byte_windows=0,
                          excluded=sum(item.get("reason") == "excluded" for item in harvest.rejected))
        emit(dict(command="harvest-verified", device=device.type, candidates=args.candidates,
                  no_episodic=bool(args.no_episodic), adapt=bool(args.adapt),
                  wall_seconds=time.perf_counter() - started, **report, **decode_options))


def add_bank_source_arguments(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--snapshot", type=Path)
    source.add_argument("--specialist-bank", type=Path)
    parser.add_argument("--route-mode", choices=ROUTE_MODES, help="specialist routing mode (default: prompt_bpb)")


def add_search_runtime_arguments(parser, *, max_bytes, bank=False):
    if bank:
        add_bank_source_arguments(parser)
    else:
        parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--snapshot-sha256")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    add_engram_arguments(parser)
    parser.add_argument("--always-wake", action="store_true")
    parser.add_argument("--no-episodic", action="store_true", help="bypass episodic memory during decode")
    parser.add_argument("--adapt", action="store_true", help="adapt episodic memory inside each serial candidate")
    parser.add_argument("--candidates", type=int, choices=range(1, 65), default=16, metavar="1..64")
    parser.add_argument("--max-bytes", type=int, choices=range(1, MAX_OUTPUT + 1), default=max_bytes, metavar="1..512")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)


def corpus_paths(directory):
    return scaling.corpus_paths(directory)


def export_trained_snapshot(directory, paths, target, *, snapshot_quant="fp32", focus_domain="all", init_snapshot=None):
    report = json.loads((directory / "gate17.json").read_text())
    identity = report["identity"]
    geometry = scaling.replace(scaling.Geometry(**identity["geometry"]), grad_checkpoint=False)
    architecture = identity.get("snapshot_architecture")
    expected_init = identity.get("init_snapshot_sha256")
    if (digest(init_snapshot) if init_snapshot is not None else None) != expected_init:
        raise ValueError("initial snapshot SHA-256 changed before export")
    if (scaling.git("status", "--porcelain")
            or identity["source_sha"] != scaling.git("rev-parse", "HEAD").decode().strip()
            or identity["tree"] != scaling.git("rev-parse", "HEAD^{tree}").decode().strip()
            or (architecture is None and identity["backbone"] != scaling.selected_backbone(
                use_sdpa=identity.get("use_sdpa", False), skill_backbone=identity.get("skill_backbone", False),
            ))
            or identity["gate15_sha256"] != digest(scaling.GATE15)):
        raise ValueError("training result does not bind the current committed source")
    train, _, manifest = scaling.load_corpora(SimpleNamespace(smoke=False, focus_domain=focus_domain, **paths))
    if identity["corpora"] != manifest or identity.get("focus_domain", "all") != focus_domain:
        raise ValueError("training corpus changed before export")
    spec = EpochRun(directory, "gate17", identity, geometry.epochs, geometry.steps_per_epoch)
    verified = spec.read()
    if any(verified["fresh_evaluation"]["parity"].values()):
        raise ValueError("training checkpoint has no exact parity evidence")
    options = {} if architecture is None else dict(snapshot_architecture=architecture)
    model = scaling.model_for(geometry, identity["backbone"], torch.device("cpu"), **options)
    model.load_state_dict(torch.load(spec.checkpoint, weights_only=True, map_location="cpu"))
    if state_hash(model) != verified["final_hash"]:
        raise ValueError("restored neural weights disagree with the committed training receipt")
    torch.set_num_threads(1)
    with forbid_donor_forward() as guard:
        snapshot, checks = snapshot_checks(scaling.build_unified(model, train, focus_domain=focus_domain),
                                           snapshot_quant=snapshot_quant)
    atomic_bytes(target, snapshot)
    init_receipt = {} if expected_init is None else dict(init_snapshot_sha256=expected_init)
    emit(dict(command="train", saved_snapshot=str(target), neural_state_sha256=verified["final_hash"],
              snapshot_sha256=hashlib.sha256(snapshot).hexdigest(),
              donor_forward_calls=verified.get("donor_forward_calls", 0) + guard.donor_forward_calls,
              **checks, **init_receipt))


def train_command(args):
    if args.snapshot_quant != "fp32" and not args.save_snapshot:
        raise ValueError("--snapshot-quant requires --save-snapshot")
    if args.train_file:
        if not args.eval_file or args.focus_domain != "all":
            raise ValueError("--train-file requires --eval-file and cannot be combined with a focused domain")
        paths = dict(train_file=args.train_file, eval_file=args.eval_file)
    else:
        if args.eval_file:
            raise ValueError("--eval-file requires --train-file")
        paths = corpus_paths(args.corpus_dir)
    for path in paths.values():
        if not path.is_file():
            raise ValueError(f"missing raw corpus file: {path}")
    if args.save_snapshot and args.save_snapshot.exists():
        raise FileExistsError(args.save_snapshot)
    command = ["--directory", str(args.directory)]
    if args.focus_domain != "all":
        command.extend(("--focus-domain", args.focus_domain))
    for name in TRAIN_OPTIONS:
        value = getattr(args, name)
        if value is not None:
            command.extend(("--" + name.replace("_", "-"), str(value)))
    if args.optimizer == "muon":
        command.extend(("--optimizer", args.optimizer, "--muon-lr", str(args.muon_lr),
                        "--muon-momentum", str(args.muon_momentum)))
    for name, path in paths.items():
        command.extend(("--" + name.replace("_", "-"), str(path)))
    if args.boundary_upper_start != -1:
        for name in ("boundary_upper_start", "boundary_mode", "boundary_stride_cap"):
            command.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    for name in ("lower_dim", "lower_heads"):
        if getattr(args, name):
            command.extend(("--" + name.replace("_", "-"), str(getattr(args, name))))
    if args.use_sdpa:
        command.append("--use-sdpa")
    if args.init_skill:
        command.extend(("--init-skill", str(args.init_skill)))
    if args.init_snapshot:
        command.extend(("--init-snapshot", str(args.init_snapshot)))
    if args.skill_backbone:
        command.append("--skill-backbone")
    if args.grad_checkpoint:
        command.append("--grad-checkpoint")
    if args.keep_last_checkpoint:
        command.append("--keep-last-checkpoint")
    if args.until_complete:
        command.append("--until-complete")
    scaling.main(command)
    if args.save_snapshot and (args.directory / "gate17.json").is_file():
        options = {} if args.init_snapshot is None else dict(init_snapshot=args.init_snapshot)
        export_trained_snapshot(args.directory.resolve(), paths, args.save_snapshot,
                                snapshot_quant=args.snapshot_quant, focus_domain=args.focus_domain, **options)


def solve_command(args):
    source = parsed_hex(args.source_hex, MAX_LENGTH)
    goal = parsed_hex(args.target_hex, MAX_LENGTH)
    if len(source) != len(goal) or any(b > 7 for b in source + goal):
        raise ValueError("solve needs equal-length byte strings in the 00–07 alphabet")
    if args.agent_snapshot:
        data = read_snapshot(args.agent_snapshot, VerifierGatedNexusAgent.BUDGET)
        agent = VerifierGatedNexusAgent.restore(data)
        if not agent.gated or not agent.structured:
            raise ValueError("solve needs a gated expression agent snapshot")
        calibration = 0
    else:
        agent = VerifierGatedNexusAgent(structured=True)
        calibration = 0
        for i in range(8):
            row = bytes((i, (i + 1) % 8, (i + 3) % 8))
            for op in EXPRESSION_LIBRARY:
                primitive = bytes((op,))
                target = run_pipeline(row, primitive, EXPRESSION_LIBRARY)[-1]
                agent.observe(verify_expression(row, target, primitive, EXPRESSION_LIBRARY))
                calibration += 1
    programs = [bytes(p) for p in itertools.product(EXPRESSION_LIBRARY, repeat=args.depth)]
    random.Random(42).shuffle(programs)
    attempted = set()
    result = None
    for _ in range(min(args.budget, len(programs))):
        pipeline = agent.propose(source, goal, programs, attempted)
        attempted.add(pipeline)
        result = verify_expression(source, goal, pipeline, EXPRESSION_LIBRARY)
        agent.observe(result)
        if result.passed:
            break
    if args.save_agent_snapshot:
        atomic_bytes(args.save_agent_snapshot, agent.snapshot())
    emit(dict(command="solve", solved=result.passed, calls=len(attempted), calibration_calls=calibration,
              output_hex=result.states[-1].hex(), residual_hex=result.residual.hex(),
              program=[EXPRESSION_LIBRARY[b].decode("ascii") for b in result.program]))
    return 0 if result.passed else 1



def import_skill_command(args):
    with forbid_donor_forward() as guard, torch.inference_mode():
        skill = load_skill(args.donor, args.method, width_factor=args.width_factor).eval()
        probe = torch.arange(24, dtype=torch.long).unsqueeze(0)
        alt = probe.clone()
        alt[:, 12:] = (alt[:, 12:] + 17) % 256
        y1 = skill(probe)
        y2 = skill(alt)
        prefix_diff = float((y1[:, :12] - y2[:, :12]).abs().max().item())
        payload = dict(
            state=skill.state_dict(),
            method=args.method,
            width_factor=args.width_factor,
            width=SKILL_CONFIG["dim"] * args.width_factor,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, args.out)
        reloaded_pkg = torch.load(args.out, weights_only=True, map_location="cpu")
        rebuilt = ImportedSkill(width=reloaded_pkg["width"])
        for layer in rebuilt.core.layers:
            for name in ("fc1", "fc2"):
                base = getattr(layer.ffn, name)
                if args.method != "monarch":
                    setattr(layer.ffn, name, CorrectedLinear(base, torch.zeros(base.out_dim, base.in_dim), args.method))
        rebuilt.load_state_dict(reloaded_pkg["state"])
        y_rt = rebuilt.eval()(probe)
        rt_diff = float((y1 - y_rt).abs().max().item())
        if guard.donor_forward_calls != 0 or prefix_diff != 0.0 or rt_diff != 0.0:
            raise ValueError(f"import-skill verification failed: calls={guard.donor_forward_calls} prefix={prefix_diff} rt={rt_diff}")
        raw_bytes = args.out.read_bytes()
        emit(dict(
            command="import-skill",
            status="PASS",
            method=args.method,
            width_factor=args.width_factor,
            donor_forward_calls=guard.donor_forward_calls,
            prefix_max_abs_diff=prefix_diff,
            round_trip_max_abs_diff=rt_diff,
            skill_bytes=len(raw_bytes),
            skill_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        ))
    return 0


def assimilate_command(args):
    archive, receipt = assimilate(
        args.cache_dir, device=args.device, dtype=args.dtype, steps=args.steps,
        kl_weight=args.kl_weight, seed=args.seed,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(args.out, archive)
    emit(dict(command="assimilate", status="PASS", skill_bytes=len(archive),
              skill_sha256=hashlib.sha256(archive).hexdigest(), **receipt))
    return 0


def assimilate_zero_exec_command(args):
    archive, receipt = assimilate_zero_exec(
        args.donor_dir, hf_repo=args.hf_repo, mock_pt=args.mock_pt, seed=args.seed,
        student_dim=args.student_dim, student_layers=args.student_layers, use_engram=args.use_engram,
        snapshot_quant=args.snapshot_quant,
        evict_shards=args.evict_shards, staging_dir=args.staging_dir,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(args.out, archive)
    emit(dict(command="assimilate-zero-exec", status="PASS", skill_bytes=len(archive),
              skill_sha256=hashlib.sha256(archive).hexdigest(), **receipt))
    return 0


@torch.inference_mode()
def weight_edit_command(args):
    if not math.isfinite(args.alpha):
        raise ValueError("alpha must be finite")
    skill = restore_skill(args.skill)
    skill.core.fixed_eval_geometry = True
    fault = parsed_hex(args.fault_hex, skill.core.max_seq_len)
    retain = parsed_hex(args.retain_hex, skill.core.max_seq_len)
    diagnostics = inspect_fault_direction(
        skill, torch.tensor([list(fault)]), torch.tensor([list(retain)]), args.layer,
    )
    direction = diagnostics["direction_v"]
    working = skill
    if args.op == "subspace_ablate":
        working = apply_surgical_edit(skill, args.layer, "attn.out_proj", args.op, direction, args.alpha)
    archive, receipt = verify_skill(working)
    if not exact_skill_receipt(receipt):
        raise ValueError("weight-edit skill verification failed")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    atomic_bytes(args.out, archive)
    emit(dict(command="weight-edit", status="PASS", op=args.op, layer=args.layer, alpha=args.alpha,
              direction_v=direction.tolist(), layers=diagnostics["layers"],
              skill_bytes=len(archive), skill_sha256=hashlib.sha256(archive).hexdigest(), **receipt))
    return 0


def route_prefix_check(route, raw, original):
    cut = raw.size(1) // 2
    alternate = raw.clone()
    alternate[:, cut:] = (alternate[:, cut:] + 17) % 256
    perturbed = route(alternate, include_next=True)
    shortened = route(raw[:, :cut], include_next=True)
    logp, routing = original[:2]
    size = cut + 1
    difference = max(
        (logp[:, :size] - perturbed[0][:, :size]).abs().max().item(),
        (logp[:, :size] - shortened[0]).abs().max().item(),
    )
    if (difference != 0.0 or not torch.equal(routing[:, :size], perturbed[1][:, :size])
            or not torch.equal(routing[:, :size], shortened[1])):
        raise ValueError(f"route-stream exact prefix check failed: {difference}")
    return difference


def route_stream_command(args):
    data = bytearray()
    offsets = []
    for chunk in raw_chunks(args):
        data.extend(chunk)
        if len(data) > MAX_STREAM_CHUNK:
            raise ValueError(f"route-stream allows up to {MAX_STREAM_CHUNK} bytes per stream")
        offsets.append(len(data))
    if not data:
        raise ValueError("provide at least one observed hex byte")

    with forbid_donor_forward() as guard:
        if args.bank:
            bank = load_bank(args.bank)
        else:
            paths = dict(args.skill_snapshot)
            if len(paths) != len(args.skill_snapshot):
                raise ValueError("snapshot skill names must be unique")
            bank = MultiSkillBank.from_unified_snapshots(paths)
        route = getattr(bank, f"forward_{args.router}")
        raw = torch.tensor(list(data), dtype=torch.long).unsqueeze(0)
        result = route(raw, include_next=True)
        if len(data) == 1:
            probe = torch.arange(24, dtype=torch.long).unsqueeze(0)
            difference = route_prefix_check(route, probe, route(probe, include_next=True))
        else:
            difference = route_prefix_check(route, raw, result)
        logp, routing, *measured = result
        names = bank.skill_names
        if routing.ndim == 3:
            weights = routing[0]
            active = weights.argmax(-1)
        else:
            active = routing[0]
            weights = torch.nn.functional.one_hot(active, len(names)).float()
        calls = measured[0] if measured else len(names) * len(data) / (len(data) + 1)
        report = dict(
            command="route-stream", router=args.router, prefix_max_abs_diff=difference,
            avg_active_skills_per_byte=calls, donor_forward_calls=guard.donor_forward_calls,
            chunks=[
                dict(end_offset=offset, active_skill=names[int(active[offset])],
                     routing_weights=dict(zip(names, weights[offset].tolist(), strict=True)),
                     next_byte=int(logp[0, offset].argmax()))
                for offset in offsets
            ],
        )
    emit(report)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", action="version", version=f"Nexus Expanse {VERSION}")
    sub = p.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train", help="run Gate 17 corpus training with immutable resume")
    source = train.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus-dir", type=Path)
    source.add_argument("--train-file", type=Path)
    train.add_argument("--eval-file", type=Path)
    train.add_argument("--focus-domain", choices=scaling.FOCUS_DOMAINS, default="all")
    train.add_argument("--directory", type=Path, required=True)
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    train.add_argument("--epoch-limit", type=int, choices=range(1, 9), default=1)
    for name in ("seed", "context", "epochs", "steps_per_epoch", "batch_per_domain", "eval_blocks"):
        train.add_argument("--" + name.replace("_", "-"), type=int)
    train.add_argument("--dim", type=int, choices=scaling.TRAIN_DIMS, metavar="{32,64,...,1024}")
    train.add_argument("--layers", type=int, choices=scaling.TRAIN_LAYERS)
    scaling.add_lr_arguments(train)
    scaling.add_optimizer_arguments(train)
    scaling.add_scaling_arguments(train)
    initial = train.add_mutually_exclusive_group()
    initial.add_argument("--init-skill", type=Path, help="start from a verified local standalone byte skill")
    initial.add_argument("--init-snapshot", type=Path, help="initialize neural weights from a verified unified snapshot")
    train.add_argument("--skill-backbone", action="store_true", help="match a warm-start model from scratch")
    train.add_argument("--use-sdpa", action="store_true", help="causal SDPA training up to 4096 bytes")
    train.add_argument("--until-complete", action="store_true")
    train.add_argument("--save-snapshot", type=Path, help="export an exact checked unified snapshot on completion")
    train.add_argument("--snapshot-quant", choices=SNAPSHOT_QUANTS, default="fp32",
                       help="storage precision for the exported neural weights")
    train.set_defaults(handler=train_command)

    stream = sub.add_parser("stream", help="forecast after observing raw hex byte chunks")
    stream.add_argument("--snapshot", type=Path, required=True)
    stream.add_argument("--snapshot-sha256")
    stream.add_argument("--input-hex", action="append", help="repeat for multiple chunks, or send hex lines on stdin")
    stream.add_argument("--continuation", default=0, type=int, choices=range(33), metavar="0..32")
    stream.add_argument("--no-adapt", action="store_true", help="freeze online memory while observing the prompt")
    stream.add_argument("--save-snapshot", type=Path)
    stream.set_defaults(handler=stream_command)

    generate = sub.add_parser("generate", help="generate UTF-8 text and raw bytes from a unified snapshot")
    add_bank_source_arguments(generate)
    generate.add_argument("--route-domain", help="specialist name to match in explicit routing mode")
    generate.add_argument("--snapshot-sha256")
    generate.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cpu")
    prompt = generate.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt-text")
    prompt.add_argument("--prompt-hex")
    generate.add_argument("--max-bytes", type=int, choices=range(1, MAX_STREAM_CHUNK + 1), default=128,
                          metavar="1..4096")
    generate.add_argument("--temperature", type=float, default=0.0)
    generate.add_argument("--top-p", type=float, default=0.9)
    generate.add_argument("--seed", type=int, default=42)
    generate.add_argument("--repetition-penalty", type=parse_repetition_penalty, default=1.0)
    generate.add_argument("--repeat-window", type=int, choices=range(1, MAX_REPEAT_WINDOW + 1), default=64,
                          metavar="1..512")
    generate.add_argument("--always-wake", action="store_true", help="keep every observed byte on the neural path")
    generate.add_argument("--no-episodic", action="store_true", help="bypass episodic memory during decode")
    generate.add_argument("--adapt", action="store_true", help="adapt online memory in the restored session")
    add_engram_arguments(generate)
    add_monitor_arguments(generate)
    generate.add_argument('--sandbox-verify', action='store_true')
    generate.add_argument('--sandbox-max-rounds', type=int, choices=(1, 2, 3), default=3)
    generate.add_argument('--value-critic', action='store_true')
    generate.add_argument('--critic', type=Path)
    generate.add_argument('--best-of-n', type=int, choices=range(1, 65), default=1)
    generate.set_defaults(handler=generate_command)

    critic_train = sub.add_parser('train-critic', help='train a detached value head on labeled byte traces')
    critic_train.add_argument('--train-critic-only', action='store_true', required=True)
    critic_train.add_argument('--snapshot', type=Path, required=True)
    critic_train.add_argument('--snapshot-sha256')
    critic_train.add_argument('--traces', type=Path, required=True)
    critic_train.add_argument('--calibration-traces', type=Path, required=True)
    critic_train.add_argument('--exclude-file', type=Path, action='append', default=[])
    critic_train.add_argument('--out', type=Path, required=True)
    critic_train.add_argument('--steps', type=int, default=100)
    critic_train.add_argument('--seed', type=int, default=0)
    critic_train.set_defaults(handler=train_value_critic_command)

    specialist_bank = sub.add_parser("pack-specialist-bank", help="verify and pin named native snapshots")
    specialist_bank.add_argument("--out", required=True, type=Path)
    specialist_bank.add_argument("--specialist", required=True, action="append", metavar="NAME=PATH")
    specialist_bank.add_argument("--default-specialist", help="member preferred when prompt BPBs tie")
    specialist_bank.set_defaults(handler=pack_specialist_bank_command)

    search = sub.add_parser("search-verified", help="sample byte continuations and verify bounded tasks")
    add_search_runtime_arguments(search, max_bytes=128)
    add_monitor_arguments(search)
    search.add_argument("--allow-think", action="store_true", help="grade the answer after a leading scratchpad")
    search.add_argument("--process-verify", action="store_true", help="select arithmetic answers by scratchpad consistency")
    search.add_argument("--verifier", choices=tuple(VERIFIERS.values()), required=True)
    search.add_argument("--prompt-text", required=True)
    search.add_argument("--tests-json", help="bounded Python test list as JSON or a local file")
    search.add_argument("--spec-json", help="structured verifier specification as JSON or a local file")
    search.add_argument("--stop-text", help="stop after emitting this exact UTF-8 delimiter")
    add_replay_arguments(search, record=True)
    add_process_repair_arguments(search)
    add_code_repair_arguments(search)
    add_kv_decode_arguments(search)
    add_entropy_branching_arguments(search)
    add_inline_arguments(search)
    add_abstention_arguments(search)
    search.set_defaults(handler=search_verified_command)

    livebench = sub.add_parser("eval-livebench", help="score local tasks with deterministic verifiers")
    add_search_runtime_arguments(livebench, max_bytes=MAX_OUTPUT, bank=True)
    livebench.add_argument("--allow-think", action="store_true", help="grade the answer after a leading scratchpad")
    livebench.add_argument("--process-verify", action="store_true", help="select math answers by scratchpad consistency")
    tasks = livebench.add_mutually_exclusive_group(required=True)
    tasks.add_argument("--tasks-jsonl", type=Path, help="local LiveBench-shaped task rows")
    tasks.add_argument("--builtin-dev-suite", action="store_true", help="use the deterministic offline suite")
    add_replay_arguments(livebench)
    livebench.set_defaults(handler=eval_livebench_command)

    fit_sae = sub.add_parser("fit-sae", help="fit a deterministic top-k dictionary on causal residuals")
    inspect = sub.add_parser("inspect-concepts", help="rank causal byte spans for sparse concept features")
    trace = sub.add_parser("trace-decision", help="attribute and ablate a next-byte prediction")
    for diagnostic in (fit_sae, inspect, trace):
        diagnostic.add_argument("--snapshot", type=Path, required=True)
        diagnostic.add_argument("--snapshot-sha256")
    for diagnostic in (fit_sae, inspect):
        diagnostic.add_argument("--corpus", type=Path, required=True, help="raw byte corpus")
    for diagnostic in (inspect, trace):
        diagnostic.add_argument("--sae", type=Path, required=diagnostic is inspect)
        diagnostic.add_argument("--sae-sha256")
    fit_sae.add_argument("--out", type=Path, required=True)
    fit_sae.add_argument("--layer", type=int, help="0-based residual layer, default final")
    fit_sae.add_argument("--window", type=int, help="independent causal corpus window size")
    fit_sae.add_argument("--features", type=int)
    fit_sae.add_argument("--top-k", type=int, default=4)
    fit_sae.add_argument("--steps", type=int, default=250)
    fit_sae.add_argument("--seed", type=int, default=42)
    fit_sae.set_defaults(handler=fit_sae_command)
    inspect.add_argument("--top-spans", type=int, default=4)
    inspect.add_argument("--span-bytes", type=int, default=24)
    inspect.set_defaults(handler=inspect_concepts_command)
    prompt = trace.add_mutually_exclusive_group(required=True)
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-hex")
    trace.add_argument("--always-wake", action="store_true")
    trace.add_argument("--no-episodic", action="store_true")
    trace.add_argument("--seed", type=int, default=42, help="matched control-ablation seed")
    add_engram_arguments(trace)
    trace.set_defaults(handler=trace_decision_command)
    drift = sub.add_parser("diff-snapshots", help="measure weight and causal representation drift")
    drift.add_argument("--before", type=Path, required=True)
    drift.add_argument("--after", type=Path, required=True)
    drift.add_argument("--eval-file", type=Path)
    drift.add_argument("--window", type=int)
    drift.set_defaults(handler=diff_snapshots_command)

    repair = sub.add_parser("repair-feature", help="export a verified single-direction causal weight repair")
    repair.add_argument("--snapshot", type=Path, required=True)
    repair.add_argument("--snapshot-sha256")
    repair.add_argument("--sae", type=Path, required=True)
    repair.add_argument("--sae-sha256")
    repair.add_argument("--feature-id", type=int, required=True)
    repair.add_argument("--scale", type=float, required=True)
    repair.add_argument("--save-snapshot", type=Path, required=True)
    repair.add_argument("--snapshot-quant", choices=SNAPSHOT_QUANTS, default="fp32")
    prompt = repair.add_mutually_exclusive_group()
    prompt.add_argument("--prompt")
    prompt.add_argument("--prompt-hex")
    repair.add_argument("--target-byte", type=int, choices=range(256), metavar="0..255")
    repair.add_argument("--eval-file", type=Path, help="raw held-out bytes for retention BPB")
    repair.set_defaults(handler=repair_feature_command)

    monitor = sub.add_parser("fit-monitor", help="calibrate a read-only error probe on labeled traces")
    monitor.add_argument("--snapshot", type=Path, required=True)
    monitor.add_argument("--snapshot-sha256")
    monitor.add_argument("--traces-jsonl", type=Path, required=True)
    monitor.add_argument("--calibration-jsonl", type=Path)
    monitor.add_argument("--eval-jsonl", type=Path)
    monitor.add_argument("--out", type=Path, required=True)
    monitor.add_argument("--steps", type=int, default=160)
    monitor.add_argument("--seed", type=int, default=42)
    monitor.set_defaults(handler=fit_monitor_command)

    agent = sub.add_parser("agent-run", help="run a bounded multi-turn agent in an isolated workspace")
    agent.add_argument("--snapshot", required=True, type=Path)
    agent.add_argument("--snapshot-sha256")
    agent.add_argument("--task", required=True)
    agent.add_argument("--workdir", required=True, type=Path)
    agent.add_argument("--max-steps", type=int, choices=range(1, 33), default=8, metavar="1..32")
    agent.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    agent.add_argument("--candidates", type=int, choices=range(1, 65), default=1, metavar="1..64")
    agent.add_argument("--seed", type=int, default=42)
    agent.add_argument("--always-wake", action="store_true")
    agent.add_argument("--no-episodic", action="store_true")
    agent.add_argument("--script-jsonl", type=Path, help="replay explicit tool calls for deterministic testing")
    agent.add_argument("--epistemic-store", type=Path, help="read a local store of attributed claims")
    add_data_firewall_argument(agent)
    add_abstention_arguments(agent)
    add_agent_monitor_arguments(agent)
    agent.set_defaults(handler=agent_run_command)

    from nexus_expanse.harbor_bridge import MODES, SUITES as HARBOR_SUITES

    bridge = sub.add_parser("harbor-bridge", help="serve the bounded external harness JSONL protocol on stdio")
    add_bank_source_arguments(bridge)
    bridge.add_argument("--snapshot-sha256")
    bridge.add_argument("--suite", required=True, choices=HARBOR_SUITES)
    bridge.add_argument("--harness-mode", required=True, choices=MODES)
    bridge.add_argument("--receipt-jsonl", "--scoreboard-jsonl", type=Path)
    bridge.add_argument("--max-steps", type=int, choices=range(1, 33), default=8, metavar="1..32")
    bridge.add_argument("--candidates", type=int, choices=range(1, 65), default=1, metavar="1..64")
    bridge.add_argument("--seed", type=int, default=42)
    bridge.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    bridge.add_argument("--always-wake", action="store_true")
    bridge.add_argument("--no-episodic", action="store_true")
    bridge.add_argument("--self-monitor", action="store_true")
    add_kv_decode_arguments(bridge)
    add_inline_arguments(bridge)
    add_abstention_arguments(bridge)
    bridge.set_defaults(handler=harbor_bridge_command)

    ingest = sub.add_parser("epistemic-ingest", help="ingest local claim JSONL")
    ingest.add_argument("--store", type=Path, required=True)
    ingest.add_argument("--claims-jsonl", type=Path, required=True)
    ingest.set_defaults(handler=epistemic_ingest_command)

    query = sub.add_parser("epistemic-query", help="query local claims and their provenance")
    query.add_argument("--store", type=Path, required=True)
    query.add_argument("--entity")
    query.add_argument("--attribute")
    query.add_argument("--max-bytes", type=int, default=4096, help="byte limit for rendered context")
    add_data_firewall_argument(query)
    query.set_defaults(handler=epistemic_query_command)

    perplexity = sub.add_parser("eval-perplexity", help="rate raw continuation bytes with strictly causal likelihood")
    add_bank_source_arguments(perplexity)
    perplexity.add_argument("--snapshot-sha256")
    perplexity.add_argument("--pack-jsonl", type=Path, help="defaults to the built-in five-domain byte pack")
    perplexity.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    perplexity.add_argument("--always-wake", action="store_true")
    perplexity.add_argument("--no-episodic", action="store_true")
    perplexity.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    perplexity.add_argument("--ledger-jsonl", type=Path)
    perplexity.set_defaults(handler=eval_perplexity_command)

    ladder = sub.add_parser("eval-ladder", help="score local deterministic single-turn and agentic tasks")
    add_bank_source_arguments(ladder)
    ladder_pack = ladder.add_mutually_exclusive_group(required=True)
    ladder_pack.add_argument("--tasks-jsonl", type=Path)
    ladder_pack.add_argument("--data-analytics-proxy", action="store_true", help="run the six local analytics fixtures")
    ladder.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ladder.add_argument("--candidates", type=int, choices=range(1, 65), default=1, metavar="1..64")
    ladder.add_argument("--always-wake", action="store_true")
    ladder.add_argument("--no-episodic", action="store_true")
    ladder.add_argument("--allow-think", action="store_true", help="grade the answer after a leading scratchpad")
    ladder.add_argument("--process-verify", action="store_true", help="select math answers by scratchpad consistency")
    ladder.add_argument("--ledger-jsonl", type=Path, help="append one compact summary row")
    ladder.add_argument("--agent-script-jsonl", type=Path, help="explicit Tier 3 policies for fixture qualification")
    add_agent_monitor_arguments(ladder)
    add_replay_arguments(ladder, record=True)
    ladder.add_argument("--replay-temperature", type=float, default=0.7)
    ladder.add_argument("--replay-top-p", type=float, default=0.9)
    add_process_repair_arguments(ladder)
    add_code_repair_arguments(ladder)
    add_kv_decode_arguments(ladder)
    add_entropy_branching_arguments(ladder)
    add_inline_arguments(ladder)
    add_abstention_arguments(ladder)
    ladder.set_defaults(handler=eval_ladder_command)

    dream = sub.add_parser("dream-replay", help="optimize a weight-free policy on logged task histories")
    dream.add_argument("--replay-log", type=Path, required=True)
    dream.add_argument("--out-policy", type=Path, required=True)
    dream.add_argument("--seed", type=int, default=42)
    dream.add_argument("--objective", choices=("accuracy_first", "efficiency"), default="accuracy_first")
    dream.add_argument("--max-accuracy-drop", type=float, default=0.0,
                       help="maximum training accuracy drop as a fraction (accuracy_first only)")
    dream.set_defaults(handler=dream_replay_command)

    harvest = sub.add_parser("harvest-verified", help="write independently re-verified byte traces")
    add_search_runtime_arguments(harvest, max_bytes=MAX_OUTPUT)
    train_tasks = harvest.add_mutually_exclusive_group(required=True)
    train_tasks.add_argument("--tasks-jsonl", type=Path, help="local training-only LiveBench or eval-ladder rows")
    train_tasks.add_argument("--builtin-train-suite", "--builtin-dev-suite", action="store_true")
    harvest.add_argument("--out-bin", "--out-train-bin", type=Path, required=True)
    harvest.add_argument("--out-jsonl", type=Path, help="write accepted trace offsets and verification counts")
    harvest.add_argument("--eval-file", type=Path, help="reject any shared 32-byte window with this held stream")
    harvest.add_argument("--exclude-jsonl", type=Path, default=[], action="append",
                         help="skip traces sharing a 32-byte window with held-out JSONL (repeatable)")
    harvest.add_argument("--process-verify", action="store_true", help="select math answers by scratchpad consistency")
    add_replay_arguments(harvest, record=True)
    add_process_repair_arguments(harvest)
    add_code_repair_arguments(harvest)
    add_kv_decode_arguments(harvest)
    add_inline_arguments(harvest)
    harvest.set_defaults(handler=harvest_verified_command)

    engram = sub.add_parser("build-engram", help="index raw-byte suffix counts in a new immutable SQLite file")
    engram.add_argument("--input", type=Path, required=True)
    engram.add_argument("--out", type=Path, required=True)
    engram.add_argument("--min-order", type=int, default=4)
    engram.add_argument("--max-order", type=int, default=12)
    engram.add_argument("--min-support", type=int, default=2)
    engram.set_defaults(handler=build_engram_command)

    solve = sub.add_parser("solve", help="search the bounded expression library")
    solve.add_argument("--source-hex", required=True)
    solve.add_argument("--target-hex", required=True)
    solve.add_argument("--depth", required=True, type=int, choices=(1, 2, 3))
    solve.add_argument("--budget", default=6, type=int, choices=range(1, 7))
    solve.add_argument("--agent-snapshot", type=Path)
    solve.add_argument("--save-agent-snapshot", type=Path)
    solve.set_defaults(handler=solve_command)

    verify = sub.add_parser("verify", help="check exact prefix, streaming and snapshot round trip")
    verify.add_argument("--snapshot", type=Path)
    verify.add_argument("--snapshot-sha256")
    verify.add_argument("--save-snapshot", type=Path)
    verify.add_argument("--snapshot-quant", choices=SNAPSHOT_QUANTS,
                        help="re-export the verified snapshot with this neural weight precision")
    verify.set_defaults(handler=verify_command)

    imp = sub.add_parser("import-skill", help="convert a static donor checkpoint into a verified Nexus skill")
    imp.add_argument("--donor", type=Path, required=True)
    imp.add_argument("--method", choices=SKILL_METHODS + ("residual16",), default="residual8")
    imp.add_argument("--width-factor", type=int, choices=(1, 2), default=1)
    imp.add_argument("--out", type=Path, required=True)
    imp.set_defaults(handler=import_skill_command)

    assimilation = sub.add_parser("assimilate", help="train a byte skill from static donor-cache shards")
    assimilation.add_argument("--cache-dir", type=Path, required=True)
    assimilation.add_argument("--out", type=Path, required=True)
    assimilation.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    assimilation.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    assimilation.add_argument("--steps", type=int, default=192)
    assimilation.add_argument("--kl-weight", type=float, default=0.9)
    assimilation.add_argument("--seed", type=int, default=0)
    assimilation.set_defaults(handler=assimilate_command)

    zero_exec = sub.add_parser("assimilate-zero-exec", help="initialize a native skill from static donor shards")
    donor_source = zero_exec.add_mutually_exclusive_group(required=True)
    donor_source.add_argument("--donor-dir", type=Path)
    donor_source.add_argument("--hf-repo", metavar="ORG/MODEL", help="stream indexed HF safetensors from a pinned revision")
    zero_exec.add_argument("--out", type=Path, required=True)
    zero_exec.add_argument("--mock-pt", action="store_true", help="read an offline weights-only test fixture")
    zero_exec.add_argument("--seed", type=int, default=0)
    zero_exec.add_argument("--student-dim", type=int, choices=STUDENT_DIMS, default=32)
    zero_exec.add_argument("--student-layers", type=int, choices=STUDENT_LAYERS, default=2)
    zero_exec.add_argument("--snapshot-quant", choices=SNAPSHOT_QUANTS, default="fp32",
                           help="storage precision of the verified standalone skill")
    zero_exec.add_argument("--use-engram", action="store_true", default=None,
                           help="include static DeepSeek Engram lookup shards when indexed")
    zero_exec.add_argument("--evict-shards", action="store_true",
                           help="use bounded projection and report each HF shard eviction")
    zero_exec.add_argument("--staging-dir", type=Path,
                           help="parent for private HF staging and projection scratch (default: system temp)")
    zero_exec.set_defaults(handler=assimilate_zero_exec_command)

    edit = sub.add_parser("weight-edit", help="inspect or ablate one attention projection")
    edit.add_argument("--skill", type=Path, required=True)
    edit.add_argument("--op", choices=("inspect", "subspace_ablate"), required=True)
    edit.add_argument("--layer", type=int, required=True)
    edit.add_argument("--alpha", type=float, default=1.0)
    edit.add_argument("--fault-hex", default=bytes(range(24)).hex())
    edit.add_argument("--retain-hex", default=bytes(range(128, 152)).hex())
    edit.add_argument("--out", type=Path, required=True)
    edit.set_defaults(handler=weight_edit_command)

    route = sub.add_parser("route-stream", help="forecast raw bytes with a saved multi-skill bank")
    bank_source = route.add_mutually_exclusive_group(required=True)
    bank_source.add_argument("--bank", type=Path)
    bank_source.add_argument("--skill-snapshot", action="append", nargs=2, metavar=("NAME", "PATH"),
                             help="repeat to route named unified snapshots directly")
    route.add_argument(
        "--router", choices=("bayes_bma", "bayes_argmax", "surprise_sparse", "hmm_bma",
                             "hmm_sparse", "hmm_bma_hierarchical", "hmm_sparse_hierarchical",
                             "hmm_conf_sparse_hierarchical"),
        required=True,
    )
    route.add_argument("--input-hex", action="append", help="repeat for chunks, or send hex lines on stdin")
    route.set_defaults(handler=route_stream_command)
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    if args.command != "train":
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
    try:
        return args.handler(args)
    except subprocess.CalledProcessError as exc:
        return exc.returncode
    except (ValueError, KeyError, OSError, RuntimeError, pickle.UnpicklingError) as exc:
        p.exit(2, f"nexus {args.command}: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
