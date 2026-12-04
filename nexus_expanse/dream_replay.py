"""Bounded, label-separated offline replay search policies (DEV)."""
from dataclasses import replace
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path
import re

from nexus_expanse.structured_verifiers import final_answer, strict_json
from nexus_expanse import staged_replay

TRACE_SCHEMA = "nexus-search-replay-v1"
POLICY_SCHEMA = "nexus-search-policy-v1"
STAGED_TRACE_SCHEMA = "nexus-search-replay-v2"
STAGED_POLICY_SCHEMA = "nexus-search-policy-v2"
DEFAULT_PROFILE = (0.7, 0.9)
BUDGETS = (1, 2, 4, 8, 16, 32, 64)
WEIGHTS = (0.0, 1.0, 2.0)
PENALTIES = (0.0, 1.0)
OBJECTIVES = ("accuracy_first", "efficiency")
MAX_ROWS = 20_000
MAX_LINE = 128 * 1024
MAX_LOG_BYTES = 128 * 1024 * 1024
SHA = re.compile(r"[0-9a-f]{64}\Z")
GIT = re.compile(r"[0-9a-f]{40}\Z")
FEATURES = ("logprob", "bytes", "consistency", "loop", "repetition")
CONFIG = ("K", "temperature", "top_p", "consistency_weight", "loop_penalty", "repetition_penalty")


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _hex(value, pattern=SHA):
    return type(value) is str and pattern.fullmatch(value) is not None


def _number(value, lo, hi):
    return type(value) in (int, float) and lo <= value <= hi and math.isfinite(value)


def _config(config):
    if (type(config) is not dict or set(config) != set(CONFIG)
            or type(config["K"]) is not int or not 1 <= config["K"] <= 64
            or not _number(config["temperature"], 0.01, 5)
            or not _number(config["top_p"], 0.01, 1)
            or any(not _number(config[k], 0, 8) for k in CONFIG[3:])):
        raise ValueError("invalid search policy config")
    return config


def _staged_config(config):
    if type(config) is not dict or set(config) != staged_replay.CONFIG:
        raise ValueError("invalid staged search policy config")
    k, waves = config["K"], config["waves"]
    if (type(k) is not int or not 1 <= k <= 64
            or type(waves) is not list or not waves
            or any(type(end) is not int or not 1 <= end <= k for end in waves)
            or waves != sorted(set(waves)) or waves[-1] != k
            or type(config["min_agree"]) is not int or not 2 <= config["min_agree"] <= 64
            or not _number(config["consensus_share"], 0.5, 1)
            or not _number(config["temperature"], 0.01, 5)
            or not _number(config["top_p"], 0.01, 1)):
        raise ValueError("invalid staged search policy bounds")
    return config


def _profile(row):
    return (row["temperature"], row["top_p"])


def validate_trace(row):
    fields = {"schema", "trace_kind", "task_id", "source_sha", "snapshot_sha256", "context_sha256",
              "temperature", "top_p", "baseline_index", "candidates"}
    staged = type(row) is dict and row.get("schema") == STAGED_TRACE_SCHEMA
    code = staged and "repair_attempts" in row
    if staged:
        fields.add("mode")
    if code:
        fields.add("repair_attempts")
    if (type(row) is not dict or set(row) != fields or row["schema"] not in (TRACE_SCHEMA, STAGED_TRACE_SCHEMA)
            or staged and row["mode"] not in ("reference", "checker")
            or row["trace_kind"] not in ("native", "synthetic_fixture")
            or not _hex(row["task_id"]) or not _hex(row["source_sha"], GIT)
            or not _hex(row["snapshot_sha256"]) or not _hex(row["context_sha256"])
            or not _number(row["temperature"], 0.01, 5) or not _number(row["top_p"], 0.01, 1)):
        raise ValueError("invalid replay trace metadata")
    cs = row["candidates"]
    repairs = row["repair_attempts"] if code else []
    if code:
        from nexus_expanse.code_repair import MAX_CODE_REPAIRS

        if row["mode"] != "checker" or type(repairs) is not list or len(repairs) > MAX_CODE_REPAIRS:
            raise ValueError("invalid replay repair attempts")
    if (type(cs) is not list or not 1 <= len(cs) <= 64 or type(row["baseline_index"]) is not int
            or not 0 <= row["baseline_index"] < len(cs) + len(repairs)):
        raise ValueError("invalid replay candidate pool")
    for c in itertools.chain(cs, repairs):
        candidate_fields = {*FEATURES, "passed", "answer", "checker_pass", "raw_sha256"} if staged else {*FEATURES, "passed"}
        if (type(c) is not dict or set(c) != candidate_fields
                or not _number(c["logprob"], -1e9, 0)
                or type(c["bytes"]) is not int or not 1 <= c["bytes"] <= 512
                or type(c["consistency"]) is not int or not -512 <= c["consistency"] <= 1
                or type(c["loop"]) is not bool or type(c["passed"]) is not bool
                or not _number(c["repetition"], 0, 1)):
            raise ValueError("invalid replay candidate fields")
        if staged and (not _hex(c["raw_sha256"]) or c["answer"] is not None and not _hex(c["answer"])
                       or (c["checker_pass"] is not c["passed"] if row["mode"] == "checker"
                           else c["checker_pass"] is not None)):
            raise ValueError("invalid staged replay signals")
    return row


def choose(features, config):
    """Label-free policy selection; never accept candidate grades here."""
    _config(config)
    k = config["K"]
    if len(features) < k or any(set(c) != set(FEATURES) for c in features):
        raise ValueError("policy requires a complete, label-free candidate prefix")
    def rank(c):
        return (c["logprob"] / c["bytes"] + config["consistency_weight"] * c["consistency"]
                - config["loop_penalty"] * c["loop"] - config["repetition_penalty"] * c["repetition"])
    return max(range(k), key=lambda i: rank(features[i]))


def read_log(path):
    path = Path(path)
    if not path.is_file() or not 1 <= path.stat().st_size <= MAX_LOG_BYTES:
        raise ValueError("expected a bounded replay log")
    raw = path.read_bytes()
    if len(raw) > MAX_LOG_BYTES or len(raw.splitlines()) > MAX_ROWS:
        raise ValueError("replay log exceeds bounds")
    rows = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        if len(line) > MAX_LINE:
            raise ValueError("replay line exceeds bounds")
        rows.append(validate_trace(strict_json(line)))
    return rows, sha(raw)


def _groups(rows):
    groups = {}
    for row in rows:
        validate_trace(row)
        group = groups.setdefault(row["task_id"], {})
        profile = _profile(row)
        if profile in group:
            raise ValueError("duplicate task/profile: do not replay or silently overwrite")
        if group:
            first = next(iter(group.values()))
            if (any(first.get(k) != row.get(k) for k in ("source_sha", "snapshot_sha256", "context_sha256", "mode"))
                    or ("repair_attempts" in first) != ("repair_attempts" in row)):
                raise ValueError("profiles for a task must use matched sources and decode context")
        group[profile] = row
    if not 5 <= len(groups) <= MAX_ROWS or len(rows) > MAX_ROWS:
        raise ValueError("expected at least five distinct tasks and a bounded log")
    if (len({r["source_sha"] for r in rows}) != 1 or len({r["trace_kind"] for r in rows}) != 1
            or len({r["schema"] for r in rows}) != 1):
        raise ValueError("replay must bind one exact source commit and one trace kind")
    if any(DEFAULT_PROFILE not in group for group in groups.values()):
        raise ValueError("every task must include the default sampling profile")
    return groups


def split_ids(groups, seed):
    if type(seed) is not int or not 0 <= seed < 2**64:
        raise ValueError("invalid replay seed")
    ids = sorted(groups, key=lambda key: (sha(canonical([seed, key])), key))
    n = len(ids) * 3 // 5
    return ids[:n], ids[n:]


def _stats(groups, ids, config=None):
    passed = cost = 0
    for key in ids:
        group = groups[key]
        profile = DEFAULT_PROFILE if config is None else (config["temperature"], config["top_p"])
        row = group.get(profile)
        if row is None:
            raise ValueError("held-out task lacks the frozen sampling profile; no counterfactual simulation")
        cs = row["candidates"]
        if "repair_attempts" in row:
            if config is not None and config["K"] != len(cs):
                raise ValueError("code repair replay requires the recorded base budget")
            # Live repair stops early only on a public pass. At K it follows
            # the recorded repair trajectory and uses the recorded selection.
            for end in config["waves"][:-1] if config is not None else ():
                passing = [i for i in range(end) if cs[i]["checker_pass"]]
                if passing:
                    index, k = max(passing, key=lambda i: cs[i]["logprob"]), end
                    break
            else:
                cs = cs + row["repair_attempts"]
                index, k = row["baseline_index"], len(cs)
        elif config is None:
            index, k = row["baseline_index"], len(cs)
        elif "waves" in config:
            index, k = staged_replay.replay(cs, config)
        else:
            k = config["K"]
            index = choose([{f: c[f] for f in FEATURES} for c in cs], config)
        passed += int(cs[index]["passed"])
        cost += sum(c["bytes"] for c in cs[:k])
    return dict(passed=passed, total=len(ids), decoded_bytes=cost,
                accuracy=passed / len(ids), correct_per_1000_bytes=1000 * passed / cost)


def _accuracy_first_key(stats, floor, config, profile_name):
    correct, cost = stats["passed"], stats["decoded_bytes"]
    tie_break = (config["K"], profile_name)
    if Fraction(correct, stats["total"]) >= floor:
        return (0, cost, -correct, *tie_break)
    return (1, -correct, cost, *tie_break)


def _training_grid(groups, train, profiles, *, staged):
    if staged:
        budgets = {len(groups[key][DEFAULT_PROFILE]["candidates"]) for key in train}
        if len(budgets) != 1:
            raise ValueError("staged replay requires one default training budget")
        maximum, = budgets
        baseline = staged_replay.policy(DEFAULT_PROFILE, [maximum])
        grid = (entry for profile in profiles
                if all(len(groups[key][profile]["candidates"]) >= maximum for key in train)
                for entry in staged_replay.schedule_grid(profile, maximum) if entry != baseline)
        return baseline, itertools.chain((baseline,), grid)

    def static():
        for profile in profiles:
            cap = min(len(groups[key][profile]["candidates"]) for key in train)
            for k, cw, lp, rp in itertools.product(
                    (k for k in BUDGETS if k <= cap), WEIGHTS, PENALTIES, PENALTIES):
                yield dict(K=k, temperature=profile[0], top_p=profile[1],
                           consistency_weight=cw, loop_penalty=lp, repetition_penalty=rp)
    return None, static()


def optimize(rows, *, replay_sha256, optimizer_source_sha, seed=42,
             objective="accuracy_first", max_accuracy_drop=0.0):
    """Choose on train only; evaluate the frozen winner once on disjoint IDs."""
    if not _hex(replay_sha256) or not _hex(optimizer_source_sha, GIT):
        raise ValueError("missing replay/source SHA binding")
    if objective not in OBJECTIVES or not _number(max_accuracy_drop, 0, 1):
        raise ValueError("expected a replay objective and a maximum accuracy drop in [0, 1]")
    groups = _groups(rows)
    train, heldout = split_ids(groups, seed)
    profiles = sorted(set.intersection(*(set(groups[k]) for k in train)))
    if not 1 <= len(profiles) <= 8:
        raise ValueError("expected one to eight observed training profiles")
    staged = rows[0]["schema"] == STAGED_TRACE_SCHEMA
    baseline, grid = _training_grid(groups, train, profiles, staged=staged)
    baseline_train = _stats(groups, train, baseline)
    floor = Fraction(baseline_train["passed"], baseline_train["total"]) - Fraction(str(max_accuracy_drop))
    best = best_train = best_key = None
    for config in grid:
        stats = baseline_train if config == baseline else _stats(groups, train, config)
        if objective == "efficiency":
            key = (-Fraction(stats["passed"], stats["decoded_bytes"]), -stats["passed"], stats["decoded_bytes"])
        else:
            key = _accuracy_first_key(stats, floor, config, canonical(_profile(config)).decode("ascii"))
        if best_key is None or key < best_key:
            best, best_train, best_key = config, stats, key
    if best is None:
        raise ValueError("no feasible training policy")
    # Held-out data cannot participate in grid construction, ranking or ties.
    baseline_heldout = _stats(groups, heldout, baseline)
    policy_heldout = _stats(groups, heldout, best)
    body = dict(schema=STAGED_POLICY_SCHEMA if staged else POLICY_SCHEMA,
                trace_kind=rows[0]["trace_kind"], config=best, seed=seed, replay_sha256=replay_sha256,
                optimizer_source_sha=optimizer_source_sha, trace_source_sha=rows[0]["source_sha"],
                snapshot_sha256s=sorted({row["snapshot_sha256"] for row in rows}),
                split=dict(train_ids_sha256=sha(canonical(sorted(train))),
                           heldout_ids_sha256=sha(canonical(sorted(heldout))),
                           train_count=len(train), heldout_count=len(heldout)),
                train=dict(default=baseline_train, policy=best_train),
                heldout=dict(default=baseline_heldout, policy=policy_heldout))
    return dict(**body, payload_sha256=sha(canonical(body)))


def load_policy(path):
    path = Path(path)
    if not path.is_file() or not 1 <= path.stat().st_size <= MAX_LINE:
        raise ValueError("expected a bounded policy file")
    raw = path.read_bytes()
    if len(raw) > MAX_LINE:
        raise ValueError("policy file exceeds bounds")
    obj = strict_json(raw)
    fields = {"schema", "trace_kind", "config", "seed", "replay_sha256", "optimizer_source_sha", "trace_source_sha",
              "snapshot_sha256s", "split", "train", "heldout", "payload_sha256"}
    if (type(obj) is not dict or set(obj) != fields or obj["schema"] not in (POLICY_SCHEMA, STAGED_POLICY_SCHEMA)
            or obj["trace_kind"] not in ("native", "synthetic_fixture")
            or type(obj["seed"]) is not int or not 0 <= obj["seed"] < 2**64
            or not _hex(obj["payload_sha256"]) or not _hex(obj["replay_sha256"])
            or not _hex(obj["optimizer_source_sha"], GIT) or not _hex(obj["trace_source_sha"], GIT)
            or type(obj["snapshot_sha256s"]) is not list or not obj["snapshot_sha256s"]
            or any(not _hex(value) for value in obj["snapshot_sha256s"])):
        raise ValueError("invalid policy provenance")
    body = {k: v for k, v in obj.items() if k != "payload_sha256"}
    if sha(canonical(body)) != obj["payload_sha256"]:
        raise ValueError("policy payload SHA-256 mismatch")
    (_staged_config if obj["schema"] == STAGED_POLICY_SCHEMA else _config)(obj["config"])
    split = obj["split"]
    if (type(split) is not dict or set(split) != {"train_ids_sha256", "heldout_ids_sha256", "train_count", "heldout_count"}
            or any(not _hex(split[k]) for k in ("train_ids_sha256", "heldout_ids_sha256"))
            or split["train_ids_sha256"] == split["heldout_ids_sha256"]
            or any(type(split[k]) is not int or split[k] <= 0 for k in ("train_count", "heldout_count"))
            or split["train_count"] != (split["train_count"] + split["heldout_count"]) * 3 // 5):
        raise ValueError("invalid policy split provenance")
    for part, count in (("train", split["train_count"]), ("heldout", split["heldout_count"])):
        arms = obj[part]
        if type(arms) is not dict or set(arms) != {"default", "policy"}:
            raise ValueError("invalid policy metrics")
        for stats in arms.values():
            if (type(stats) is not dict or set(stats) != {"passed", "total", "decoded_bytes", "accuracy", "correct_per_1000_bytes"}
                    or type(stats["passed"]) is not int or type(stats["total"]) is not int
                    or stats["total"] != count or not 0 <= stats["passed"] <= count
                    or type(stats["decoded_bytes"]) is not int or stats["decoded_bytes"] < count
                    or stats["accuracy"] != stats["passed"] / count
                    or stats["correct_per_1000_bytes"] != 1000 * stats["passed"] / stats["decoded_bytes"]):
                raise ValueError("inconsistent policy metrics")
    return obj, sha(raw)


def candidate_features(candidate, *, math_task):
    from nexus_expanse.process_verifier import inspect_candidate

    raw = candidate.raw
    if candidate.monitor is None:
        raise ValueError("replay requires actual self-monitor telemetry")
    alerts = candidate.monitor["alerts"]
    loop = any(a["kind"] in ("repeating_bytes", "joint_hidden_entropy_collapse") for a in alerts)
    chunks = [raw[i:i+4] for i in range(max(0, len(raw)-3))]
    repetition = 1 - len(set(chunks)) / len(chunks) if chunks else 0.0
    consistency = (inspect_candidate(raw, repair=candidate.repairs_applied is not None)
                   if math_task else {"correct_equations": 0, "false_equations": 0})
    return dict(logprob=candidate.logprob, bytes=len(raw),
                consistency=int(bool(consistency["correct_equations"])) - consistency["false_equations"],
                loop=loop, repetition=repetition)


class ReplayContext:
    """Opt-in observation/reranking through the existing engine, not a second decoder."""

    def __init__(self, *, source_sha, log=None, policy=None, grading_sha=None, allow_synthetic=False):
        if log is not None and policy is not None:
            raise ValueError("record baseline histories separately from policy evaluation")
        if not _hex(source_sha, GIT):
            raise ValueError("replay requires an exact Git source SHA")
        self.source_sha = source_sha
        self.log = Path(log) if log is not None else None
        self.policy, self.policy_sha = load_policy(policy) if policy is not None else (None, None)
        if self.log is not None and not _hex(grading_sha):
            raise ValueError("replay logging requires a SHA-bound grading context")
        self.grading_sha = grading_sha
        if self.policy is not None and self.policy["trace_kind"] == "synthetic_fixture" and not allow_synthetic:
            raise ValueError("synthetic policies require explicit fixture-only opt-in")

    @property
    def config(self):
        return None if self.policy is None else self.policy["config"]

    def run(self, engine, prompt, verify, *, candidates, max_bytes, stop_bytes, seed,
            temperature=0.7, top_p=0.9, allow_think=False, process=False, math_task=False,
            verifier_kind=None, process_repair=False, max_repairs=2,
            code_repair=False, max_code_repairs=2):
        from nexus_expanse.self_monitor import DecodeMonitor
        from nexus_expanse.process_verifier import inspect_candidate
        from nexus_expanse.verified_search import SearchResult, grade_process, ungraded_candidate, verification_input

        process = process or process_repair
        repair = dict(process_repair=True, max_repairs=max_repairs) if process_repair else {}
        config = self.config
        if config is not None:
            if engine.snapshot_sha256 not in self.policy["snapshot_sha256s"]:
                raise ValueError("policy has no replay binding to this snapshot")
            candidates, temperature, top_p = config["K"], config["temperature"], config["top_p"]
        if getattr(engine, "entropy_branching", False) and candidates > 8:
            raise ValueError("entropy branching supports at most 8 candidates")
        if not _number(temperature, 0.01, 5) or not _number(top_p, 0.01, 1):
            raise ValueError("replay sampling profile outside supported bounds")
        if code_repair:
            if verifier_kind != "python_fn" or process:
                raise ValueError("code repair requires a Python function")
            waves = None if config is None else config.get("waves")
            return self._run_code(engine, prompt, verify, candidates=candidates, max_bytes=max_bytes,
                                  stop_bytes=stop_bytes, seed=seed, allow_think=allow_think,
                                  temperature=temperature, top_p=top_p, waves=waves,
                                  max_code_repairs=max_code_repairs)
        if self.log is not None or config is not None and "waves" in config:
            if config is None:
                if type(candidates) is not int or not 1 <= candidates <= 64:
                    raise ValueError("invalid staged recording budget")
                config = staged_replay.policy((temperature, top_p), [candidates])
            return self._run_staged(engine, prompt, verify, config, max_bytes=max_bytes,
                                    stop_bytes=stop_bytes, seed=seed, allow_think=allow_think,
                                    process=process, math_task=math_task, verifier_kind=verifier_kind, repair=repair)
        # The monitor observes actual decode; never invent loop flags or unobserved bytes.
        old = engine.monitor_factory
        try:
            if old is None:
                engine.monitor_factory = DecodeMonitor
            result = engine.run(prompt, ungraded_candidate if process or config is not None else verify,
                                candidates=candidates, max_bytes=max_bytes, stop_bytes=stop_bytes,
                                seed=seed, temperature=temperature, top_p=top_p,
                                allow_think=allow_think or process, **repair)
        finally:
            engine.monitor_factory = old
        if result.donor_forward_calls:
            raise ValueError("replay forbids donor forwards")
        features = [candidate_features(c, math_task=math_task) for c in result.candidates]

        def grade(c):
            raw = verification_input(c.raw, stop_bytes)
            if process:
                answer = final_answer(raw.lstrip()) if inspect_candidate(raw)["answer"] is not None else None
                raw = answer if answer is not None else b""
            return verify(raw)

        if repair:
            return grade_process(result, verify, stop_bytes)
        if config is not None:
            index = choose(features, config)
            pool = list(result.candidates)
            pool[index] = replace(pool[index], verification=grade(pool[index]))
            return SearchResult(tuple(pool), result.donor_forward_calls,
                                dict(selected_index=index, policy_sha256=self.policy_sha), getattr(result, "branching", None))
        if process:
            result = grade_process(result, verify, stop_bytes)
        return result

    def _run_code(self, engine, prompt, verify, *, allow_think, **options):
        from nexus_expanse.code_repair import PublicPython, grade_selected, select_and_repair
        from nexus_expanse.self_monitor import DecodeMonitor

        old = engine.monitor_factory
        try:
            if self.log is not None and old is None:
                engine.monitor_factory = DecodeMonitor
            result = select_and_repair(engine, prompt, PublicPython(prompt, allow_think), **options)
        finally:
            engine.monitor_factory = old
        if result.donor_forward_calls:
            raise ValueError("replay forbids donor forwards")
        if self.log is not None:
            # Phase 43 replay records the public checker, without any hidden labels.
            pool = result.candidates
            index = result.process["selected_index"]
            base_budget = options["candidates"]
            rows = [dict(**candidate_features(c, math_task=False), answer=None,
                         checker_pass=c.verification.passed, passed=c.verification.passed,
                         raw_sha256=sha(c.raw)) for c in pool]
            context = dict(code_repair=True, seed=options["seed"], max_bytes=options["max_bytes"],
                           max_code_repairs=options["max_code_repairs"], allow_think=allow_think,
                           stop=options["stop_bytes"].hex(), device=str(engine.device),
                           always_wake=engine.always_wake, no_episodic=engine.no_episodic,
                           adapt=engine.adapt, engram=None if engine.engram is None else engine.engram.index_sha256,
                           engram_alpha=engine.engram_alpha)
            context.update(getattr(engine, "decode_options", {}))
            context.update(getattr(engine, "repetition_options", {}))
            if getattr(engine, "entropy_branching", False):
                context.update(entropy_branching=True, branch_entropy_threshold=engine.branch_entropy_threshold,
                               branch_boundary_only=engine.branch_boundary_only)
            if getattr(engine, "inline_tools", False):
                context.update(inline_tools=True, max_inline_tools=engine.max_inline_tools)
            row = dict(schema=STAGED_TRACE_SCHEMA, trace_kind="native", mode="checker",
                       task_id=sha(prompt), source_sha=self.source_sha,
                       snapshot_sha256=engine.snapshot_sha256, context_sha256=sha(canonical(context)),
                       temperature=options["temperature"], top_p=options["top_p"],
                       baseline_index=index, candidates=rows[:base_budget], repair_attempts=rows[base_budget:])
            self._append_trace(validate_trace(row))
        result.process["policy_sha256"] = self.policy_sha
        return grade_selected(result, verify)

    def _run_staged(self, engine, prompt, verify, config, *, max_bytes, stop_bytes, seed,
                    allow_think, process, math_task, verifier_kind, repair):
        from nexus_expanse.process_verifier import inspect_candidate, process_answer
        from nexus_expanse.self_monitor import DecodeMonitor
        from nexus_expanse.verified_search import (SearchResult, merged_branching, process_selection,
                                                   ungraded_candidate, verification_input)

        checker = not process and verifier_kind in staged_replay.CHECKERS
        pool, features, signals, rollouts = [], [], [], []
        report = {}
        old = engine.monitor_factory
        try:
            if old is None:
                engine.monitor_factory = DecodeMonitor
            for end in config["waves"]:
                offset = len(pool)
                result = engine.run(prompt, verify if checker else ungraded_candidate,
                                    candidates=end - offset, candidate_offset=offset, max_bytes=max_bytes,
                                    stop_bytes=stop_bytes, seed=seed, temperature=config["temperature"],
                                    top_p=config["top_p"], allow_think=allow_think or process, **repair)
                rollouts.append(result)
                if result.donor_forward_calls:
                    raise ValueError("replay forbids donor forwards")
                for candidate in result.candidates:
                    feature = candidate_features(candidate, math_task=math_task)
                    evidence = inspect_candidate(verification_input(candidate.raw, stop_bytes), repair=bool(repair))
                    answer = evidence["answer"]
                    clean = answer is not None and not (evidence["false_equations"] or feature["loop"])
                    signals.append(dict(logprob=feature["logprob"],
                                        answer=sha(answer.encode("utf-8")) if clean else None,
                                        checker_pass=candidate.verification.passed if checker else None))
                    features.append(feature)
                    pool.append(candidate)
                exhausted = end == config["K"]
                index = staged_replay.decision(signals, config, exhausted=exhausted)
                if repair and (exhausted or index is not None):
                    report = process_selection(pool, stop_bytes)
                    process_index = report["selected_index"]
                    if exhausted or index == process_index:
                        index = process_index
                        break
                elif index is not None:
                    break
        finally:
            engine.monitor_factory = old
        if not checker:
            # Reference grading is downstream of the final decision, even while recording.
            for i in range(len(pool)) if self.log is not None else (index,):
                raw = verification_input(pool[i].raw, stop_bytes)
                pool[i] = replace(pool[i], verification=verify(process_answer(raw) if process else raw))
        mode = "checker" if checker else "reference"
        if self.log is not None:
            context = dict(grading_sha256=self.grading_sha, max_bytes=max_bytes, stop=stop_bytes.hex(),
                           seed=seed, allow_think=allow_think, process=process, math_task=math_task,
                           mode=mode, device=str(engine.device), always_wake=engine.always_wake,
                           no_episodic=engine.no_episodic, adapt=engine.adapt,
                           engram=None if engine.engram is None else engine.engram.index_sha256,
                           engram_alpha=engine.engram_alpha)
            context.update(repair)
            context.update(getattr(engine, "decode_options", {}))
            context.update(getattr(engine, "repetition_options", {}))
            if getattr(engine, "entropy_branching", False):
                context.update(entropy_branching=True, branch_entropy_threshold=engine.branch_entropy_threshold,
                               branch_boundary_only=engine.branch_boundary_only)
            if getattr(engine, "inline_tools", False):
                context.update(inline_tools=True, max_inline_tools=engine.max_inline_tools)
            rows = [dict(**f, answer=s["answer"], checker_pass=s["checker_pass"],
                         raw_sha256=sha(c.raw), passed=c.verification.passed)
                    for f, s, c in zip(features, signals, pool, strict=True)]
            row = validate_trace(dict(schema=STAGED_TRACE_SCHEMA, trace_kind="native", mode=mode,
                                      task_id=sha(prompt), source_sha=self.source_sha,
                                      snapshot_sha256=engine.snapshot_sha256, context_sha256=sha(canonical(context)),
                                      temperature=config["temperature"], top_p=config["top_p"],
                                      baseline_index=index, candidates=rows))
            self._append_trace(row)
        digest = sha(canonical([(sha(candidate.raw), candidate.logprob) for candidate in pool]))
        branching = merged_branching(rollouts)
        decoded = (sum(f["bytes"] for f in features) if branching is None else branching["decoded_bytes"])
        report.update(selected_index=index, policy_sha256=self.policy_sha,
                      staged=dict(mode=mode, drawn=len(pool), decoded_bytes=decoded,
                                  proposal_sha256=digest))
        return SearchResult(tuple(pool), 0, report, branching)

    def _append_trace(self, row):
        line = canonical(row) + b"\n"
        if len(line) > MAX_LINE or (self.log.exists() and self.log.stat().st_size + len(line) > MAX_LOG_BYTES):
            raise ValueError("replay log size limit")
        with self.log.open("ab") as out:
            out.write(line)
