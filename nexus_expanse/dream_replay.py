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

TRACE_SCHEMA = "nexus-search-replay-v1"
POLICY_SCHEMA = "nexus-search-policy-v1"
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


def _profile(row):
    return (row["temperature"], row["top_p"])


def validate_trace(row):
    fields = {"schema", "trace_kind", "task_id", "source_sha", "snapshot_sha256", "context_sha256",
              "temperature", "top_p", "baseline_index", "candidates"}
    if (type(row) is not dict or set(row) != fields or row["schema"] != TRACE_SCHEMA
            or row["trace_kind"] not in ("native", "synthetic_fixture")
            or not _hex(row["task_id"]) or not _hex(row["source_sha"], GIT)
            or not _hex(row["snapshot_sha256"]) or not _hex(row["context_sha256"])
            or not _number(row["temperature"], 0.01, 5) or not _number(row["top_p"], 0.01, 1)):
        raise ValueError("invalid replay trace metadata")
    cs = row["candidates"]
    if (type(cs) is not list or not 1 <= len(cs) <= 64
            or type(row["baseline_index"]) is not int or not 0 <= row["baseline_index"] < len(cs)):
        raise ValueError("invalid replay candidate pool")
    for c in cs:
        if (type(c) is not dict or set(c) != {*FEATURES, "passed"}
                or not _number(c["logprob"], -1e9, 0)
                or type(c["bytes"]) is not int or not 1 <= c["bytes"] <= 512
                or type(c["consistency"]) is not int or not -512 <= c["consistency"] <= 1
                or type(c["loop"]) is not bool or type(c["passed"]) is not bool
                or not _number(c["repetition"], 0, 1)):
            raise ValueError("invalid replay candidate fields")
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
            if any(first[k] != row[k] for k in ("source_sha", "snapshot_sha256", "context_sha256")):
                raise ValueError("profiles for a task must use matched sources and decode context")
        group[profile] = row
    if not 5 <= len(groups) <= MAX_ROWS or len(rows) > MAX_ROWS:
        raise ValueError("expected at least five distinct tasks and a bounded log")
    if len({r["source_sha"] for r in rows}) != 1 or len({r["trace_kind"] for r in rows}) != 1:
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
        if config is None:
            index, k = row["baseline_index"], len(cs)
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
    baseline_train = _stats(groups, train)
    floor = Fraction(baseline_train["passed"], baseline_train["total"]) - Fraction(str(max_accuracy_drop))
    best = best_train = best_key = None
    for profile in profiles:
        profile_name = canonical(profile).decode("ascii")
        cap = min(len(groups[key][profile]["candidates"]) for key in train)
        for k, cw, lp, rp in itertools.product((k for k in BUDGETS if k <= cap), WEIGHTS, PENALTIES, PENALTIES):
            config = dict(K=k, temperature=profile[0], top_p=profile[1],
                          consistency_weight=cw, loop_penalty=lp, repetition_penalty=rp)
            stats = _stats(groups, train, config)
            if objective == "efficiency":
                key = (-Fraction(stats["passed"], stats["decoded_bytes"]), -stats["passed"], stats["decoded_bytes"])
            else:
                key = _accuracy_first_key(stats, floor, config, profile_name)
            if best_key is None or key < best_key:
                best, best_train, best_key = config, stats, key
    if best is None:
        raise ValueError("no feasible training policy")
    # Held-out data cannot participate in grid construction, ranking or ties.
    baseline_heldout = _stats(groups, heldout)
    policy_heldout = _stats(groups, heldout, best)
    body = dict(schema=POLICY_SCHEMA, trace_kind=rows[0]["trace_kind"], config=best, seed=seed, replay_sha256=replay_sha256,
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
    if (type(obj) is not dict or set(obj) != fields or obj["schema"] != POLICY_SCHEMA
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
    _config(obj["config"])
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
    consistency = inspect_candidate(raw) if math_task else {"correct_equations": 0, "false_equations": 0}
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
            temperature=0.7, top_p=0.9, allow_think=False, process=False, math_task=False):
        from nexus_expanse.self_monitor import DecodeMonitor
        from nexus_expanse.process_verifier import inspect_candidate
        from nexus_expanse.verified_search import SearchResult, grade_process, ungraded_candidate, verification_input

        config = self.config
        if config is not None:
            if engine.snapshot_sha256 not in self.policy["snapshot_sha256s"]:
                raise ValueError("policy has no replay binding to this snapshot")
            candidates, temperature, top_p = config["K"], config["temperature"], config["top_p"]
        if not _number(temperature, 0.01, 5) or not _number(top_p, 0.01, 1):
            raise ValueError("replay sampling profile outside supported bounds")
        # The monitor observes actual decode; never invent loop flags or unobserved bytes.
        old = engine.monitor_factory
        try:
            if old is None:
                engine.monitor_factory = DecodeMonitor
            result = engine.run(prompt, ungraded_candidate if process or config is not None else verify,
                                candidates=candidates, max_bytes=max_bytes, stop_bytes=stop_bytes,
                                seed=seed, temperature=temperature, top_p=top_p,
                                allow_think=allow_think or process)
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

        if config is not None:
            index = choose(features, config)
            pool = list(result.candidates)
            pool[index] = replace(pool[index], verification=grade(pool[index]))
            return SearchResult(tuple(pool), result.donor_forward_calls,
                                dict(selected_index=index, policy_sha256=self.policy_sha))
        if process:
            result = grade_process(result, verify, stop_bytes)
        if self.log is not None:
            # Labels are observed only after the ordinary baseline decision is fixed.
            index = next(i for i, c in enumerate(result.candidates) if c is result.selected)
            grades = [grade(c).passed if process else c.verification.passed for c in result.candidates]
            context = dict(grading_sha256=self.grading_sha, max_bytes=max_bytes, stop=stop_bytes.hex(), seed=seed, allow_think=allow_think,
                           process=process, math_task=math_task, device=str(engine.device),
                           always_wake=engine.always_wake, no_episodic=engine.no_episodic,
                           adapt=engine.adapt, batch_candidates=engine.batch_candidates,
                           engram=None if engine.engram is None else engine.engram.index_sha256,
                           engram_alpha=engine.engram_alpha)
            row = validate_trace(dict(schema=TRACE_SCHEMA, trace_kind="native", task_id=sha(prompt), source_sha=self.source_sha,
                                      snapshot_sha256=engine.snapshot_sha256, context_sha256=sha(canonical(context)),
                                      temperature=temperature, top_p=top_p, baseline_index=index,
                                      candidates=[dict(**f, passed=bool(g)) for f, g in zip(features, grades, strict=True)]))
            line = canonical(row) + b"\n"
            if len(line) > MAX_LINE or (self.log.exists() and self.log.stat().st_size + len(line) > MAX_LOG_BYTES):
                raise ValueError("replay log size limit")
            with self.log.open("ab") as out:
                out.write(line)
        return result
