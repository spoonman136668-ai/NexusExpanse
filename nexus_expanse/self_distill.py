"""Harvest exact, independently re-verified byte traces from a frozen snapshot."""

from contextlib import closing
from dataclasses import dataclass
import hashlib
from itertools import chain
import json
import os
from pathlib import Path

from benchmarks.dev_artifacts import atomic_bytes
from nexus_expanse.eval_ladder import LadderPack, pack_from_rows
from nexus_expanse.livebench_eval import CATEGORIES, dev_records, iter_jsonl, suite_from_rows
from nexus_expanse.process_verifier import inspect_candidate, process_answer
from nexus_expanse.structured_verifiers import final_answer
from nexus_expanse.verified_search import MAX_OUTPUT, Verification, grade_process, ungraded_candidate, verification_input
from scripts.prepare_gpu_corpus import GRAM_BYTES, assert_disjoint, grams

DELIMITER = b"\n\n"
BUILTIN_TRAIN_SEED = 3601
POOL_PER_CATEGORY = {c: 24 if c == "math" else 4 for c in CATEGORIES}
HARVEST_SUITES = ("gsm8k", "math500", "humaneval", "livebench")


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def distillation_partitions(seed=BUILTIN_TRAIN_SEED):
    """Short local fixture prompts that can be checked at byte-window granularity."""
    partitions = dev_records(seed)
    for group in partitions:
        for index, (row, answer) in enumerate(group):
            category = row["category"]
            if category == "math":
                continue
            value = int(row["question_id"].rsplit("-", 1)[1])
            if category == "coding":
                op = "+" if value % 2 else "*"
                prompt = f"# x{op}{value}\ndef f(x):\n"
            elif category == "reasoning":
                prompt = f"Slots {value},{value+1}. A<B.\n"
            elif category == "data_analysis":
                target = row["spec"]["format"]
                prompt = f"{target} id,value {value},{value+1}\n"
                if target == "json":
                    answer = json.dumps([{"id":value,"value":value+1}], separators=(",", ":")).encode() + DELIMITER
            else:
                prompt = f"Two words: go then {value}.\n"
            group[index] = ({**row, "turns":[prompt]}, answer)
    return partitions


def train_task_rows(fit):
    used = dict.fromkeys(CATEGORIES, 0)
    rows = []
    for row, _ in fit:
        category = row["category"]
        if used[category] < POOL_PER_CATEGORY[category]:
            rows.append(row)
            used[category] += 1
    return rows


def builtin_train_suite():
    fit, _, _ = distillation_partitions()
    return suite_from_rows(train_task_rows(fit))


def load_harvest_tasks(path, *, code_repair=False):
    with closing(iter_jsonl(path)) as source:
        first = next(source, None)
        rows = source if first is None else chain((first,), source)
        if first is None or "suite" not in first:
            return suite_from_rows(rows)
        pack = pack_from_rows(rows, allow_think=True, code_repair=code_repair)
    tasks, unsupported = [], list(pack.unsupported)
    for suite, task in chain(pack.tasks, ((task.suite, task) for task in pack.agent_tasks)):
        if suite in HARVEST_SUITES:
            tasks.append((suite, task))
        else:
            unsupported.append(dict(suite=suite, id=task.id, reason="suite outside the harvest graders"))
    return LadderPack(tuple(tasks), tuple(unsupported))


@dataclass(frozen=True)
class Harvest:
    payload: bytes
    records: tuple[dict, ...]
    counts: dict
    rejected: tuple[dict, ...]
    unsupported: tuple[dict, ...]
    snapshot_sha256: str
    donor_forward_calls: int
    process: tuple[dict, ...] = ()
    code_repair: tuple[dict, ...] = ()
    pairs: tuple[dict, ...] = ()

    def report(self):
        report = dict(snapshot_sha256=self.snapshot_sha256, output_sha256=_sha(self.payload),
                    output_bytes=len(self.payload), accepted=len(self.records), rejected=len(self.rejected),
                    unsupported=list(self.unsupported), counts=self.counts, donor_forward_calls=self.donor_forward_calls)
        if self.process:
            report["process_verification"] = list(self.process)
        if self.code_repair:
            report["code_repair"] = list(self.code_repair)
        return report


def preference_pairs(task, candidates, verify, *, count, blocked, heldout_prompts=(), evaluation=None,
                     heldout_ids=(), math_task=False, process=False, repair=False, preserve_indent=False,
                     suite_name=None):
    """Compare independently re-graded responses to this training prompt."""
    if (task.prompt in heldout_prompts or (None, task.id) in heldout_ids or (suite_name, task.id) in heldout_ids
            or evaluation is not None and task.prompt in evaluation):
        return ()
    winners, losers, seen = [], [], set()
    for candidate in candidates:
        raw = candidate.raw
        if not raw or raw in seen:
            continue
        seen.add(raw)
        if blocked and any(gram in blocked for gram in grams(task.prompt + raw)):
            continue
        answer = raw if preserve_indent else verification_input(raw, task.stop)
        check = verify(process_answer(answer) if process else answer)
        if check.total_tests <= 0 or check.error in (
            "Python sandbox unavailable", "Python sandbox worker failed", "invalid Python sandbox receipt",
            "Python test request exceeds the sandbox limit",
        ):
            continue
        false_equations = math_task and inspect_candidate(answer, repair=repair)["false_equations"]
        if check.passed and check.passed_tests == check.total_tests and not false_equations:
            winners.append(raw)
        elif not check.passed or false_equations:
            losers.append(raw)
    task_id = task.id if suite_name is None else f"{suite_name}/{task.id}"
    rows = []
    for chosen in winners:
        for rejected in losers:
            rows.append(dict(task_id=task_id, prompt_hex=task.prompt.hex(),
                             chosen_hex=chosen.hex(), rejected_hex=rejected.hex()))
            if len(rows) == count:
                return tuple(rows)
    return tuple(rows)


def harvest_verified_traces(engine, suite, *, candidates=16, max_bytes=MAX_OUTPUT, seed=42, temperature=0.7,
                            top_p=0.9, blocked=None, process_verify=False, process_repair=False, max_repairs=2, replay=None,
                            code_repair=False, max_code_repairs=2, max_pairs_per_task=0,
                            pair_holdout_prompts=(), pair_holdout_ids=(), pair_evaluation=None):
    """Independently re-verify exact bytes before appending an eligible trace."""
    payload, records, rejected, process_reports = bytearray(), [], [], []
    code_reports, pairs = [], []
    ladder = isinstance(suite, LadderPack)
    tasks = suite.tasks if ladder else ((None, task) for task in suite.tasks)
    categories = (*HARVEST_SUITES[:3], *CATEGORIES) if ladder else CATEGORIES
    counts = {name: dict(accepted=0, rejected=0) for name in categories}
    decode = {"allow_think": True} if ladder else {}
    donor_calls = 0
    for index, (suite_name, task) in enumerate(tasks):
        def verify_legacy(raw):
            if task.mode == "arithmetic" and raw.partition(b"\n")[2].strip(b"\r\n"):
                return Verification(False, 0, 1, "arithmetic training traces cannot contain unchecked extra lines")
            return task.verify(raw)

        verify = task.verify if ladder else verify_legacy
        math_task = suite_name in ("gsm8k", "math500") or task.category == "math"
        repair = process_repair and math_task
        process = (process_verify or repair) and math_task
        options = dict(candidates=candidates, max_bytes=min(max_bytes, task.max_bytes),
                       stop_bytes=task.stop, seed=seed + 64 * index, temperature=temperature, top_p=top_p)
        if repair:
            options.update(process_repair=True, max_repairs=max_repairs)
        code = code_repair and task.mode == "python_fn"
        code_options = dict(code_repair=True, max_code_repairs=max_code_repairs) if code else {}
        if code and replay is None:
            from nexus_expanse.code_repair import run

            result = run(engine, task.prompt, verify, **options, allow_think=ladder, max_code_repairs=max_code_repairs)
        elif replay is None:
            result = engine.run(task.prompt, ungraded_candidate if process and not repair else verify,
                                **options, **({"allow_think": True} if process else decode))
            if process and not repair:
                result = grade_process(result, verify, task.stop)
        else:
            result = replay.run(engine, task.prompt, verify, **options, allow_think=ladder,
                                process=process, math_task=math_task, verifier_kind=task.mode, **code_options)
        donor_calls += result.donor_forward_calls
        if donor_calls:
            raise RuntimeError("verified harvesting cannot write results after a donor forward")
        if process:
            process_reports.append(dict(question_id=task.id, **result.process))
        if code:
            code_reports.append(dict(question_id=task.id, **result.process))
        if max_pairs_per_task:
            pairs.extend(preference_pairs(
                task, result.candidates, verify, count=max_pairs_per_task, blocked=blocked,
                heldout_prompts=pair_holdout_prompts, evaluation=pair_evaluation, math_task=math_task,
                heldout_ids=pair_holdout_ids, process=process, repair=repair, preserve_indent=code,
                suite_name=suite_name,
            ))
        if result.process is not None:
            proposals = ((result.process["selected_index"], result.selected),)
        else:
            proposals = enumerate(result.candidates if ladder else (result.selected,))
        for candidate_index, candidate in proposals:
            identity = dict(question_id=task.id, category=task.category)
            if ladder:
                identity.update(suite=suite_name, candidate=candidate_index)
            check = candidate.verification
            raw = candidate.raw
            answer = verification_input(raw, task.stop) if ladder and not code else raw
            if process:
                answer = process_answer(verification_input(raw, task.stop))
                if not ladder:
                    tail = final_answer(raw.lstrip())
                    if tail is None or tail.strip().partition(b"\n")[2].strip():
                        answer = b""
            if (check.passed is not True or check.total_tests <= 0 or check.passed_tests != check.total_tests
                    or verify(answer) != check):
                counts[task.category]["rejected"] += 1
                rejected.append(identity)
                continue
            trace = task.prompt + raw + DELIMITER
            if blocked and any(gram in blocked for gram in grams(bytes(payload[-(GRAM_BYTES - 1):]) + trace)):
                counts[task.category]["rejected"] += 1
                rejected.append(dict(**identity, reason="excluded"))
                continue
            records.append(dict(**identity, verifier=task.mode, offset=len(payload), length=len(trace),
                                prompt_bytes=len(task.prompt), solution_bytes=len(raw),
                                trace_sha256=_sha(trace), solution_sha256=_sha(raw), logprob=candidate.logprob,
                                passed_tests=check.passed_tests, total_tests=check.total_tests))
            payload.extend(trace)
            counts[task.category]["accepted"] += 1
    return Harvest(bytes(payload), tuple(records), counts, tuple(rejected), suite.unsupported,
                   engine.snapshot_sha256, donor_calls, tuple(process_reports), tuple(code_reports), tuple(pairs))


def write_harvest(harvest, out_bin, *, out_jsonl=None, evaluation=None, pairs_out=None):
    """Check held byte windows before writing immutable artifacts."""
    out_bin = Path(out_bin)
    audit = Path(out_jsonl) if out_jsonl is not None else None
    pair_path = Path(pairs_out) if pairs_out is not None else None
    outputs = tuple(p for p in (out_bin, audit, pair_path) if p is not None)
    resolved = [p.resolve() for p in outputs]
    reserved = {p.with_suffix(p.suffix + ".partial") for p in resolved}
    if len(set(resolved)) != len(outputs) or reserved.intersection(resolved):
        raise ValueError("harvest output paths must be distinct from each other and from their staging paths")
    for path in outputs:
        if os.path.lexists(path) or os.path.lexists(path.with_suffix(path.suffix + ".partial")):
            raise FileExistsError(path)
        if not path.parent.is_dir():
            raise FileNotFoundError(path.parent)
    if harvest.donor_forward_calls:
        raise ValueError("cannot write a harvest with donor forwards")
    if evaluation is not None:
        assert_disjoint((harvest.payload,), {"held-out evaluation": evaluation})
        if pair_path is not None:
            assert_disjoint((bytes.fromhex(row["prompt_hex"] + row[field])
                             for row in harvest.pairs for field in ("chosen_hex", "rejected_hex")),
                            {"held-out evaluation": evaluation})
    published = []
    try:
        if audit is not None:
            digest = _sha(harvest.payload)
            body = b"".join((json.dumps(dict(record, output_sha256=digest), allow_nan=False) + "\n").encode()
                            for record in harvest.records)
            atomic_bytes(audit, body)
            published.append((audit, audit.lstat()))
        if pair_path is not None:
            body = b"".join((json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n").encode()
                            for row in harvest.pairs)
            atomic_bytes(pair_path, body)
            published.append((pair_path, pair_path.lstat()))
        # Publish the binary last, after its companion artifacts.
        atomic_bytes(out_bin, harvest.payload)
    except BaseException:
        for path, identity in published:
            if path.exists() and os.path.samestat(identity, path.lstat()):
                path.unlink(missing_ok=True)
        raise
