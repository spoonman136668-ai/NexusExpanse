"""Export a seeded, revision-pinned evaluation ladder pack from Hugging Face."""

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.dev_artifacts import publish_bundle
from nexus_expanse.corpus_firewall import check_windows, exclusion_receipt, load_exclusions
from nexus_expanse.eval_ladder import CHOICES, SUITES, pack_from_rows
from nexus_expanse.livebench_eval import CATEGORIES, MAX_JSONL_LINE
from nexus_expanse.verified_search import MAX_CASE_BYTES, MAX_CASES
from scripts.fetch_livebench_jsonl import normalize_row


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    split: str = "test"
    config: str | None = None
    columns: tuple[str, ...] = ()


SOURCES = {
    "gsm8k": Source("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", config="main"),
    "math500": Source("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be"),
    "humaneval": Source("openai/openai_humaneval", "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544"),
    "gpqa_diamond": Source("Idavidrein/gpqa", "83022cefff930aea54f654c0b282e74b9eeda5c6",
                          split="train", config="gpqa_diamond"),
    "hle_diamond_text": Source("cais/hle-diamond", "04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23",
                               columns=("id", "question", "image", "answer", "answer_type", "rationale")),
    "livebench/math": Source("livebench/math", "bb66571c8ccf32d3df9e6f48b920d3770ff4aacb"),
    "livebench/coding": Source("livebench/coding", "a958549fdd8aa57be0a3fafe7b205ffc160ed5f4",
                               columns=("question_id", "category", "turns", "task", "release_date",
                                        "livebench_release_date", "livebench_removal_date", "remainder",
                                        "solution", "partial_solution")),
    "livebench/reasoning": Source("livebench/reasoning", "6fc6498a5dfba553f69f4413feabade1f1a2d384"),
    "livebench/data_analysis": Source("livebench/data_analysis", "31b9661ff678df9958e2f7fa228427f4c858c1a1"),
    "livebench/instruction_following": Source("livebench/instruction_following", "0868379c4b5cf62aeacaf8be4f08fced815c81bb"),
}


GDPVAL = Source("openai/gdpval", "11e7900cdcac61bc4daf59e65feb238acda98fbf", split="train", config="default")
GDPVAL_FIELDS = ("reference_files", "reference_file_urls", "reference_file_hf_uris",
                 "deliverable_files", "deliverable_file_urls", "deliverable_file_hf_uris")


GATED_SUITES = ("gpqa_diamond", "hle_diamond_text")


def _line(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _text(row, field):
    value = row.get(field)
    if type(value) is not str or not value.strip():
        raise ValueError(f"missing dataset field {field}")
    return value


def _rank(seed, *parts):
    return hashlib.sha256(_line((seed, *parts))).digest()


def _check_cases(source):
    """Translate complete candidate/literal equality suites without executing Python."""
    if len(source.encode("utf-8")) > MAX_CASE_BYTES:
        return []
    try:
        module = ast.parse(source)
        check, = [node for node in module.body if isinstance(node, ast.FunctionDef)]
        if (check.name != "check" or check.decorator_list or len(check.args.args) != 1 or check.args.defaults
                or check.args.posonlyargs or check.args.kwonlyargs or check.args.vararg or check.args.kwarg):
            return []
        # Official tests can include attribution metadata. Other module-level
        # code and helpers would change the semantics of the assertions.
        for node in module.body:
            if node is check:
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and type(node.value.value) is str:
                continue
            if (not isinstance(node, ast.Assign) or len(node.targets) != 1
                    or not isinstance(node.targets[0], ast.Name) or node.targets[0].id != "METADATA"
                    or type(ast.literal_eval(node.value)) is not dict):
                return []
        candidate = check.args.args[0].arg
        cases = []
        for item in check.body:
            if (item is check.body[0] and isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant)
                    and type(item.value.value) is str):
                continue
            if not isinstance(item, ast.Assert) or not isinstance(item.test, ast.Compare):
                return []
            test = item.test
            if len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq):
                return []
            call = test.left
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name)
                    or call.func.id != candidate or call.keywords):
                return []
            cases.append(dict(args=[ast.literal_eval(arg) for arg in call.args],
                              expected=ast.literal_eval(test.comparators[0])))
        if 1 <= len(cases) <= MAX_CASES:
            # JSON round trips must preserve verifier values and their types.
            if json.loads(_line(cases)) == cases:
                return cases
    except (SyntaxError, TypeError, ValueError, RecursionError, OverflowError):
        pass
    return []


def _human_prompt(prompt, entry):
    try:
        body = ast.parse(prompt).body
        fn, = [node for node in body if isinstance(node, ast.FunctionDef) and node.name == entry]
    except (SyntaxError, ValueError, RecursionError):
        return None
    args = fn.args
    if (fn.decorator_list or args.posonlyargs or args.defaults or args.kwonlyargs or args.vararg or args.kwarg):
        return None
    names = ", ".join(arg.arg for arg in args.args)
    return prompt.rstrip() + f"\n\n# Complete with one return expression.\ndef {entry}({names}):\n    "


def normalize_gdpval(row):
    key = _text(row, "task_id")
    result = dict(suite="gdpval_public", mode="external_rubric", id=key, task_id=key,
                  prompt=_text(row, "prompt"), sector=_text(row, "sector"),
                  occupation=_text(row, "occupation"), revision=GDPVAL.revision)
    for name in GDPVAL_FIELDS:
        files = row.get(name, [])
        if type(files) is not list or any(type(file) is not str or not file for file in files):
            raise ValueError(f"invalid GDPval file metadata: {name}")
        result[name] = files
    for name in ("rubric_pretty", "rubric_json"):
        value = row.get(name)
        if value is not None and type(value) is not str:
            raise ValueError(f"invalid GDPval rubric field: {name}")
        if value is not None:
            result[name] = value
    return result


def select_gdpval(rows, limit, *, seed, blocked, filtered):
    if type(limit) is not int or not 1 <= limit <= 220:
        raise ValueError("GDPval export limit must be in 1..220")
    seen, selected = set(), []
    for source in rows:
        row = normalize_gdpval(source)
        key = row["id"]
        if key in seen:
            raise ValueError("duplicate upstream GDPval identifier")
        seen.add(key)
        encoded = _line(row)
        if len(encoded) > MAX_JSONL_LINE:
            filtered["gdpval_oversized"] += 1
            continue
        parts = [value.encode() for value in row.values() if type(value) is str]
        parts.extend(value.encode() for name in GDPVAL_FIELDS for value in row[name])
        try:
            check_windows(blocked, encoded, *parts)
        except ValueError:
            filtered["gdpval_overlap"] += 1
            continue
        selected.append((_rank(seed, "gdpval_public", key), key, row))
    return [row for _, _, row in sorted(selected)[:limit]]


def _normalize(name, row, seed):
    if name.startswith("livebench/"):
        category = name.split("/", 1)[1]
        return dict(suite="livebench", **normalize_row(category, row)), category
    if name == "humaneval":
        prompt = _text(row, "prompt")
        entry = _text(row, "entry_point")
        source = _text(row, "test")
        converted = _human_prompt(prompt, entry)
        return dict(suite=name, id=_text(row, "task_id"), prompt=converted or prompt, task_prompt=prompt,
                    solution=_text(row, "canonical_solution"), test_source=source,
                    tests=_check_cases(source) if converted else []), name
    if name == "hle_diamond_text":
        if any(row.get(field) for field in ("image", "image_preview", "rationale_image")):
            return None, "multimodal"
        category = re.sub(r"[^a-z]", "", _text(row, "answer_type").lower())
        answer_type = {"shortanswer": "short_answer", "exactmatch": "short_answer",
                       "multiplechoice": "multiple_choice"}.get(category)
        if answer_type is None:
            return None, "unknown_answer_type"
        return dict(suite=name, id=_text(row, "id"), prompt=_text(row, "question"),
                    answer=_text(row, "answer"), answer_type=answer_type, reasoning=row.get("rationale")), answer_type
    if name == "gpqa_diamond":
        question = _text(row, "Question")
        options = [_text(row, "Correct Answer"), *(_text(row, f"Incorrect Answer {n}") for n in range(1, 4))]
        key = str(row.get("Record ID") or hashlib.sha256(question.encode()).hexdigest())
        order = sorted(range(len(options)), key=lambda index: _rank(seed, name, key, index))
        choices = [options[index] for index in order]
        prompt = question + "\n\n" + "\n".join(f"{label}. {option}" for label, option in zip(CHOICES, choices, strict=True))
        return dict(suite=name, id=key, prompt=prompt + "\n\nAnswer with one option letter.",
                    task_prompt=question, choices=choices, answer=CHOICES[order.index(0)],
                    solution=row.get("Explanation")), name
    if name == "math500":
        return dict(suite=name, id=_text(row, "unique_id"), prompt=_text(row, "problem"),
                    answer=_text(row, "answer"), solution=_text(row, "solution")), name
    question = _text(row, "question")
    solution = _text(row, "answer")
    answer = solution.rpartition("####")[2].strip()
    return dict(suite=name, id=hashlib.sha256(question.encode()).hexdigest(),
                prompt=question, answer=answer, solution=solution), name


def _select(groups, count):
    positions = dict.fromkeys(groups, 0)
    rows = []
    while len(rows) < count:
        previous = len(rows)
        for group, ranked in groups.items():
            index = positions[group]
            if index < len(ranked):
                rows.append(ranked[index][-1])
                positions[group] += 1
            if len(rows) == count:
                break
        if len(rows) == previous:
            break
    return rows


def write_export(out, sources, *, per_suite, seed=42, skip_gated=False,
                 gdpval_limit=None, exclude_jsonl=(), gdpval_only=False):
    if type(per_suite) is not int or per_suite < 1:
        raise ValueError("--per-suite must be positive")
    skipped = GATED_SUITES if skip_gated else ()
    groups = {} if gdpval_only else {suite: {} for suite in SUITES if suite not in skipped}
    selected_sources = {} if gdpval_only else {name: source for name, source in SOURCES.items() if name not in skipped}
    seen, filtered = set(), Counter()
    for name in selected_sources:
        for source in sources[name]:
            row, group = _normalize(name, source, seed)
            if row is None:
                filtered[group] += 1
                continue
            suite = row["suite"]
            key = row.get("id", row.get("question_id"))
            if (suite, key) in seen:
                raise ValueError(f"duplicate upstream identifier in {suite}: {key}")
            seen.add((suite, key))
            if len(_line(row)) > MAX_JSONL_LINE:
                filtered["oversized"] += 1
                continue
            pack = pack_from_rows([row])
            groups[suite].setdefault(group, []).append((not pack.tasks, _rank(seed, suite, key), key, row))
    data, stats = bytearray(), {}
    for suite, strata in groups.items():
        group_order = CATEGORIES if suite == "livebench" else sorted(strata)
        ordered = {group: sorted(strata[group]) for group in group_order if group in strata}
        selected = _select(ordered, per_suite)
        if len(selected) != per_suite:
            raise ValueError(f"{suite} has only {len(selected)} rows for --per-suite {per_suite}")
        data.extend(b"".join(map(_line, selected)))
        pack = pack_from_rows(selected)
        stats[suite] = dict(rows=len(selected), gradeable=len(pack.tasks), unsupported=len(pack.unsupported),
                            strata=dict(Counter(row.get("category", row.get("answer_type", suite)) for row in selected)))
    extension = gdpval_limit is not None or gdpval_only
    if exclude_jsonl and not extension:
        raise ValueError("GDPval exclusion requires a GDPval export")
    exclusion = None
    if extension:
        blocked, excluded_sources = load_exclusions(exclude_jsonl)
        selected = select_gdpval(sources["gdpval_public"], gdpval_limit if gdpval_limit is not None else 220,
                                 seed=seed, blocked=blocked, filtered=filtered)
        if not selected:
            raise ValueError("GDPval export contains no eligible rows")
        if blocked:
            check_windows(blocked, b"".join(map(_line, selected)))
        data.extend(b"".join(map(_line, selected)))
        stats["gdpval_public"] = dict(rows=len(selected), gradeable=0, unsupported=len(selected),
                                     mode="external_rubric", strata=dict(Counter(row["occupation"] for row in selected)))
        selected_sources["gdpval_public"] = GDPVAL
        exclusion = exclusion_receipt(excluded_sources)
    out = Path(out)
    manifest = dict(schema="nexus-eval-ladder-pack-v1", file=out.name, bytes=len(data), rows=sum(suite["rows"] for suite in stats.values()),
                    sha256=hashlib.sha256(data).hexdigest(), seed=seed, per_suite=per_suite, suites=stats,
                    filtered=dict(filtered),
                    sources={name: dict(repo=source.repo, revision=source.revision, split=source.split,
                                        config=source.config) for name, source in selected_sources.items()})
    if exclusion is not None:
        manifest.update(gdpval_exclusion=exclusion, gdpval_shared_32_byte_windows=0)
    if skipped and not gdpval_only:
        manifest["skipped_gated_suites"] = list(skipped)
    publish_bundle(out.parent, {out.name: data}, out.name + ".manifest.json", manifest)
    return manifest


def fetch(out, *, per_suite, seed, skip_gated=False, gdpval_limit=None, exclude_jsonl=(), gdpval_only=False):
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ValueError("Hub export requires the optional datasets package") from exc
    sources = {}
    for name, source in (() if gdpval_only else SOURCES.items()):
        if skip_gated and name in GATED_SUITES:
            continue
        options = {"columns": list(source.columns)} if source.columns else {}
        sources[name] = load_dataset(source.repo, source.config, split=source.split, streaming=True,
                                     revision=source.revision, **options)
    if gdpval_limit is not None or gdpval_only:
        sources["gdpval_public"] = load_dataset(GDPVAL.repo, GDPVAL.config, split=GDPVAL.split,
                                               streaming=True, revision=GDPVAL.revision)
    return write_export(out, sources, per_suite=per_suite, seed=seed, skip_gated=skip_gated,
                        gdpval_limit=gdpval_limit, exclude_jsonl=exclude_jsonl, gdpval_only=gdpval_only)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-suite", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-gated", action="store_true", help="export only public suites")
    parser.add_argument("--include-gdpval", action="store_true", help="include the 220 public occupational tasks")
    parser.add_argument("--gdpval-limit", type=int)
    parser.add_argument("--gdpval-only", action="store_true", help="export the GDPval public rubric tasks alone")
    parser.add_argument("--exclude-jsonl", type=Path, action="append", default=[], help="exclude GDPval rows sharing raw byte windows")
    args = parser.parse_args(argv)
    try:
        if args.per_suite < 1:
            raise ValueError("--per-suite must be positive")
        limit = args.gdpval_limit if args.gdpval_limit is not None else (220 if args.include_gdpval else None)
        options = (dict(gdpval_limit=limit, exclude_jsonl=args.exclude_jsonl, gdpval_only=args.gdpval_only)
                   if limit is not None or args.gdpval_only or args.exclude_jsonl else {})
        manifest = fetch(args.out, per_suite=args.per_suite, seed=args.seed, skip_gated=args.skip_gated, **options)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, allow_nan=False))


if __name__ == "__main__":
    main()
