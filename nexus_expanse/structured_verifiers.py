"""Pure bounded verifiers for assignment, table, and instruction responses."""

import csv
import io
import json
import math
import re

MAX_TEXT = 512
THINK_OPEN = b"<think>"
THINK_CLOSE = b"</think>"


def final_answer(raw):
    """Return the original continuation or the answer after a leading scratchpad."""
    if not raw.startswith(THINK_OPEN):
        return raw
    _, closed, answer = raw[len(THINK_OPEN):].partition(THINK_CLOSE)
    return answer.lstrip() if closed else None

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,31}\Z")
MARKDOWN_RULE = re.compile(r":?-{3,}:?\Z")
BULLET = re.compile(r"^[ \t]*[-*+] +\S")


def _delimited_grammar(separator):
    field = rf'(?:"(?:[^"]|"")*"|[^"{separator}\r\n]*)'
    row = rf"{field}(?:{separator}{field})*"
    return re.compile(rf"{row}(?:\r?\n{row})*")


DELIMITED = {"csv": (",", _delimited_grammar(",")), "tsv": ("\t", _delimited_grammar("\t"))}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def strict_json(raw):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_constant)


def _text(raw):
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_TEXT:
        raise ValueError("expected a bounded byte continuation")
    text = raw.decode("utf-8").replace("\r\n", "\n")
    if any((ord(ch) < 32 and ch not in "\n\t") or ord(ch) == 127 for ch in text):
        raise ValueError("unexpected control character")
    text = text.rstrip("\n")
    if not text.strip():
        raise ValueError("empty continuation")
    return text


def _check_report(checks):
    passed = sum(checks)
    return passed == len(checks), passed, len(checks), None


def _scalar(value):
    if type(value) is str and len(value) <= 256:
        return value
    if value is None or type(value) is bool or (type(value) is int and abs(value) <= 2**53):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    raise ValueError("expected a bounded scalar value")


def _typed(value):
    return type(value), _scalar(value)


def _plain(value):
    return value if type(value) is str else json.dumps(value, ensure_ascii=False, allow_nan=False)


def logic_csp(spec):
    if type(spec) is not dict or set(spec) != {"variables", "constraints"}:
        raise ValueError("CSP requires variables and constraints")
    source, clauses = spec["variables"], spec["constraints"]
    if type(source) is not dict or not 1 <= len(source) <= 32 or type(clauses) is not list or not 1 <= len(clauses) <= 64:
        raise ValueError("CSP requires 1..32 variables and 1..64 constraints")
    domains, literals = {}, {}
    for key, values in source.items():
        if type(key) is not str or not NAME.fullmatch(key) or type(values) is not list or not 1 <= len(values) <= 32:
            raise ValueError("invalid CSP variable or domain")
        domains[key] = {_typed(x) for x in values}
        if len(domains[key]) != len(values):
            raise ValueError("duplicate CSP domain value")
        literals[key] = {}
        for value in values:
            literals[key].setdefault(_plain(value), []).append(value)

    def variable(name):
        if type(name) is not str or name not in domains:
            raise ValueError("unknown CSP variable")
        return name

    remaining = 64

    def prepare(clause, depth=0):
        nonlocal remaining
        remaining -= 1
        if remaining < 0 or depth > 4 or type(clause) is not dict:
            raise ValueError("CSP constraint bounds exceeded")
        op = clause.get("type")
        keys = set(clause)
        if op == "all_different" and keys == {"type", "variables"}:
            group = clause["variables"]
            if type(group) is not list or not 2 <= len(group) <= len(domains):
                raise ValueError("all_different requires distinct variables")
            names = tuple(map(variable, group))
            if len(set(names)) != len(names):
                raise ValueError("all_different requires distinct variables")
            return lambda assignment: len({_typed(assignment[n]) for n in names}) == len(names)
        if op == "implies" and keys == {"type", "if", "then"}:
            premise, consequence = (prepare(clause[key], depth + 1) for key in ("if", "then"))
            return lambda assignment: not premise(assignment) or consequence(assignment)
        if op in ("equals", "not_equals") and keys in ({"type", "left", "right"}, {"type", "left", "value"}):
            left = variable(clause["left"])
            if "right" in clause:
                right = variable(clause["right"])
                def compare(assignment):
                    return _typed(assignment[left]) == _typed(assignment[right])
            else:
                value = _typed(clause["value"])
                def compare(assignment):
                    return _typed(assignment[left]) == value
            return lambda assignment: compare(assignment) == (op == "equals")
        if op in ("before", "adjacent") and keys == {"type", "left", "right"}:
            left, right = variable(clause["left"]), variable(clause["right"])
            if any(kind is not int for kind, _ in domains[left] | domains[right]):
                raise ValueError("ordering constraints require integer positions")
            if op == "before":
                return lambda assignment: assignment[left] < assignment[right]
            return lambda assignment: abs(assignment[left] - assignment[right]) == 1
        raise ValueError("unsupported or malformed CSP constraint")

    checks = tuple(map(prepare, clauses))

    def verify(raw):
        try:
            text = _text(raw).strip()
            if text.startswith("{"):
                assignment = strict_json(text)
            else:
                assignment = {}
                for item in re.split(r"[,\n]", text):
                    key, sep, token = item.partition("=")
                    key, token = key.strip(), token.strip()
                    options = literals.get(key, {}).get(token, ())
                    if not sep or key in assignment or len(options) != 1:
                        raise ValueError("invalid or ambiguous assignment token")
                    assignment[key] = options[0]
            if (type(assignment) is not dict or set(assignment) != set(domains)
                    or any(_typed(value) not in domains[key] for key, value in assignment.items())):
                raise ValueError("assignment must supply exactly one in-domain value per variable")
        except (ValueError, RecursionError) as exc:
            return False, 0, len(checks), str(exc)
        return _check_report([check(assignment) for check in checks])

    return verify


def _markdown_row(line):
    body = line.strip()
    if not body or "|" not in body:
        raise ValueError("expected a Markdown table row")
    raw = re.split(r"(?<!\\)\|", body)
    if raw[0] == "":
        raw.pop(0)
    if raw and raw[-1] == "":
        raw.pop()
    return [v.strip().replace(r"\|", "|") for v in raw]


def parse_table(text, target):
    """Read headers and typed rows for supported table formats."""
    if target in ("json", "jsonl"):
        data = strict_json(text) if target == "json" else [strict_json(line) for line in text.splitlines()]
        if type(data) is dict and data and all(key.isdecimal() for key in data):
            data = list(data.values())
        if type(data) is list and data and all(type(row) is dict for row in data):
            columns = list(data[0])
            if any(list(row) != columns for row in data):
                raise ValueError("inconsistent JSON table columns")
            return columns, [list(row.values()) for row in data]
        if type(data) is dict and set(data) == {"columns", "rows"}:
            return data["columns"], data["rows"]
        raise ValueError("expected a JSON table")
    if target in DELIMITED:
        separator, grammar = DELIMITED[target]
        if not grammar.fullmatch(text):
            raise ValueError("invalid delimited table quoting")
        rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=separator, strict=True))
        if not rows:
            raise ValueError("missing table headers")
        return rows[0], rows[1:]
    if target == "markdown":
        headings, *body = [_markdown_row(line) for line in text.split("\n")]
        if not body or len(body[0]) != len(headings) or not all(MARKDOWN_RULE.fullmatch(rule) for rule in body[0]):
            raise ValueError("missing or malformed Markdown delimiter row")
        return headings, body[1:]
    raise ValueError("unknown table format")


def _shape(columns, rows):
    if (type(columns) is not list or not 1 <= len(columns) <= 32
            or any(type(c) is not str or not c or len(c) > 128 for c in columns) or len(set(columns)) != len(columns)
            or type(rows) is not list or len(rows) > 128
            or any(type(row) is not list or len(row) != len(columns) for row in rows)):
        raise ValueError("invalid table shape")
    return tuple(columns), tuple(tuple(_scalar(value) for value in row) for row in rows)


def table_format(spec):
    if type(spec) is not dict or set(spec) != {"format", "columns", "rows"}:
        raise ValueError("table requires format, columns, and rows")
    target = spec["format"]
    if type(target) is not str or target not in ("json", "jsonl", "csv", "tsv", "markdown"):
        raise ValueError("unknown table format")
    headers, expected = _shape(spec["columns"], spec["rows"])
    convert = _typed if target in ("json", "jsonl") else _plain
    expected = tuple(tuple(map(convert, row)) for row in expected)

    def verify(raw):
        try:
            columns, rows = _shape(*parse_table(_text(raw), target))
            if target in ("json", "jsonl"):
                rows = tuple(tuple(map(_typed, row)) for row in rows)
        except (ValueError, csv.Error, RecursionError) as exc:
            return False, 0, len(expected) + 2, str(exc)
        checks = [headers == columns, len(rows) == len(expected)]
        checks.extend(i < len(rows) and row == rows[i] for i, row in enumerate(expected))
        return _check_report(checks)

    return verify


def instruction_constraints(spec):
    integers = {"min_words", "max_words", "exact_lines", "bullet_count"}
    strings = {"must_start_with", "must_end_with"}
    lists = {"required_substrings", "forbidden_substrings"}
    if type(spec) is not dict or not spec or set(spec) - (integers | strings | lists):
        raise ValueError("expected supported instruction constraints")
    checks = []
    for key, value in spec.items():
        if key in integers:
            if type(value) is not int or not 0 <= value <= MAX_TEXT:
                raise ValueError("expected a bounded nonnegative instruction count")
            checks.append((key, value))
        elif key in strings:
            if type(value) is not str or not 1 <= len(value) <= MAX_TEXT:
                raise ValueError("expected a nonempty instruction string")
            checks.append((key, value))
        else:
            if type(value) is not list or not 1 <= len(value) <= 32 or any(type(v) is not str or not v or len(v) > MAX_TEXT for v in value):
                raise ValueError("expected bounded nonempty instruction substrings")
            checks.extend((key, v) for v in value)
    if spec.get("min_words", 0) > spec.get("max_words", MAX_TEXT):
        raise ValueError("minimum word count exceeds maximum")

    def verify(raw):
        try:
            text = _text(raw)
        except ValueError as exc:
            return False, 0, len(checks), str(exc)
        lines = text.split("\n")
        words = len(text.split())
        bullets = sum(bool(BULLET.match(line)) for line in lines)
        predicates = {"min_words": lambda n: words >= n, "max_words": lambda n: words <= n,
                      "exact_lines": lambda n: len(lines) == n, "bullet_count": lambda n: bullets == n,
                      "must_start_with": text.startswith, "must_end_with": text.endswith,
                      "required_substrings": lambda s: s in text, "forbidden_substrings": lambda s: s not in text}
        return _check_report([predicates[key](value) for key, value in checks])

    return verify


STRUCTURED = {"logic_csp": logic_csp, "table_format": table_format, "instruction_constraints": instruction_constraints}


def ifeval_instructions(ids, arguments):
    """Bind the deterministic subset of legacy IFEval instruction IDs."""
    if type(ids) is not list or not 1 <= len(ids) <= 32 or type(arguments) is not list or len(ids) != len(arguments):
        raise ValueError("expected parallel instruction_id_list and kwargs")
    checks = tuple(_ifeval_check(name, args) for name, args in zip(ids, arguments, strict=True))

    def verify(raw):
        try:
            text = _text(raw)
        except ValueError as exc:
            return False, 0, len(checks), str(exc)
        return _check_report([check(text) for check in checks])

    return verify


def _ifeval_json(text):
    fence = re.fullmatch(r"```(?:json)?[ \t]*\n(.*?)\n```", text.strip(), re.S | re.I)
    try:
        strict_json(fence[1] if fence else text)
    except (ValueError, RecursionError):
        return False
    return True


def _english_case(text, *, upper):
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and all(ch.isascii() and (ch.isupper() if upper else ch.islower()) for ch in letters)


IFEVAL_NO_ARGS = {
    "startend:quotation": lambda text: re.fullmatch(r'"[\s\S]*"', text.strip()) is not None,
    "detectable_format:title": lambda text: any(part.strip() for part in re.findall(r"<<([^<>\n]+)>>", text)),
    "detectable_format:json_format": _ifeval_json,
    "punctuation:no_comma": lambda text: "," not in text,
    "change_case:english_capital": lambda text: _english_case(text, upper=True),
    "change_case:english_lowercase": lambda text: _english_case(text, upper=False),
}


def _ifeval_check(name, args):
    if args is None:
        args = {}
    if type(name) is not str or type(args) is not dict:
        raise ValueError("invalid instruction ID or arguments")
    # Hub struct columns include null fields belonging to other instruction IDs.
    args = {key: value for key, value in args.items() if value is not None}
    if not args and name in IFEVAL_NO_ARGS:
        return IFEVAL_NO_ARGS[name]

    def count(key):
        value = args.get(key)
        if type(value) is not int or not 0 <= value <= MAX_TEXT:
            raise ValueError(f"invalid {key} for {name}")
        return value

    def compare(actual, expected):
        if args["relation"] == "at least":
            return actual >= expected
        if args["relation"] == "less than":
            return actual < expected
        return actual == expected

    def keywords(values):
        if (type(values) is not list or not 1 <= len(values) <= 32
                or any(type(v) is not str or not 1 <= len(v) <= 128
                       or not re.fullmatch(r"[\w '-]+", v) or not v.strip() for v in values)):
            raise ValueError(f"invalid literal keywords for {name}")
        return [re.escape(value) for value in values]

    if name == "length_constraints:number_words" and args.keys() == {"num_words", "relation"}:
        bound = count("num_words")
        if args["relation"] not in ("at least", "less than", "exactly"):
            raise ValueError("uncovered word count relation")
        return lambda text: compare(len(re.findall(r"\w+", text)), bound)
    if name == "detectable_format:number_bullet_lists" and args.keys() == {"num_bullets"}:
        bound = count("num_bullets")
        return lambda text: len(re.findall(r"^\s*\*[^*].*$|^\s*-.*$", text, flags=re.M)) == bound
    if name == "length_constraints:number_paragraphs" and args.keys() == {"num_paragraphs"}:
        bound = count("num_paragraphs")

        def paragraphs(text):
            parts = text.strip().removeprefix("***").removesuffix("***").split("***")
            return len(parts) == bound and all(part.strip() for part in parts)

        return paragraphs
    if name == "keywords:existence" and args.keys() == {"keywords"}:
        patterns = keywords(args["keywords"])
        return lambda text: all(re.search(word, text, flags=re.I) for word in patterns)
    if name == "keywords:forbidden_words" and args.keys() == {"forbidden_words"}:
        patterns = keywords(args["forbidden_words"])
        return lambda text: not any(re.search(rf"\b{word}\b", text, flags=re.I) for word in patterns)
    if name == "keywords:frequency" and args.keys() == {"keyword", "frequency", "relation"}:
        pattern, = keywords([args["keyword"]])
        bound = count("frequency")
        if args["relation"] not in ("at least", "less than", "exactly"):
            raise ValueError("uncovered keyword frequency relation")
        return lambda text: compare(len(re.findall(pattern, text, flags=re.I)), bound)
    if name == "startend:end_checker" and args.keys() == {"end_phrase"}:
        phrase = args["end_phrase"]
        if type(phrase) is not str or not 1 <= len(phrase.strip()) <= MAX_TEXT:
            raise ValueError("invalid end phrase")
        return lambda text: text.rstrip().endswith(phrase)
    if name == "detectable_content:postscript" and args.keys() == {"postscript_marker"}:
        marker = args["postscript_marker"]
        if type(marker) is not str or not 1 <= len(marker.strip()) <= 64:
            raise ValueError("invalid postscript marker")
        pattern = re.compile(rf"(?<!\w){re.escape(marker.strip())}", re.I)
        return lambda text: pattern.search(text) is not None
    if name == "length_constraints:number_sentences" and args.keys() == {"num_sentences", "relation"}:
        bound = count("num_sentences")
        if args["relation"] not in ("at least", "less than", "exactly"):
            raise ValueError("uncovered sentence count relation")

        def sentences(text):
            parts = re.split(r"""[.!?]+['"]*(?:\s+|$)""", text)
            return compare(sum(bool(re.search(r"\w", part)) for part in parts), bound)

        return sentences
    if name == "detectable_format:multiple_sections" and args.keys() == {"section_spliter", "num_sections"}:
        splitter = args["section_spliter"]
        if type(splitter) is not str or not 1 <= len(splitter.strip()) <= 64:
            raise ValueError("invalid section splitter")
        bound = count("num_sections")
        pattern = re.compile(rf"^[ \t]*(?:#{{1,6}}[ \t]+)?{re.escape(splitter.strip())}[ \t]*[0-9]+\b", re.M)
        return lambda text: len(pattern.findall(text)) >= bound
    if name == "length_constraints:nth_paragraph_first_word" and args.keys() == {"num_paragraphs", "nth_paragraph", "first_word"}:
        bound, index = count("num_paragraphs"), count("nth_paragraph")
        first = args["first_word"]
        if not 1 <= index <= bound or type(first) is not str or not re.fullmatch(r"\w{1,128}", first):
            raise ValueError("invalid paragraph index or first word")

        def first_word(text):
            parts = re.split(r"\n(?:[ \t]*\n)+", text.strip())
            if len(parts) != bound:
                return False
            match = re.match(r"""[ \t'"]*(\w+)""", parts[index - 1])
            return match is not None and match[1].casefold() == first.casefold()

        return first_word
    if name == "detectable_format:number_highlighted_sections" and args.keys() == {"num_highlights"}:
        bound = count("num_highlights")
        return lambda text: sum(bool(part.strip()) for _, part in re.findall(
            r"(?<!\*)(\*{1,2})([^*\n]+)\1(?!\*)", text)) >= bound
    if name == "detectable_content:number_placeholders" and args.keys() == {"num_placeholders"}:
        bound = count("num_placeholders")
        return lambda text: sum(bool(part.strip()) for part in re.findall(r"\[([^\[\]\n]+)\]", text)) >= bound
    if name == "combination:repeat_prompt" and args.keys() == {"prompt_to_repeat"}:
        prompt = args["prompt_to_repeat"]
        if type(prompt) is not str or not 1 <= len(prompt.strip().encode("utf-8")) <= MAX_TEXT:
            raise ValueError("invalid prompt to repeat")
        return lambda text: text.lstrip().casefold().startswith(prompt.strip().casefold())
    raise ValueError(f"uncovered instruction ID or arguments: {name}")
