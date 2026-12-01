"""Arithmetic evidence and logprob voting over candidate bytes alone."""

import ast
from fractions import Fraction
import math
import operator
import re

from nexus_expanse.structured_verifiers import MAX_TEXT, THINK_CLOSE, THINK_OPEN

NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+"
SPAN = r"[0-9.()+*/% \t-]+"
EQUATION = re.compile(rf"(?<![\w.^+*/%(-])({SPAN})=({SPAN})(?![\w^])")
GROUPED = re.compile(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,])")
MULTIPLICATION = re.compile(r"(?<=[0-9])[ \t]+[xX][ \t]+(?=[+-]?[0-9])")
LATEX_MULTIPLICATION = re.compile(r"\\(?:cdot|times)(?![a-zA-Z])")
ANSWER_MARKER = re.compile(r"\bthe\s+answer\s+is\s*:", re.I)
FINAL_PREFIX = re.compile(r"^(?:####\s*|(?:final\s+)?answer\s*[:=]\s*|(?:the\s+)?answer\s+is\s+)", re.I)
SCALAR = re.compile(rf"[+-]?(?:{NUMBER})(?:/[+-]?(?:{NUMBER}))?")
FRACTION = re.compile(rf"\\(?:frac|dfrac|tfrac)\s*\{{\s*([+-]?(?:{NUMBER}))\s*\}}\s*\{{\s*([+-]?(?:{NUMBER}))\s*\}}")
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
NUMERIC_BOX = re.compile(rf"\\(?:boxed|fbox)\s*\{{\s*([+-]?(?:{NUMBER}))\s*\}}")
REPAIR_BOX = re.compile(rf"\\(?:boxed|fbox)\s*\{{\s*({SCALAR.pattern})\s*\}}")
IMPLICIT_MULTIPLICATION = re.compile(r"\)[ \t]*\(")
REPAIR_SYMBOLS = re.compile(r"[×−$]")
BULLET = re.compile(r"^\s*[-*]\s+")
SYMBOLIC_LEFT = re.compile(r"(?<!\w)[a-zA-Z](?:_[0-9]+)?$|[})\]]$|\^\s*[+-]?[0-9]+$")
SYMBOLIC_RIGHT = re.compile(r"^[ \t]+[a-zA-Z](?!\w)")
ATTACHED_X = re.compile(r"[0-9][xX]$")
BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _arithmetic(source):
    source = source.strip().replace(",", "")
    if not source or len(source) > 96:
        raise ValueError("equation side exceeds its bounds")
    root = ast.parse(source, mode="eval").body
    if sum(1 for _ in ast.walk(root)) > 40:
        raise ValueError("equation has too many nodes")

    def visit(node, depth):
        if depth > 12:
            raise ValueError("equation has too many levels")
        kind = type(node)
        if kind is ast.Constant and type(node.value) in (int, float):
            token = ast.get_source_segment(source, node)
            if not re.fullmatch(NUMBER, token):
                raise ValueError("expected an ordinary decimal")
            value = Fraction(token)
        elif kind is ast.BinOp and type(node.op) in BINARY:
            value = Fraction(BINARY[type(node.op)](visit(node.left, depth + 1), visit(node.right, depth + 1)))
        elif kind is ast.UnaryOp and type(node.op) in UNARY:
            value = UNARY[type(node.op)](visit(node.operand, depth + 1))
        else:
            raise ValueError("unsupported arithmetic syntax")
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 128:
            raise ValueError("equation value exceeds its bounds")
        return value

    return visit(root, 0)


def _last_box(text):
    for match in reversed(tuple(BOX.finditer(text))):
        depth = 1
        for end in range(match.end(), len(text)):
            depth += (text[end] == "{") - (text[end] == "}")
            if depth == 0:
                return text[match.end():end]
    return None


def _final_text(text):
    text = text.strip()
    if not text:
        return ""
    markers = tuple(ANSWER_MARKER.finditer(text))
    if markers:
        text = text[markers[-1].end():].lstrip().partition("\n")[0]
    elif "####" in text:
        text = text.rpartition("####")[2].lstrip().partition("\n")[0]
    else:
        boxed = _last_box(text)
        text = boxed if boxed is not None else FINAL_PREFIX.sub("", text.splitlines()[-1].strip())
    return text.strip().removesuffix(".").strip("$ \t").strip().removesuffix(".").strip()


def _answer_key(text):
    if BOX.match(text):
        text = _last_box(text) or text
    fraction = FRACTION.fullmatch(text)
    if fraction:
        text = f"{fraction[1]}/{fraction[2]}"
    compact = "".join(text.replace("−", "-").split())
    if SCALAR.fullmatch(compact):
        try:
            numerator, div, denominator = compact.replace(",", "").partition("/")
            return str(Fraction(numerator) / Fraction(denominator) if div else Fraction(numerator))
        except (ValueError, ZeroDivisionError):
            pass
    return compact or None


def _candidate_text(raw):
    if not 1 <= len(raw) <= MAX_TEXT:
        return "", ""
    raw = raw.lstrip()
    scratch = b""
    if raw.startswith(THINK_OPEN):
        scratch, close, raw = raw[len(THINK_OPEN):].partition(THINK_CLOSE)
        if not close or THINK_OPEN in scratch or THINK_OPEN in raw or THINK_CLOSE in raw:
            return "", ""
    try:
        text = raw.decode("utf-8")
        return scratch.decode("utf-8") + "\n" + text, _final_text(text)
    except UnicodeDecodeError:
        return "", ""


def process_answer(raw):
    """Return the chosen surface answer for the downstream reference grader."""
    return _candidate_text(raw)[1].encode("utf-8")


def _equations(line):
    start = 0
    while match := EQUATION.search(line, start):
        left, right = match.groups()
        start = match.start(2) if line[match.end():].startswith("=") else match.end()
        preceding = line[:match.start(1)]
        before = preceding.rstrip()
        left, right = left.strip(), right.strip().removesuffix(".")
        begin = match.start(2) + len(match[2]) - len(match[2].lstrip())
        if not left or not right or before.endswith(("^", "\\")) or ATTACHED_X.search(before):
            continue
        if left[0] in "+-*/%" and (
            SYMBOLIC_LEFT.search(before)
            or (preceding[-1:].isalnum() or left[1:2].isspace() and before[-1:].isalnum())
        ):
            continue
        trailing = line[match.end():]
        if trailing.startswith(("^", ".")) or SYMBOLIC_RIGHT.match(trailing):
            continue
        yield begin, begin + len(right), left, right


def _mapped_sub(pattern, replacement, text, spans):
    """Keep the original source span of every normalized character."""
    pieces, mapped = [], []
    offset = 0
    for match in pattern.finditer(text):
        start, end = match.span()
        pieces.append(text[offset:start])
        mapped.extend(spans[offset:start])
        value = replacement(match)
        pieces.append(value)
        mapped.extend([(spans[start][0], spans[end - 1][1])] * len(value))
        offset = end
    pieces.append(text[offset:])
    mapped.extend(spans[offset:])
    return "".join(pieces), mapped


def first_false_rhs(raw):
    """Return the RHS byte start, byte end, replacement, and required closing bytes."""
    if not 1 <= len(raw) <= MAX_TEXT:
        return None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    # Keep think delimiters from affecting equation boundaries while preserving offsets.
    text_for_scan = text
    for marker in (THINK_OPEN, THINK_CLOSE):
        text_for_scan = text_for_scan.replace(marker.decode("ascii"), " " * len(marker))
    offset = 0
    for line in text_for_scan.splitlines(keepends=True):
        original = text[offset:offset + len(line)]
        spans = [(i, i + 1) for i in range(len(line))]
        for pattern, replacement in (
            (REPAIR_SYMBOLS, lambda m: {"×": "*", "−": "-", "$": " "}[m[0]]),
            (LATEX_MULTIPLICATION, lambda _: "*"),
            (FRACTION, lambda m: f"({m[1]}/{m[2]})"),
            (GROUPED, lambda m: m[0].replace(",", "")),
            (BULLET, lambda _: ""),
            (MULTIPLICATION, lambda _: "*"),
            (IMPLICIT_MULTIPLICATION, lambda _: ")*("),
        ):
            line, spans = _mapped_sub(pattern, replacement, line, spans)
        boxes = {}
        for match in REPAIR_BOX.finditer(line):
            start, end = match.span(1)
            boxes[spans[start][0]] = (spans[end - 1][1], spans[match.end() - 1][1])
        # Unwrap boxes with the scalar's original span instead of the wrapper span.
        for match in reversed(tuple(REPAIR_BOX.finditer(line))):
            start, end = match.span(1)
            spans[match.start():match.end()] = spans[start:end]
            line = line[:match.start()] + match[1] + line[match.end():]
        for start, end, left, right in _equations(line):
            if not SCALAR.fullmatch(right) or end <= start:
                continue
            begin, finish = spans[start][0], spans[end - 1][1]
            before, after = original[:begin], original[finish:]
            # Avoid partial matches against symbolic or unsupported suffixes.
            if re.match(r"\s*(?:[$]?[A-Za-z](?![\w])|[_^]|[*/%]|[.,][0-9])", after):
                continue
            opener = before.rfind("<<")
            in_marker = opener > before.rfind(">>")
            marker = re.match(r"[ \t]*>>", after) if in_marker else None
            if begin in boxes and not in_marker:
                boxed_end, close_end = boxes[begin]
                if finish != boxed_end:
                    continue
                close = original[finish:close_end].encode("utf-8")
            elif in_marker:
                if not marker or "=" in before[opener:before.rfind("=")]:
                    continue
                close = marker[0].encode("utf-8")
            else:
                close = b""
            try:
                value = _arithmetic(left)
                equal = value == _arithmetic(right)
            except (SyntaxError, ValueError, ArithmeticError):
                continue
            if not equal:
                byte_start = len(text[:offset + begin].encode("utf-8"))
                byte_end = len(text[:offset + finish].encode("utf-8"))
                return byte_start, byte_end, str(value).encode("ascii"), close
        offset += len(original)
    return None


def inspect_candidate(raw, *, repair=False):
    text, answer = _candidate_text(raw)
    text = text.replace("×", "*").replace("−", "-").replace("$", " ")
    text = LATEX_MULTIPLICATION.sub("*", text)
    text = FRACTION.sub(r"(\1/\2)", text)
    text = (REPAIR_BOX if repair else NUMERIC_BOX).sub(r"\1", text)
    if repair:
        text = IMPLICIT_MULTIPLICATION.sub(")*(", text)
    true = false = 0
    seen = set()
    for line in text.splitlines():
        line = GROUPED.sub(lambda match: match[0].replace(",", ""), line)
        line = re.sub(r"^\s*[-*]\s+", "", line)
        line = MULTIPLICATION.sub("*", line)
        for _, _, left, right in _equations(line):
            equation = ("".join(left.split()), "".join(right.split()))
            if equation in seen:
                continue
            seen.add(equation)
            try:
                equal = _arithmetic(left) == _arithmetic(right)
            except (SyntaxError, ValueError):
                continue
            except ArithmeticError:
                equal = False
            true += int(equal)
            false += int(not equal)
    return dict(correct_equations=true, false_equations=false, answer=_answer_key(answer))


def select_process(proposals, *, repair=False):
    """Return an index and receipt without receiving any reference grader or answer."""
    scores = [inspect_candidate(raw, repair=repair) for raw, _ in proposals]
    eligible = [i for i, score in enumerate(scores) if score["answer"] is not None]
    if not eligible:
        choice = max(range(len(proposals)), key=lambda i: proposals[i][1])
        return choice, dict(selected_index=choice, eligible_indices=[], answers={}, candidates=scores)
    tiers = {i: (-scores[i]["false_equations"], bool(scores[i]["correct_equations"])) for i in eligible}
    highest = max(tiers.values())
    eligible = [i for i in eligible if tiers[i] == highest]
    peak = max(proposals[i][1] for i in eligible)
    answers = {}
    for i in eligible:
        key = scores[i]["answer"]
        weight = math.exp(proposals[i][1] - peak) if math.isfinite(peak) else float(proposals[i][1] == peak)
        answers[key] = answers.get(key, 0.0) + weight
    winner = max(answers, key=answers.__getitem__)
    choice = max((i for i in eligible if scores[i]["answer"] == winner), key=lambda i: proposals[i][1])
    return choice, dict(selected_index=choice, eligible_indices=eligible, answers=answers, candidates=scores)
