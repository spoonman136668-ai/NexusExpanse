"""Arithmetic evidence and logprob voting over candidate bytes alone."""

import ast
from fractions import Fraction
import math
import operator
import re

from nexus_expanse.structured_verifiers import MAX_TEXT, THINK_CLOSE, THINK_OPEN

NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+"
SPAN = r"[0-9.()+*/% \t-]+"
EQUATION = re.compile(rf"(?<![\w.])({SPAN})=({SPAN})(?!\w)")
GROUPED = re.compile(r"(?<![\d,])\d{1,3}(?:,\d{3})+(?![\d,])")
MULTIPLICATION = re.compile(r"(?<=[0-9)])\s*[xX]\s*(?=[0-9(])")
FINAL_PREFIX = re.compile(r"^(?:####\s*|(?:final\s+)?answer\s*[:=]\s*|(?:the\s+)?answer\s+is\s+)", re.I)
SCALAR = re.compile(rf"[+-]?(?:{NUMBER})(?:/[+-]?(?:{NUMBER}))?")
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

    def visit(node):
        kind = type(node)
        if kind is ast.Constant and type(node.value) in (int, float):
            token = ast.get_source_segment(source, node)
            if not re.fullmatch(NUMBER, token):
                raise ValueError("expected an ordinary decimal")
            value = Fraction(token)
        elif kind is ast.BinOp and type(node.op) in BINARY:
            value = Fraction(BINARY[type(node.op)](visit(node.left), visit(node.right)))
        elif kind is ast.UnaryOp and type(node.op) in UNARY:
            value = UNARY[type(node.op)](visit(node.operand))
        else:
            raise ValueError("unsupported arithmetic syntax")
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 128:
            raise ValueError("equation value exceeds its bounds")
        return value

    return visit(root)


def _answer_key(raw):
    text = raw.decode("utf-8").strip()
    if not text:
        return None
    text = FINAL_PREFIX.sub("", text.splitlines()[-1].strip())
    text = text.strip("$ \t").removesuffix(".").strip()
    boxed = re.fullmatch(r"\\(?:boxed|fbox)\{(.+)\}", text)
    if boxed:
        text = boxed[1]
    fraction = re.fullmatch(r"\\(?:frac|dfrac|tfrac)\{([^{}]+)\}\{([^{}]+)\}", text)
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


def inspect_candidate(raw):
    if not 1 <= len(raw) <= MAX_TEXT:
        return dict(correct_equations=0, false_equations=0, answer=None)
    raw = raw.lstrip()
    scratch = b""
    if raw.startswith(THINK_OPEN):
        scratch, close, raw = raw[len(THINK_OPEN):].partition(THINK_CLOSE)
        if not close or THINK_OPEN in scratch or THINK_OPEN in raw or THINK_CLOSE in raw:
            return dict(correct_equations=0, false_equations=0, answer=None)
    try:
        answer = _answer_key(raw)
        text = scratch.decode("utf-8").replace("×", "*").replace("−", "-")
    except UnicodeDecodeError:
        return dict(correct_equations=0, false_equations=0, answer=None)
    true = false = 0
    for line in text.splitlines():
        line = GROUPED.sub(lambda match: match[0].replace(",", ""), line)
        line = re.sub(r"^\s*[-*]\s+", "", line)
        line = MULTIPLICATION.sub("*", line)
        start = 0
        while match := EQUATION.search(line, start):
            left, right = match.groups()
            start = match.start(2) if line[match.end():].startswith("=") else match.end()
            right = right.rstrip().removesuffix(".")
            if not left.strip() or not right.strip():
                continue
            try:
                equal = _arithmetic(left) == _arithmetic(right)
            except (ArithmeticError, SyntaxError, ValueError):
                equal = False
            true += int(equal)
            false += int(not equal)
    return dict(correct_equations=true, false_equations=false, answer=answer)


def select_process(proposals):
    """Return an index and receipt without receiving any reference grader or answer."""
    scores = [inspect_candidate(raw) for raw, _ in proposals]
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
