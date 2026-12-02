"""Subprocess grading for bounded Python functions using plain-data AST interpretation."""

import ast
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

# Isolated Python does not add the script directory to its import path.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from agent_sandbox import BINARY, MAX_FILE, MAX_INT, MAX_ITEMS, NODES, _Python
else:
    from nexus_expanse.agent_sandbox import BINARY, MAX_FILE, MAX_INT, MAX_ITEMS, NODES, _Python

EXEC_TIMEOUT = 1.0
WINDOWS_TIMEOUT = 5.0
TIMEOUT = WINDOWS_TIMEOUT if os.name == "nt" else EXEC_TIMEOUT
MAX_STEPS = 12_000
MAX_REQUEST = 512 * 1024
REJECTED = "Python syntax is outside the bounded function subset"
MISMATCH = "Python result did not match the tests"
FUNCTION_NODES = (NODES - {ast.Assert}) | {
    ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.AugAssign, ast.Break, ast.Continue,
    ast.Set, ast.ListComp, ast.DictComp, ast.SetComp, ast.comprehension, ast.Pow, ast.keyword,
}
FUNCTIONS = {
    item.__name__: item for item in (len, range, abs, sum, min, max, sorted, enumerate,
                                     int, float, str, list, dict, set, tuple, zip, any, all)
}
METHODS = {
    list: {"append", "extend", "count", "index"},
    dict: {"get"},
    str: {"strip", "lower", "upper", "startswith", "endswith", "split", "count"},
}
ITERABLE = (str, list, tuple, dict, set, range)


class _Return(Exception):
    pass


class _Break(Exception):
    pass


class _Continue(Exception):
    pass


class _Timeout(Exception):
    pass


def _bounded(value):
    items, chars = MAX_ITEMS, MAX_FILE

    def walk(item, depth):
        nonlocal items, chars
        items -= 1
        if items < 0 or depth > 8:
            raise ValueError("Python value exceeds the sandbox limits")
        kind = type(item)
        if kind is str:
            chars -= len(item)
            if chars >= 0:
                return
        elif kind is int and abs(item) <= MAX_INT:
            return
        elif kind is float and math.isfinite(item) and abs(item) <= MAX_INT:
            return
        elif kind in (bool, type(None)):
            return
        elif kind is range and len(item) <= MAX_ITEMS and all(abs(v) <= MAX_INT for v in (item.start, item.stop, item.step)):
            return
        elif kind in (list, tuple, set, dict) and len(item) <= MAX_ITEMS:
            for entry in item:
                walk(entry, depth + 1)
                if kind is dict:
                    walk(item[entry], depth + 1)
            return
        raise ValueError("Python value exceeds the sandbox limits")

    walk(value, 0)
    return value


def _equal(a, b):
    if type(a) is not type(b):
        return False
    if type(a) is list:
        return len(a) == len(b) and all(_equal(x, y) for x, y in zip(a, b, strict=True))
    if type(a) is dict:
        return a.keys() == b.keys() and all(_equal(x, b[key]) for key, x in a.items())
    return a == b


class _Function(_Python):
    _value = staticmethod(_bounded)

    def __init__(self, bindings, *, deadline=None):
        # A function receives only its plain-data arguments and pure builtins.
        self.variables = bindings
        self.remaining = MAX_STEPS
        self.deadline = deadline

    def _budget(self):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise _Timeout()
        super()._budget()

    @staticmethod
    def _iterate(value):
        if type(value) not in ITERABLE or len(value) > MAX_ITEMS:
            raise ValueError("expected a bounded iterable")
        return value

    def _bind(self, target, value):
        if type(target) is ast.Name:
            self.variables[target.id] = self._value(value)
        elif type(target) in (ast.Tuple, ast.List):
            if type(value) not in (tuple, list) or len(target.elts) != len(value):
                raise ValueError("invalid sequence assignment")
            for element, item in zip(target.elts, value, strict=True):
                self._bind(element, item)
        elif type(target) is ast.Subscript:
            container, key = self._eval(target.value), self._eval(target.slice)
            if type(container) not in (dict, list) or isinstance(key, slice):
                raise ValueError("expected a local list or dict item")
            container[key] = value
            self._value(container)
        else:
            raise ValueError("unsupported Python assignment")

    def _binary(self, op, left, right):
        if type(op) is ast.Pow:
            if type(left) not in (int, float) or type(right) is not int or not -16 <= right <= 16:
                raise ValueError("Python exponent exceeds its limits")
            return self._value(left ** right)
        if type(op) is ast.Mod and type(left) not in (int, float):
            raise ValueError("Python remainder requires a number")
        if type(op) is ast.Mult:
            sequence, times = (left, right) if type(left) in (str, list, tuple) else (right, left)
            if type(sequence) in (str, list, tuple) and type(times) is int:
                if len(sequence) * max(times, 0) > (MAX_FILE if type(sequence) is str else MAX_ITEMS):
                    raise ValueError("Python repetition exceeds its size limit")
        return self._value(BINARY[type(op)](left, right))

    def _call(self, node):
        args = [self._eval(arg) for arg in node.args]
        if len(args) > 8:
            raise ValueError("unsupported Python call arguments")
        if type(node.func) is ast.Name and node.func.id in FUNCTIONS and node.func.id not in self.variables:
            name = node.func.id
            options = {}
            if node.keywords:
                if name != "sorted" or len(node.keywords) != 1 or node.keywords[0].arg != "reverse":
                    raise ValueError("unsupported Python keywords")
                options["reverse"] = self._eval(node.keywords[0].value)
            result = FUNCTIONS[name](*args, **options)
            if name in ("zip", "enumerate"):
                result = tuple(result)
            return self._value(result)
        if type(node.func) is ast.Attribute and not node.keywords:
            value = self._eval(node.func.value)
            if node.func.attr in METHODS.get(type(value), ()):
                result = getattr(value, node.func.attr)(*args)
                self._value(value)
                return self._value(result)
        raise ValueError("unsupported pure Python call")

    def _comprehension(self, node):
        base = self.variables
        self.variables = base.copy()

        def elements(index):
            if index == len(node.generators):
                yield ((self._eval(node.key), self._eval(node.value)) if type(node) is ast.DictComp
                       else self._eval(node.elt))
                return
            generator = node.generators[index]
            for value in self._iterate(self._eval(generator.iter)):
                self._budget()
                self._bind(generator.target, value)
                if all(self._eval(test) for test in generator.ifs):
                    yield from elements(index + 1)

        try:
            result = []
            for value in elements(0):
                if len(result) >= MAX_ITEMS:
                    raise ValueError("Python comprehension exceeds its item limit")
                result.append(value)
                self._value(result)
            constructors = {ast.ListComp: list, ast.SetComp: set, ast.DictComp: dict}
            return self._value(constructors[type(node)](result))
        finally:
            self.variables = base

    def _eval(self, node):
        if type(node) is ast.Set:
            self._budget()
            return self._value({self._eval(item) for item in node.elts})
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp)):
            self._budget()
            return self._comprehension(node)
        if type(node) is ast.BinOp:
            self._budget()
            return self._binary(node.op, self._eval(node.left), self._eval(node.right))
        value = super()._eval(node)
        return value if type(node) is ast.Slice else self._value(value)

    def _iterations(self, node):
        if type(node) is ast.For:
            for value in self._iterate(self._eval(node.iter)):
                self._budget()
                self._bind(node.target, value)
                yield
        else:
            while self._eval(node.test):
                yield

    def _block(self, statements):
        for node in statements:
            self._budget()
            kind = type(node)
            if kind is ast.Return:
                raise _Return(None if node.value is None else self._eval(node.value))
            if kind is ast.Assign:
                value = self._eval(node.value)
                for target in node.targets:
                    self._bind(target, value)
            elif kind is ast.AugAssign and type(node.target) is ast.Name:
                self._bind(node.target, self._binary(node.op, self._eval(node.target), self._eval(node.value)))
            elif kind is ast.Break:
                raise _Break()
            elif kind is ast.Continue:
                raise _Continue()
            elif kind in (ast.For, ast.While):
                for _ in self._iterations(node):
                    try:
                        self._block(node.body)
                    except _Continue:
                        continue
                    except _Break:
                        break
                else:
                    self._block(node.orelse)
            else:
                super()._block((node,))

    def call(self, body):
        try:
            self._block(body)
        except _Return as result:
            return self._value(result.args[0])


def _definition(source, alternative, signature, *, require_valid_syntax=False):
    try:
        tree = ast.parse(source)
    except SyntaxError:
        tree = ast.parse(alternative) if alternative is not None else None
    if tree is None or len(tree.body) != 1 or type(tree.body[0]) is not ast.FunctionDef:
        raise ValueError("expected one plain function")
    fn, = tree.body
    name, names = signature
    args = fn.args
    if (fn.name != name or [arg.arg for arg in args.args] != names or fn.decorator_list
            or fn.returns or fn.type_comment or getattr(fn, "type_params", ())
            or args.defaults or args.kwonlyargs or args.posonlyargs or args.vararg or args.kwarg
            or any(arg.annotation or arg.type_comment for arg in args.args)):
        raise ValueError("unsupported function signature")
    nodes = tuple(ast.walk(tree))
    if len(nodes) > 512 or sum(isinstance(n, ast.FunctionDef) for n in nodes) != 1:
        raise ValueError("function exceeds the sandbox AST limits")
    for node in nodes:
        if (type(node) not in FUNCTION_NODES or isinstance(node, ast.Name) and "__" in node.id
                or isinstance(node, ast.Attribute) and (
                    "__" in node.attr or not any(node.attr in names for names in METHODS.values()))
                or isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in FUNCTIONS
                or isinstance(node, ast.comprehension) and node.is_async):
            raise ValueError(REJECTED)
    stack = [(fn, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > 24:
            raise ValueError("function exceeds the sandbox AST depth")
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    if require_valid_syntax:
        # Catch context-sensitive syntax errors such as break outside a loop.
        # The resulting code object is discarded. Execution still uses the interpreter.
        compile(tree, "<candidate>", "exec", dont_inherit=True)
    return fn.body


def _worker(request, *, exec_timeout=EXEC_TIMEOUT):
    source, signature, cases = request["source"], request["signature"], request["cases"]
    body = _definition(source, request["alternative"], signature,
                       require_valid_syntax=request.get("require_valid_syntax", False))
    if not cases:
        for root in body:
            for node in ast.walk(root):
                if (type(node) is ast.While and type(node.test) is ast.Constant and node.test.value is True
                        and not any(type(child) in (ast.Break, ast.Return) for child in ast.walk(node))):
                    return 0, "Python instruction budget exhausted"
    deadline = None if exec_timeout is None else time.monotonic() + exec_timeout
    if request.get("inline", False):
        try:
            value = _Function({}, deadline=deadline).call(body)
            text = str(_bounded(value))
            if len(text.encode("utf-8")) > 64:
                return None, "inline result exceeds byte limit"
            return text, None
        except (_Timeout, ArithmeticError, IndexError, KeyError, RecursionError, TypeError, ValueError, _Break, _Continue):
            return None, "bounded inline execution failed"
    passed, error = 0, None
    for args, expected in cases:
        try:
            function = _Function(dict(zip(signature[1], args, strict=True)), deadline=deadline)
            passed += _equal(function.call(body), expected)
        except _Timeout:
            return 0, "Python sandbox timed out"
        except (ArithmeticError, IndexError, KeyError, RecursionError, TypeError, ValueError, _Break, _Continue) as exc:
            error = error or ("Python instruction budget exhausted" if str(exc) == "Python instruction budget exhausted"
                              else "bounded Python execution failed")
    if passed != len(cases) and error is None:
        error = MISMATCH
    return passed, error


def run_function(source, alternative, signature, cases, *, require_valid_syntax=False, inline=False):
    request = dict(source=source, alternative=alternative, signature=signature, cases=cases)
    if inline:
        request["inline"] = True
    if require_valid_syntax:
        request["require_valid_syntax"] = True
    payload = json.dumps(request, allow_nan=False, ensure_ascii=True).encode()
    if len(payload) > MAX_REQUEST:
        return 0, "Python test request exceeds the sandbox limit"
    env = {"PYTHONHASHSEED": "0"}
    if os.name == "nt" and "SystemRoot" in os.environ:
        env["SystemRoot"] = os.environ["SystemRoot"]
    try:
        with TemporaryDirectory(prefix="nexus-python-fn-") as cwd:
            run = subprocess.run([sys.executable, "-P", "-s", "-S", "-B", str(Path(__file__).resolve())],
                                 input=payload,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=cwd, env=env,
                                 timeout=TIMEOUT, check=False, close_fds=True)
    except subprocess.TimeoutExpired:
        return 0, "Python sandbox timed out"
    except OSError:
        return 0, "Python sandbox unavailable"
    if run.returncode or len(run.stdout) > 1024:
        return 0, "Python sandbox worker failed"
    try:
        passed, error = json.loads(run.stdout)
        if inline:
            if error is None and type(passed) is str and len(passed.encode("utf-8")) <= 64:
                return passed, None
            return None, "inline sandbox failed"
        if type(passed) is int and 0 <= passed <= len(cases) and (error is None or type(error) is str):
            return passed, error
    except (TypeError, ValueError):
        pass
    return 0, "invalid Python sandbox receipt"


if __name__ == "__main__":
    if os.name == "posix":
        import resource

        if sys.platform != "darwin":
            resource.setrlimit(resource.RLIMIT_AS, (192 << 20, 192 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        result = _worker(json.loads(sys.stdin.buffer.read(MAX_REQUEST + 1)))
    except (ArithmeticError, KeyError, RecursionError, SyntaxError, TypeError, ValueError):
        result = (0, REJECTED)
    print(json.dumps(result), flush=True)
