"""Descriptor-relative tools and a bounded Python interpreter in an isolated child."""

import ast
from contextlib import contextmanager
import json
import math
import operator
import os
from pathlib import Path, PureWindowsPath
import secrets
import stat
import subprocess
import sys

MAX_FILE = 32_768
READ_CHUNK = 1_024
MAX_CODE = 8_192
MAX_ITEMS = 1_024
MAX_INT = 2**53
TOOLS = {"read_file", "write_file", "list_dir", "run_python", "finish"}


def path_parts(path, *, directory=False):
    """Validate one forward-slash path before handing it to the POSIX worker."""
    if directory and path == ".":
        return []
    if (type(path) is not str or not path or len(path.encode("utf-8")) > 256
            or PureWindowsPath(path).anchor or "\\" in path or ":" in path or "\x00" in path):
        raise ValueError("expected a relative workspace path")
    parts = path.split("/")
    # Preserve raw components instead of allowing pathlib to normalize dot
    # segments. Windows also treats trailing spaces and dots as aliases.
    if len(parts) > 8 or any(not part.rstrip(" .") for part in parts):
        raise ValueError("invalid workspace path component")
    return parts


class _Files:
    def __init__(self, root, *, readonly):
        self.root = root
        self.readonly = readonly
        self.writes = 0

    @contextmanager
    def _directory(self, parts):
        fd = os.dup(self.root)
        try:
            for part in parts:
                following = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                os.close(fd)
                fd = following
            yield fd
        finally:
            os.close(fd)

    @staticmethod
    def _regular(info):
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("workspace files must be regular files without external aliases")

    def read(self, path, offset=0, limit=READ_CHUNK):
        if type(offset) is not int or not 0 <= offset <= MAX_FILE or type(limit) is not int or not 1 <= limit <= MAX_FILE:
            raise ValueError("invalid workspace read bounds")
        parts = path_parts(path)
        with self._directory(parts[:-1]) as parent:
            # Precheck special files without opening them, then verify the opened FD.
            self._regular(os.stat(parts[-1], dir_fd=parent, follow_symlinks=False))
            fd = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            try:
                self._regular(os.fstat(fd))
                raw = os.pread(fd, limit + 1, offset)
            finally:
                os.close(fd)
        return dict(text=raw[:limit].decode("utf-8", errors="replace"), offset=offset,
                    next_offset=offset + min(len(raw), limit), eof=len(raw) <= limit)

    def write(self, path, text):
        if self.readonly:
            raise ValueError("workspace is read-only for grading")
        if type(text) is not str or len(raw := text.encode("utf-8")) > MAX_FILE:
            raise ValueError("workspace write exceeds the text byte limit")
        if self.writes >= 16:
            raise ValueError("workspace write budget exhausted")
        self.writes += 1
        parts = path_parts(path)
        with self._directory(parts[:-1]) as parent:
            try:
                self._regular(os.stat(parts[-1], dir_fd=parent, follow_symlinks=False))
            except FileNotFoundError:
                pass
            temporary = ".nexus-" + secrets.token_hex(12)
            fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=parent)
            try:
                with os.fdopen(fd, "wb") as dest:
                    dest.write(raw)
                os.replace(temporary, parts[-1], src_dir_fd=parent, dst_dir_fd=parent)
            finally:
                try:
                    os.unlink(temporary, dir_fd=parent)
                except FileNotFoundError:
                    pass
        return len(raw)

    def list(self, path="."):
        with self._directory(path_parts(path, directory=True)) as directory, os.scandir(directory) as entries:
            result = []
            for entry in entries:
                if len(result) >= 256:
                    raise ValueError("workspace directory listing exceeds its entry limit")
                if entry.is_dir(follow_symlinks=False) or entry.is_file(follow_symlinks=False):
                    result.append(entry.name)
            return sorted(result)


def _value(value):
    kind = type(value)
    if (kind in (bool, type(None)) or kind is int and abs(value) <= MAX_INT
            or kind is float and math.isfinite(value) and abs(value) <= MAX_INT
            or kind is str and len(value) <= MAX_FILE
            or kind in (list, tuple, dict, range) and len(value) <= MAX_ITEMS):
        return value
    raise ValueError("Python value exceeds the sandbox limits")


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
           ast.Gt: operator.gt, ast.GtE: operator.ge, ast.In: lambda a, b: a in b,
           ast.NotIn: lambda a, b: a not in b}
TEXT_METHODS = {"strip", "split", "splitlines", "join", "lower", "upper", "startswith", "endswith",
                "replace", "count"}
NODES = {
    ast.Module, ast.Expr, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant, ast.List, ast.Tuple, ast.Dict,
    ast.UnaryOp, ast.UAdd, ast.USub, ast.Not, ast.BinOp, ast.Compare, ast.BoolOp, ast.And, ast.Or, ast.IfExp,
    ast.Call, ast.Attribute, ast.Subscript, ast.Slice, ast.Assert, ast.If, ast.For, ast.While, ast.Pass,
    *BINARY, *COMPARE,
}


class _Python:
    """Interpret an allowlisted subset using plain data and explicit capabilities."""

    _value = staticmethod(_value)

    def __init__(self, files):
        self.variables = {}
        self.output = []
        self.output_size = 0
        self.assertions = 0
        self.remaining = 1_000_000
        self.functions = dict(
            len=len, abs=abs, min=min, max=max, sum=sum, str=str,
            int=int, float=float, round=round, sorted=sorted, range=range, print=self._print,
        )
        if files is not None:
            self.functions.update(read_file=lambda path: files.read(path, limit=MAX_FILE)["text"],
                                  write_file=files.write, list_dir=files.list)

    def _print(self, *items):
        line = " ".join(map(str, items)) + "\n"
        self.output_size += len(line.encode("utf-8"))
        if self.output_size > 4_096:
            raise ValueError("Python output exceeds its byte limit")
        self.output.append(line)

    def _budget(self):
        self.remaining -= 1
        if self.remaining < 0:
            raise ValueError("Python instruction budget exhausted")

    def _call(self, node):
        args = [self._eval(arg) for arg in node.args]
        if node.keywords or len(args) > 8:
            raise ValueError("unsupported Python call arguments")
        if isinstance(node.func, ast.Name) and node.func.id in self.functions:
            return self._value(self.functions[node.func.id](*args))
        if isinstance(node.func, ast.Attribute) and node.func.attr in TEXT_METHODS:
            value = self._eval(node.func.value)
            if type(value) is str:
                if node.func.attr == "join":
                    if len(args) != 1 or type(args[0]) not in (list, tuple) or any(type(x) is not str for x in args[0]):
                        raise ValueError("join requires a bounded string sequence")
                    if sum(map(len, args[0])) + max(0, len(args[0]) - 1) * len(value) > MAX_FILE:
                        raise ValueError("Python join exceeds its size limit")
                if node.func.attr == "replace" and len(args) >= 2:
                    if type(args[0]) is not str or type(args[1]) is not str:
                        raise ValueError("replace requires string arguments")
                    if len(value) + (len(value) + 1) * len(args[1]) > MAX_FILE * 4:
                        raise ValueError("Python replace exceeds its size limit")
                return self._value(getattr(value, node.func.attr)(*args))
        raise ValueError("unsupported Python call")

    def _eval(self, node):
        self._budget()
        if type(node) is ast.Constant:
            return self._value(node.value)
        if type(node) is ast.Name and node.id in self.variables:
            return self.variables[node.id]
        if type(node) in (ast.List, ast.Tuple):
            values = [self._eval(item) for item in node.elts]
            return values if type(node) is ast.List else tuple(values)
        if type(node) is ast.Dict and all(key is not None for key in node.keys):
            return {self._eval(k): self._eval(v) for k, v in zip(node.keys, node.values, strict=True)}
        if type(node) is ast.BinOp:
            left, right = self._eval(node.left), self._eval(node.right)
            if type(node.op) is ast.Mod and type(left) not in (int, float):
                raise ValueError("Python remainder requires a number")
            if type(node.op) is ast.Mult:
                sequence, times = ((left, right) if type(left) in (str, list, tuple) else (right, left))
                if type(sequence) in (str, list, tuple) and type(times) is int:
                    if len(sequence) * max(times, 0) > (MAX_FILE if type(sequence) is str else MAX_ITEMS):
                        raise ValueError("Python repetition exceeds its size limit")
            return self._value(BINARY[type(node.op)](left, right))
        if type(node) is ast.UnaryOp:
            value = self._eval(node.operand)
            return self._value({ast.UAdd: operator.pos, ast.USub: operator.neg, ast.Not: operator.not_}[type(node.op)](value))
        if type(node) is ast.Compare:
            left = self._eval(node.left)
            for op, part in zip(node.ops, node.comparators, strict=True):
                right = self._eval(part)
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if type(node) is ast.BoolOp:
            for expr in node.values:
                value = self._eval(expr)
                if bool(value) is (type(node.op) is ast.Or):
                    return value
            return value
        if type(node) is ast.IfExp:
            return self._eval(node.body if self._eval(node.test) else node.orelse)
        if type(node) is ast.Subscript:
            return self._value(self._eval(node.value)[self._eval(node.slice)])
        if type(node) is ast.Slice:
            return slice(*(None if part is None else self._eval(part) for part in (node.lower, node.upper, node.step)))
        if type(node) is ast.Call:
            return self._call(node)
        raise ValueError("unsupported Python expression")

    def _block(self, statements):
        for node in statements:
            self._budget()
            if type(node) is ast.Expr:
                self._eval(node.value)
            elif type(node) is ast.Assign and len(node.targets) == 1 and type(node.targets[0]) is ast.Name:
                self.variables[node.targets[0].id] = self._eval(node.value)
            elif type(node) is ast.If:
                self._block(node.body if self._eval(node.test) else node.orelse)
            elif type(node) is ast.For and type(node.target) is ast.Name:
                values = self._eval(node.iter)
                if type(values) not in (str, list, tuple, dict, range) or len(values) > MAX_ITEMS:
                    raise ValueError("expected a bounded iterable")
                for value in values:
                    self._budget()
                    self.variables[node.target.id] = value
                    self._block(node.body)
                self._block(node.orelse)
            elif type(node) is ast.While:
                while self._eval(node.test):
                    self._block(node.body)
                self._block(node.orelse)
            elif type(node) is ast.Assert:
                if not self._eval(node.test):
                    raise ValueError("Python assertion failed")
                self.assertions += 1
            elif type(node) is not ast.Pass:
                raise ValueError("unsupported Python statement")

    def run(self, code, *, require_assert):
        tree = ast.parse(code, mode="exec")
        nodes = tuple(ast.walk(tree))
        if len(nodes) > 512 or any(type(node) not in NODES for node in nodes):
            raise ValueError("Python syntax is outside the bounded subset")
        self._block(tree.body)
        if require_assert and not self.assertions:
            raise ValueError("a grader must execute at least one assertion")
        return dict(stdout="".join(self.output), assertions=self.assertions)


def validate_action(action):
    if type(action) is not dict or set(action) - {"tool", "args", "note"}:
        raise ValueError("expected a tool call object")
    name, args, note = action.get("tool"), action.get("args"), action.get("note", "")
    if type(name) is not str or name not in TOOLS or type(args) is not dict or type(note) is not str or len(note.encode()) > 160:
        raise ValueError("invalid tool call or note")
    keys = set(args)
    if name == "read_file":
        offset = args.get("offset", 0)
        if ("path" not in keys or keys - {"path", "offset"} or type(offset) is not int
                or not 0 <= offset <= MAX_FILE):
            raise ValueError("read_file requires path and optional byte offset")
        path_parts(args["path"])
    elif name == "list_dir":
        if keys - {"path"}:
            raise ValueError("list_dir accepts an optional path")
        path_parts(args.get("path", "."), directory=True)
    elif name == "write_file":
        if keys != {"path", "text"} or type(args["text"]) is not str or len(args["text"].encode()) > MAX_FILE:
            raise ValueError("write_file requires path and bounded UTF-8 text")
        path_parts(args["path"])
    elif name == "run_python":
        if keys not in ({"code"}, {"path"}):
            raise ValueError("run_python requires code or a workspace script path")
        if "path" in args:
            path_parts(args["path"])
        elif type(args["code"]) is not str or not 1 <= len(args["code"].encode()) <= MAX_CODE:
            raise ValueError("Python code exceeds its byte limit")
    elif keys != {"answer"} or type(args["answer"]) is not str or len(args["answer"].encode()) > 512:
        raise ValueError("finish requires a bounded answer")
    return name, args


def execute_tool(workdir, action, *, timeout=2.0, grading=False, data_firewall=False):
    """Execute exactly one bounded call. Tool failures are stable value results."""
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0.05 <= timeout <= 10.0:
        raise ValueError("tool timeout must be in 0.05..10 seconds")
    try:
        name, args = validate_action(action)
    except (UnicodeError, ValueError):
        return dict(ok=False, error="invalid_tool_arguments")
    if name == "finish":
        return dict(ok=True, answer=args["answer"])
    if os.name != "posix" or not all(hasattr(os, key) for key in ("O_NOFOLLOW", "O_DIRECTORY", "pread")):
        return dict(ok=False, error="sandbox_unavailable")
    try:
        root = os.open(workdir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError:
        return dict(ok=False, error="invalid_workspace")
    try:
        command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve()), str(root)]
        request = dict(tool=name, args=args, grading=grading)
        if data_firewall:
            request["data_firewall"] = True
        payload = json.dumps(request, ensure_ascii=True).encode()
        result = subprocess.run(command, input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                env={}, pass_fds=(root,), timeout=timeout, check=False)
    except subprocess.TimeoutExpired:
        return dict(ok=False, error="tool_timeout")
    finally:
        os.close(root)
    if result.returncode:
        return dict(ok=False, error="sandbox_worker_failed")
    try:
        return json.loads(result.stdout)
    except ValueError:
        return dict(ok=False, error="sandbox_worker_failed")


def _worker(root):
    import resource

    os.fchdir(root)
    resource.setrlimit(resource.RLIMIT_AS, (192 << 20, 192 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE, MAX_FILE))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (11, 11))
    request = json.loads(sys.stdin.buffer.read(MAX_FILE * 7))
    name, args, grading = request["tool"], request["args"], request["grading"]
    files = _Files(root, readonly=grading)
    try:
        if name == "read_file":
            data = files.read(**args)
        elif name == "write_file":
            data = dict(bytes_written=files.write(**args))
        elif name == "list_dir":
            data = dict(entries=files.list(**args))
        elif name == "run_python":
            isolated = request.get("data_firewall", False)
            if "path" in args:
                if isolated:
                    raise ValueError("workspace scripts are untrusted data")
                source = files.read(args["path"], limit=MAX_CODE)
                if not source["eof"]:
                    raise ValueError("Python source exceeds its byte limit")
                code = source["text"]
            else:
                code = args["code"]
            data = _Python(None if isolated else files).run(code, require_assert=grading)
        else:
            raise ValueError("unknown sandbox operation")
        report = dict(ok=True, **data)
    except (ArithmeticError, IndexError, KeyError, OSError, RecursionError, SyntaxError, TypeError, ValueError) as exc:
        error = "workspace_access_denied" if isinstance(exc, OSError) else "sandbox_program_rejected"
        report = dict(ok=False, error=error)
    print(json.dumps(report, ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
