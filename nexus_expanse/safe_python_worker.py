"""Stdlib-only Phase 96 child. Never import the package (which imports torch)."""
import ast
import ctypes
import math
import os
import platform
import resource
import sys

MAX_OUTPUT = 2048
NODES = {
    ast.Module, ast.Expr, ast.Assign, ast.Name, ast.Load, ast.Store, ast.Constant,
    ast.List, ast.Tuple, ast.Dict, ast.Subscript, ast.Slice, ast.BinOp, ast.UnaryOp,
    ast.BoolOp, ast.Compare, ast.If, ast.IfExp, ast.For, ast.While, ast.Break,
    ast.Continue, ast.Pass, ast.Assert, ast.Call, ast.Add, ast.Sub, ast.Mult,
    ast.Div, ast.FloorDiv, ast.Mod, ast.UAdd, ast.USub, ast.Not, ast.And, ast.Or,
    ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn,
}
PURE = {fn.__name__: fn for fn in (abs, min, max, sum, len, range, sorted,
                                   int, float, str, bool, list, tuple, all, any)}


class _ArgCmp(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_uint),
                ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


def install_filter():
    """Kernel checks architecture too; default-deny everything except execution essentials."""
    if sys.platform != 'linux' or platform.machine() != 'x86_64':
        raise RuntimeError('Linux x86-64 required')
    lib = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                          ctypes.c_uint, ctypes.POINTER(_ArgCmp)]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x80000000)  # SCMP_ACT_KILL_PROCESS
    if not ctx:
        raise RuntimeError('seccomp_init failed')
    allow = 0x7fff0000
    try:
        for name in ('brk', 'mmap', 'munmap', 'mremap', 'mprotect', 'madvise',
                     'rt_sigreturn', 'rt_sigaction', 'rt_sigprocmask', 'sigaltstack',
                     'clock_gettime', 'futex', 'exit', 'exit_group'):
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr < 0 or lib.seccomp_rule_add(ctx, allow, nr, 0) != 0:
                raise RuntimeError('seccomp allowlist failed')
        # No filesystem, network, process creation, exec, or input syscalls.
        nr = lib.seccomp_syscall_resolve_name(b'write')
        for fd in (1, 2):
            comparisons = (_ArgCmp * 2)(_ArgCmp(0, 4, fd, 0), _ArgCmp(2, 3, MAX_OUTPUT, 0))
            if nr < 0 or lib.seccomp_rule_add_array(ctx, allow, nr, 2, comparisons) != 0:
                raise RuntimeError('seccomp write policy failed')
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError('seccomp_load failed')
    finally:
        lib.seccomp_release(ctx)


def compile_source(source):
    if type(source) is not str or len(source.encode('utf-8')) > 16384:
        raise ValueError('source exceeds byte limit')
    tree = ast.parse(source)
    nodes = tuple(ast.walk(tree))
    if len(nodes) > 1024:
        raise ValueError('AST exceeds node limit')
    for node in nodes:
        if type(node) not in NODES:
            raise ValueError('syntax outside AST allowlist')
        if isinstance(node, ast.Name) and (node.id.startswith('_') or node.id in (*PURE, 'print') and isinstance(node.ctx, ast.Store)):
            raise ValueError('reserved name')
        if isinstance(node, ast.Call) and (type(node.func) is not ast.Name or node.func.id not in (*PURE, 'print') or node.keywords):
            raise ValueError('call outside pure allowlist')
        if isinstance(node, ast.Constant) and (type(node.value) not in (str, int, float, bool, type(None))
                or isinstance(node.value, float) and not math.isfinite(node.value)):
            raise ValueError('invalid constant')
    return compile(tree, '<sandbox>', 'exec', dont_inherit=True)


def main():
    # All parsing/importing/loading precedes the kernel filter. No candidate code does.
    source = sys.stdin.buffer.read(16385).decode('utf-8')
    code = compile_source(source)
    output = bytearray()

    def bounded_print(*items):
        raw = (' '.join(map(str, items)) + '\n').encode('utf-8')
        if len(output) + len(raw) > MAX_OUTPUT:
            raise ValueError('output exceeds 2048 bytes')
        output.extend(raw)

    env = {'__builtins__': {}, **PURE, 'print': bounded_print}
    resource.setrlimit(resource.RLIMIT_AS, (128 * 1024**2, 128 * 1024**2))
    resource.setrlimit(resource.RLIMIT_CPU, (1, 1))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    install_filter()
    try:
        exec(code, env, env)
        os.write(1, output)
        os._exit(0)
    except BaseException:
        os.write(1, b'candidate failed')
        os._exit(1)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        os.write(1, b'sandbox unavailable or rejected source')
        os._exit(1)
