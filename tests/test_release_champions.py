"""Regression tests for staged release champions and CHAMPION_LEDGER.json."""
from __future__ import annotations

import ctypes
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
LEDGER_PATH = REPO_ROOT / "CHAMPION_LEDGER.json"

CPU_BASE_FLAGS = [
    "-O3",
    "-march=x86-64-v4",
    "-mno-avx512fp16",
    "-fno-fast-math",
    "-ffp-contract=off",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wno-unused-function",
    "-Wno-unused-parameter",
    "-Wno-sign-compare",
    "-Wno-misleading-indentation",
    "-Wno-unused-variable",
    "-DPTQ_ARM=8",
    "-DM_ARM=1",
    "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_champion_ledger_integrity() -> None:
    assert LEDGER_PATH.is_file(), f"Missing {LEDGER_PATH}"
    ledger = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    assert ledger["schema"] == "nexus_expanse.champion_ledger.v1"
    assert ledger["invariants"]["raw_utf8_bytes_only"] is True
    assert ledger["invariants"]["zero_tokenizer"] is True
    assert ledger["invariants"]["donor_forward_calls"] == 0
    assert ledger["excluded_unqualified_tracks"] == ["BDH-11", "PCN-02", "EC-03", "U33Q"]

    active = ledger["active_champions"]
    assert {"gpu_597m_v5", "gpu_speculative_engine", "cpu_int8_182kb_baremetal"} <= set(active)

    for entry in ledger["staged_files"]:
        fp = REPO_ROOT / entry["repo_path"]
        assert fp.is_file(), f"Missing staged champion file: {fp}"
        assert fp.stat().st_size == entry["size_bytes"], f"Size mismatch for {entry['repo_path']}"
        assert _sha256(fp) == entry["sha256"], f"SHA-256 mismatch for {entry['repo_path']}"


@pytest.mark.skipif(
    sys.platform == "win32" or shutil.which("gcc") is None,
    reason="Linux/WSL2 gcc toolchain required for bare-metal C kernel verification",
)
def test_compile_and_audit_c_kernels(tmp_path: Path) -> None:
    # 1. Compile GPU v5-Upsilon online C kernel cleanly (-lm strictly last)
    ups_c = REPO_ROOT / "champions" / "gpu_597m_v5_upsilon" / "v5_upsilon_online.c"
    ups_so = tmp_path / "libv5_upsilon_online.so"
    subprocess.run(
        ["gcc", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra", "-Werror", str(ups_c), "-o", str(ups_so), "-lm"],
        check=True,
    )

    # 2. Compile bare-metal 182 KB INT8 C kernels cleanly from repo tree
    cpu_dir = REPO_ROOT / "champions" / "cpu_int8_182kb"
    cpu_specs = [
        ("R1_B.so", cpu_dir / "q" / "R1_B.c"),
        ("arm_B.so", cpu_dir / "continuation" / "arm_B.c"),
        ("arm_fast_B.so", cpu_dir / "fast" / "arm_fast_B.c"),
    ]
    built = {}
    for so_name, src in cpu_specs:
        so_path = tmp_path / so_name
        subprocess.run(
            ["gcc", *CPU_BASE_FLAGS, "-shared", "-fPIC", str(src), "-o", str(so_path), "-lm"],
            check=True,
        )
        built[so_name] = so_path

    # 3. Verify zero prohibited vmovw / FP16 arithmetic instructions & dlopen(RTLD_NOW) + --wrap heap trap
    bad_insn_re = re.compile(r"\b(vmovw|vaddph|vsubph|vmulph|vdivph|vfmadd\w*ph)\b")
    for so_path in [ups_so, *built.values()]:
        dis = subprocess.run(["objdump", "-d", str(so_path)], capture_output=True, text=True, check=True)
        assert not bad_insn_re.search(dis.stdout), f"Forbidden FP16/VMOVW instruction found in {so_path.name}"

    # Verify RTLD_NOW dlopen & pk_guard/pk_positive/state-size on the 3 bare-metal CPU INT8 kernels
    cpu_probe_c = tmp_path / "cpu_dlopen_probe.c"
    cpu_probe_bin = tmp_path / "cpu_dlopen_probe"
    cpu_probe_c.write_text(
        """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Provide __real_* symbols via -rdynamic when dlopening --wrap-compiled .so modules */
void *__real_malloc(size_t n) { return malloc(n); }
void *__real_calloc(size_t a, size_t b) { return calloc(a, b); }
void *__real_realloc(void *p, size_t n) { return realloc(p, n); }
void __real_free(void *p) { free(p); }

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        fprintf(stderr, "dlopen(%s) failed: %s\\n", argv[1], dlerror());
        return 3;
    }
    size_t (*full_state_size)(int) = (size_t (*)(int))dlsym(h, "full_state_size");
    void (*pk_guard)(int) = (void (*)(int))dlsym(h, "pk_guard");
    void (*pk_reset)(void) = (void (*)(void))dlsym(h, "pk_reset");
    void (*pk_positive)(void) = (void (*)(void))dlsym(h, "pk_positive");
    uint64_t (*pk_allocs)(void) = (uint64_t (*)(void))dlsym(h, "pk_allocs");
    uint64_t (*pk_frees)(void) = (uint64_t (*)(void))dlsym(h, "pk_frees");
    if (!full_state_size || !pk_guard || !pk_reset || !pk_positive || !pk_allocs || !pk_frees) {
        fprintf(stderr, "missing core symbol in %s\\n", argv[1]);
        return 4;
    }
    if (full_state_size(0) != 6720) return 5;
    pk_guard(1);
    pk_reset();
    pk_positive();
    if (pk_allocs() != 1 || pk_frees() != 1) return 6;
    pk_reset();
    if (atoi(argv[2])) {
        size_t (*audit400f)(int) = (size_t (*)(int))dlsym(h, "audit400f");
        size_t (*journal400i)(void) = (size_t (*)(void))dlsym(h, "journal400i");
        if (!audit400f || !journal400i) return 7;
        if (audit400f(2) != 6720 || journal400i() != 0) return 8;
    }
    dlclose(h);
    return 0;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-rdynamic",
            str(cpu_probe_c),
            "-o",
            str(cpu_probe_bin),
            "-ldl",
        ],
        check=True,
    )
    for so_name, is_fast in [("R1_B.so", 0), ("arm_B.so", 0), ("arm_fast_B.so", 1)]:
        subprocess.run([str(cpu_probe_bin), str(built[so_name]), str(is_fast)], check=True)

    # 5. Zero-heap-allocation guard (--wrap=malloc/calloc/realloc/free + positive trap check)
    trap_c = tmp_path / "heap_trap_test.c"
    trap_bin = tmp_path / "heap_trap_test"
    trap_c.write_text(
        """
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void *__real_malloc(size_t);
extern void *__real_calloc(size_t, size_t);
extern void *__real_realloc(void *, size_t);
extern void __real_free(void *);

static volatile size_t g_allocs = 0;
void *__wrap_malloc(size_t n) { g_allocs = g_allocs + 1; return __real_malloc(n); }
void *__wrap_calloc(size_t a, size_t b) { g_allocs = g_allocs + 1; return __real_calloc(a, b); }
void *__wrap_realloc(void *p, size_t n) { g_allocs = g_allocs + 1; return __real_realloc(p, n); }
void __wrap_free(void *p) { __real_free(p); }

typedef struct { uint8_t bytes[2208]; } UpsilonArmAState;
void upsilon_arma_init(UpsilonArmAState *s);
void upsilon_arma_step_seq(UpsilonArmAState *s, const uint8_t *x, const int32_t *y, float *z, int n, int *armed);

int main(void) {
    UpsilonArmAState st;
    upsilon_arma_init(&st);
    uint8_t x[8] = {65, 97, 208, 159, 66, 98, 226, 130};
    int32_t y[8] = {97, 208, 159, 66, 98, 226, 130, 172};
    float z[8 * 256];
    for (int i = 0; i < 8 * 256; ++i) z[i] = 0.01f * (float)((i % 29) - 14);
    int armed = 0;
    size_t before = g_allocs;
    upsilon_arma_step_seq(&st, x, y, z, 8, &armed);
    size_t kernel_heap = g_allocs - before;
    void *(*volatile fn_malloc)(size_t) = malloc;
    void *probe = fn_malloc(16);
    size_t trap_heap = g_allocs - before - kernel_heap;
    free(probe);
    printf("%zu %zu\\n", kernel_heap, trap_heap);
    return (kernel_heap == 0 && trap_heap >= 1) ? 0 : 1;
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "gcc",
            "-O2",
            "-fno-builtin",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc,--wrap=free",
            str(trap_c),
            str(ups_c),
            "-o",
            str(trap_bin),
            "-lm",
        ],
        check=True,
    )
    trap_res = subprocess.run([str(trap_bin)], capture_output=True, text=True)
    assert trap_res.returncode == 0, f"heap trap failed: stdout={trap_res.stdout!r} stderr={trap_res.stderr!r}"
    assert trap_res.stdout.strip() == "0 1"

    # 6. Verify v5_upsilon_online prefix causality & numerical finiteness via ctypes
    ups_lib = ctypes.CDLL(str(ups_so))
    ups_lib.upsilon_arma_init.argtypes = [ctypes.c_void_p]
    ups_lib.upsilon_arma_step_seq.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]

    rng = np.random.default_rng(20261217)
    n = 32
    x_seq = rng.integers(0, 256, size=n, dtype=np.uint8)
    y_seq = rng.integers(0, 256, size=n, dtype=np.int32)
    z_full = rng.standard_normal((n, 256), dtype=np.float32)
    z_pref = z_full[: n // 2].copy()

    st_full = ctypes.create_string_buffer(2208)
    st_pref = ctypes.create_string_buffer(2208)
    armed_full = ctypes.c_int(0)
    armed_pref = ctypes.c_int(0)

    ups_lib.upsilon_arma_init(st_full)
    ups_lib.upsilon_arma_step_seq(
        st_full,
        x_seq.ctypes.data,
        y_seq.ctypes.data,
        z_full.ctypes.data,
        n,
        ctypes.byref(armed_full),
    )

    ups_lib.upsilon_arma_init(st_pref)
    ups_lib.upsilon_arma_step_seq(
        st_pref,
        x_seq[: n // 2].ctypes.data,
        y_seq[: n // 2].ctypes.data,
        z_pref.ctypes.data,
        n // 2,
        ctypes.byref(armed_pref),
    )

    assert np.all(np.isfinite(z_full))
    assert np.max(np.abs(z_full[: n // 2] - z_pref)) == 0.0
