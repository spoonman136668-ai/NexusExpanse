# Phase 165 — v3.17 next-generation raw-byte core

**Standalone CPU-qualified engineering reference. Not a release, native checkpoint upgrade, or scientific promotion.**

## Run

Extract this archive into an isolated worktree (or any empty directory). From `prototypes/phase165_v317_nextgen_core/`:

```sh
python nextgen_core.py
python -m pytest -q --durations=10
```

Requires Python and PyTorch + pytest (tested Python 3.13.5, PyTorch 2.10.0+cpu, pytest 9.0.2, Linux x86_64). No network, tokenizer, GPU, teacher, or native Nexus installation required. The full-width tests allocate roughly 3.24 GiB process RSS and ~619 MiB temporary disk for two INT8 snapshots; allow additional OS/test overhead. `python nextgen_core.py` prints the full default budget before any model allocation. The default inference context is 2048 bytes; the conservative training estimate assumes a **single 384-byte microbatch**, all positions treated as possible boundaries, FP32 Adam/master/gradients, BF16 and optional FP8 weight copies, activation and attention allowances and a 1 GiB reserve. The code does not implement an FP8 backend, fused MoE dispatch or measured GPU memory optimization.

## Design

- `Core(Config())`: tied 256-way raw-byte embedding/readout; 4 dense attention + SiLU FFN lower layers (768 width, 12 heads), causal structural/stride boundary selection, upper width 1024 / 16 heads, 12 MoE layers (8 experts, top 2; expert hidden 1280). The upper state is carried forward causally between boundaries. Stable tie-break, selected-expert-only dispatch, balance auxiliary loss and router Z-loss; `Core.loss` requires already next-byte-aligned labels. No SSM, DeltaNet, donor import, tokenizer or external model calls. Fresh initialization only.
- Motif: four independent nonlinear depthwise branches of four byte taps, per-channel mixing (15,360 parameters); zero kernel and nonzero mixing at initialization avoid a dead gradient. It is a Phase 132-inspired implementation, not the verified original Phase 132 source.
- `Session(model.eval(), static=True)`: all 16 layers reserve mirrored BF16 ring storage. Chronological contiguous views preserve operation order at wrap; double storage is explicitly charged. Lower layers append each byte; upper layers append on causal boundaries. `static=False` is an independent dynamic `cat`/slice KV reference. CPU compute is FP32, including attention after BF16 KV conversion. This reference does not establish native decode speed; conversion and Python dispatch can incur overhead.
- `RadixAdapter`: uses the unmodified pinned Phase 161 implementation, verified by Git blob hash. Upper KV rows are aligned to raw byte indices with zeros at non-boundaries; a 17th auxiliary pair carries last upper hidden state (not an attention layer). Restore reconstructs compact upper rows, boundary cursor and last 3 raw bytes for motif history. Exact-hit replay is one byte. Prompts exceeding the context bypass radix, not the streaming ring. Cache namespace binds weights/config/device/dtype/tenant; normal in-place parameter changes rejected. The caller must keep the model immutable, including avoiding concurrent mutation or `.data` alias changes. Radix storage is separate from session storage; byte alignment trades extra cache memory for native interface compatibility.
- `snapshot.save` / `snapshot.load`: standalone deterministic, checksummed symmetric INT8 format, strict config/name/shape validation, no pickle. Repack and replay are bit-exact against the **quantized/dequantized reference**, not against unquantized FP32 weights. `quantize_reference=True` intentionally mutates only the disposable test reference; normal export does not mutate weights. This is not native `NexusExpanseUnified` snapshot compatibility and cannot load Phase 71/78b snapshots. No weight transplant is claimed.

## Example

```python
import torch
from nextgen_core import Core, Config, Session, budget
from radix_adapter import RadixAdapter
from snapshot import save, load
print(budget())
torch.manual_seed(165)
model = Core(Config()).eval()
s = Session(model)
logits = s.prefill(b'Hello, raw bytes!')
next_byte = int(logits[-1].argmax())
cache = RadixAdapter(model, tenant='local-only', max_bytes=64*1024**2)
next_logits, session, reused_bytes = cache.prefill(b'a'*64)
# Fresh initialization produces untrained logits; do not use for factual answers.
```

## Qualification scope

See `qualification.json`, `final_pytest.log`, `focused.log` and `SHA256SUMS`. Final full standalone regression: 20 passed, 0 failed, 0 skipped, 63.75 s pytest time (67.89 s process wall time). Full 324,383,233-parameter model: 100 one-byte prefix probes with independent suffixes, motif zero shock, native 64-byte radix exact hit/continuation, actual allocation count, static/dynamic replay, exact INT8 export/repack/replay. Full-width ring wrap is qualified separately at context 8 to force wrap cheaply; reduced-width probes use longer, varied prefixes, mutated suffixes and contexts that wrap; reduced-width native radix exercises both block sizes and long-prompt bypass. All 16 layers exercised. Differentiable sparse routing/auxiliary objective and motif gradients verified at reduced width. No GPU/training-corpus use, native baseline parity, native INT8 compatibility, full repository regression, Windows run, 2048-byte full-width wrap, trained BPB, anchor preservation, evaluation-ladder gain, native Phase 132/68 implementation parity, or full Phase 78b integration claimed. Exact numerical prefix causality is qualified for streaming evaluation, not vectorized training kernel shape parity. The independent dynamic reference uses the same BF16 cache precision, not original FP32 KV. No repository changes or CI dispatch.

## Required next gates (not executed)

Obtain owner-authorized native integration on new dev branch; compare actual checkpoint architecture and Phase 68/132 implementations; implement native checkpoint transfer only after verified mapping. Freeze five-pillar evaluation, strongest matched dense control and five seeds; enforce <=15% math bytes and zero 32-byte leakage. Run full repo regression on exact candidate tree, then separately authorized target GPU peak allocated/reserved VRAM, static/dynamic throughput, radix TTFT, BF16/FP8 numerical stability and anchor BPB <= +0.01. No promotion on engineering evidence alone.
