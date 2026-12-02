# Phase 52 inline tools CPU integration protocol

Freeze the implementation, tests and benchmarks/phase52_inline_tools.py before scoring seeds 6401–6405. The implementation starts from v3.10.0 at 42d673ee8e49f1742caca3d78bbe8f7e5b4668a7.

At K=8 each seed uses an independently selected arithmetic operand, a sum-in-Python task, and a clean task. A deterministic scripted byte emitter supplies tool blocks and emits a correct final answer only after observing the expected out frame in its own stream. This fixture measures the decode/tool interface. It supplies no evidence of learned tool selection or learned reasoning improvement. References are used only by the final verifier.

Require inline final accuracy strictly above tool-off accuracy, all four unsafe Python probes rejected, identical clean continuations, at most three calls per candidate and deterministic replay. PASS requires at least four of five seeds plus exact zero prefix differences over 100 independent probes and exact INT8 restore. Preserve all negative outcomes. The full bare offline suite and standalone prefix benchmark must pass at the final audit commit. Controlled comparisons with the release hold timing and source-commit metadata constant. No real CUDA claim follows from CPU fixtures.

Inline candidates use sequential cursors so injected bytes can advance independently. Every inserted frame consumes decode budget and traverses the existing KV and monitor path. If fewer than 15 bytes remain after a closing block, execution is deferred and no partial output frame is emitted. Results are limited to 64 UTF-8 bytes and unsafe or invalid results become ERROR. Python supports a bounded returned value under the existing AST sandbox. Inference remains raw bytes.

The initial receipt is retained as phase52-inline-tools-invalid-001.json. Its baseline bypassed the scripted emitter via batching, invalidating the clean control. Both fixture arms now explicitly use sequential scripted cursors. Freeze this correction before a fresh score. Actual model flag-off batching is checked independently against the release.
