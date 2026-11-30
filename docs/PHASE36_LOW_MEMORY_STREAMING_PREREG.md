# Phase 36 low-memory streaming assimilation CPU protocol

Freeze the protocol, implementation, fixture generator and tests in a single
direct child of annotated `v3.1.0`
(`f739f4d0b2dda589cbcf5b98562169ed5b3899ef`) before scoring. Run the clean
source with a clean checkout of the release for the default-path comparison.
Publish the first outcome for every seed and geometry, including any failure.

Use Python 3.12, CPU PyTorch 2.10.0, NumPy, pytest and safetensors. Put the
environment's executables on `PATH`. Run offline with one OpenMP and MKL
thread. Use deterministic algorithms and one PyTorch thread in each worker.
The runner launches bare `pytest -q` and at most two independent fixture
comparisons concurrently. All generated donor artifacts, stage paths and
logs go outside the source checkout.

```sh
python benchmarks/phase36_low_memory_streaming.py \
  --baseline /absolute/path/to/v3.1.0 \
  --out /absolute/external/phase36.json
```

## Frozen fixture checks

- Use seeds 4701 through 4705 for both 512-wide 8-layer and 1024-wide
  16-layer INT8 standalone skills with 16 heads. Generate actual BF16
  safetensors with a donor width 64 greater than the student width, 4,200
  vocabulary entries and 270 inner MLP channels. Separate embedding and
  head shards and split the first layer across two shards. Substitute only
  the Hub downloader with a pinned, local file copy. Use the real mmap
  reader, projection, CLI, export and restore paths.
- Independently enumerate the stage at every download. Require peak
  concurrent staged donor shards to equal one for the success arm and
  the injected failure arm. Before each download require the previous
  shard and any partial to be gone. Require every used shard to be staged
  once on success, with exact source bytes and SHA-256. On the third
  shard, inject a failure during projection while its tensor is mapped.
  Require exit 2, no skill publication, a failure progress line, and
  zero donor shards or partials left. Preserve a caller-owned sentinel.
  Require that successful shard lines report freed bytes and process
  peak RSS. Record measured peak shard bytes, total freed donor bytes,
  process RSS and projected layer bytes visible at download. RSS and
  projected scratch measurements are descriptive.
- Compare the opted-in CLI with the default CLI at the release commit.
  Require exact SHA-256 parity for the complete archive, the neural state
  before quantization, and the restored state. On seed 4701 for both
  geometries also run the frozen source without the new options and
  require byte-identical stdout and the same three hashes against the release.
  Run `cli.py verify` with the opted-in archive's SHA-256, requiring PASS,
  0.0 round-trip difference and exact restored INT8 state.
- For each seed and geometry generate ten independent prefix probes from
  distinct RNG seeds. Compare complete logits for the shared 16-byte
  prefix against a changed suffix and the isolated prefix. Require
  exactly 0.0 maximum difference across all 100 probes. Require zero donor
  forwards and a zero exit code for bare offline `pytest -q`.

## Staging and memory contract

```sh
python -m nexus_expanse.cli assimilate-zero-exec \
  --hf-repo org/model --evict-shards --staging-dir /path/to/staging \
  --student-dim 1024 --student-layers 16 --snapshot-quant int8 --out skill.pt
python -m nexus_expanse.cli verify --snapshot skill.pt
```

The indexed HF source is revision pinned. Opt-in staging creates a private
workspace under the supplied directory or system temporary storage. A donor
lease closes its memory mapping, releases tensor references, collects
garbage and removes the staged shard and its download metadata before the
next lease. The one-shard bound covers donor files for one invocation.
Projected tensor scratch and the exported skill consume additional disk
space. Completed layers are factored in their original order and their
scratch files are removed after their inputs become available.

Progress goes to stderr and includes the shard's position, bytes freed and
peak process RSS. Stdout retains the final JSON receipt. The bounded
projection path uses slices and preallocated FP32 buffers. It retains the
historical SVD precision within one Monarch output group at a time to preserve
the exact factors. The embedding Gram and student state remain sized by the
model geometry. The fixture gate measures local CPU format, custody and
numerical parity.
