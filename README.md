# Nexus Expanse v2.3.0-dev

Nexus Expanse is an independent raw-byte research prototype. The current development branch includes raw-byte streaming, resumable training, checkpoint assimilation, SSD Engram lookup, deterministic verified search, and verified trace harvesting. [Architecture](docs/ARCHITECTURE_V1.md) · [Checkpoint transfer findings](docs/CHECKPOINT_TRANSFER_FINDINGS.md) · [Owner Colab receipts](docs/LIVE_COLAB_RECEIPTS.md)

## Quick start

Use Python 3.12, NumPy, and PyTorch 2.10. Run from the repository root.

```sh
python -m nexus_expanse.cli verify --save-snapshot ../nexus-demo.pt
python -m nexus_expanse.cli stream --snapshot ../nexus-demo.pt --input-hex 48656c6c6f --continuation 8 --save-snapshot ../nexus-adapted.pt
python -m nexus_expanse.cli solve --source-hex 010203 --target-hex 040302 --depth 2
```

Omit `--input-hex` to submit hex byte chunks on stdin, one line at a time. The stream reports five next-byte candidates and optional greedy continuation. It learns from supplied observations. It generates continuations on a separate copy of the stream state. The snapshot is created at the end of the session, when requested. Supply `--snapshot-sha256` to check the digest from a previous verification or export. Use checkpoints from a trusted local source.

The solver searches one- to three-step pipelines over six fixed, pure AST expressions on raw bytes `00` through `07`. It reports grammar calibration separately from the six-call search budget and returns the checked byte residual. Use `--save-agent-snapshot` and `--agent-snapshot` to carry verified skills between sessions.

## CLI commands

Run `python -m nexus_expanse.cli <command> --help` for arguments and defaults.

| Command | What it does |
| --- | --- |
| `train` | Trains or warm-starts from a local skill, resumes from immutable epoch checkpoints and can export a verified unified snapshot. |
| `verify` | Checks prefix, streaming and snapshot round-trip parity. Accepts a snapshot and optional SHA-256. |
| `stream` | Observes raw hex byte chunks, reports next-byte candidates and optionally generates a continuation. |
| `generate` | Generates raw bytes from a unified snapshot with greedy or seeded top-p decoding on `cpu`, `cuda`, or `auto`. |
| `build-engram` | Builds an immutable on-disk index of exact byte suffixes and their observed successors. |
| `search-verified` | Searches greedy and seeded byte continuations and applies the selected objective verifier. |
| `eval-livebench` | Scores local five-category task files or the built-in offline suite. |
| `eval-pillars` | Scores five offline pillars and checks comparable receipts for promotion drift. |
| `harvest-verified` | Writes exact, independently re-verified continuations to a raw training stream. |
| `solve` | Searches a bounded expression library and checks the output against the target bytes. |
| `import-skill` | Converts a compatible static donor checkpoint into a verified native skill. |
| `route-stream` | Forecasts from a saved multi-skill bank or named unified snapshots using the selected router. |
| `assimilate` | Trains a native byte skill from static donor-cache shards. |
| `assimilate-zero-exec` | Initializes a native skill from local or streamed safetensors without running the donor. Offers configurable student width and depth. |
| `weight-edit` | Inspects or ablates an attention subspace in a saved skill. |

## Five-pillar BPB scoring

```sh
python -m nexus_expanse.cli eval-pillars --snapshot model.pt --device cuda \
  --bpb-mode chunked --prose-eval eval-prose.bin --code-eval eval-code.bin \
  --instruction-eval eval-instruction.bin --math-eval eval-math.bin \
  --fw128-eval fw128.bin --corpus-manifest corpus_manifest.json
```

The default `--bpb-mode reference` retains the existing byte-stream scorer and receipt format. Chunked mode scores the same rated bytes in batched, independent causal context windows. Each window resets position and attention state. Its final position predicts the first byte of the following window. The routing prefix and end padding are excluded from the loss. Use a baseline receipt with the same BPB mode, resolved precision, context windows and inputs. Mixed scoring protocols are rejected.

Chunked mode uses native CUDA BF16 where available and FP32 otherwise. Use `--bpb-dtype fp32` to select FP32 explicitly. The attention scorer uses causal SDPA, computes the loss in FP32 and accumulates it in FP64. The deterministic probes continue to use the existing verifier path. Corpus manifests may declare a top-level `math_share` fraction or nest `share_pct` (0–100) or `share` (0–1) under `train.domains.math`. The promotion gate still checks the reported overlap counts and the 15% cap.

## Phase 13 warm-start and generation

```sh
python -m nexus_expanse.cli train --device cpu --corpus-dir ./data --directory ../nexus-warm --init-skill ../skill.pt --dim 64 --layers 4 --context 64 --until-complete --save-snapshot ../nexus-warm/unified.pt
python -m nexus_expanse.cli generate --snapshot ../nexus-warm/unified.pt --prompt-text "Hello" --max-bytes 128 --temperature 0.0 --top-p 0.9 --seed 42
```

Resume with the same initialization archive and training settings. The run binds the archive SHA-256 in epoch custody. Any stored static prior decays to zero during the first epoch. The exported unified snapshot contains the native model and its native memory state.

Use `--prompt-hex` for arbitrary bytes or `--prompt-text` for UTF-8. Generation returns JSON with exact output bytes in hex and a UTF-8 display string. Use a positive temperature for seeded nucleus sampling. Online adaptation is opt-in with `--adapt`. For up to 32 output bytes, default greedy generation matches `stream --no-adapt --continuation` from the same snapshot and prompt.

In the preregistered CPU DEV comparison, warm-start beat both scratch and shuffled initialization on pooled held-out BPB in 5/5 seeds. Independent scientific qualification remains open. [Preregistration](docs/PHASE13_WARMSTART_AND_GENERATE_PREREG.md) · [Unrounded results](evidence/phase13-warmstart-train-dev-001.json)

## Phase 14 fast generation and real corpus packaging

```sh
python -m nexus_expanse.cli generate --snapshot ../nexus-warm/unified.pt --prompt-text "Hello" --device cpu --max-bytes 128
python scripts/prepare_real_corpus.py --prose-dir docs --code-dir . --math-fallback-synthetic --size-mb 1.5 --out-dir ../nexus-real-corpus
```

Generation defaults to CPU. Use `--device auto` for CUDA when available. The JSON includes the selected device, prompt prefill time and decode time per byte. CPU greedy output matched `stream --no-adapt` in all five scored profiles. Decode was 18.71× faster at the median for those CPU rollover profiles. [Preregistration](docs/PHASE14_FAST_GENERATE_AND_REAL_CORPUS_PREREG.md) · [Unrounded results](evidence/phase14-fast-generate-dev-001.json)

Use the packaged directory as `train --corpus-dir`. The packager keeps input files or dataset records whole, separates train and eval, and verifies zero shared 32-byte windows across the six outputs. It records document counts, byte counts and SHA-256 digests in `corpus_manifest.json`. Supply `--math-dir` for real math text. The explicit fallback uses deterministic arithmetic records when local math is missing or insufficient. The optional `--hf-prose`, `--hf-code` and `--hf-math` flags accept `repo[:config]` and require the `datasets` package.

Phase 14B selects holdout documents from large pools using a seeded ranking based on shared 32-byte windows. A smaller pool can use a bounded search when ranking leaves too few bytes. Each candidate is a whole document, and publication requires an exact overlap check across all train and eval files. The offline regression covers 5,000 Hub-like records with repeated story prefixes and local files with shared imports.

## Phase 15 cosine training and repetition control

```sh
python -m nexus_expanse.cli train --corpus-dir ./data --directory ../nexus-cosine --init-skill ../skill.pt --dim 64 --layers 4 --context 64 --epochs 4 --steps-per-epoch 32 --lr 0.003 --lr-schedule cosine --until-complete --save-snapshot ../nexus-cosine/unified.pt
python -m nexus_expanse.cli generate --snapshot ../nexus-cosine/unified.pt --prompt-text "Hello" --seed 42 --temperature 0.7 --top-p 0.9 --repetition-penalty 1.5 --repeat-window 64
```

Training defaults to a constant rate of `0.003`. Cosine uses the committed optimizer step to resume the same schedule after a restart. Keep the rate and schedule fixed across invocations. Phase 15 raised the limits to width 512, eight layers, 1,024 steps per epoch, and 32 blocks per domain per batch. Phase 24 extends the geometry below.

Generation disables the penalty at `1.0`. Higher values scale the log scores of bytes present in the last `--repeat-window` bytes, including the prompt tail. The default window is 64 bytes and the supported range is 1–512. The five CPU DEV seeds passed exact resume and generation checks. Cosine lowered pooled held-out BPB in 2/5 seeds and raised the mean by 0.01255 BPB. [Preregistration](docs/PHASE15_COSINE_LR_AND_SAMPLING_PREREG.md) · [Raw results](evidence/phase15-cosine-lr-dev-001.json)

`generate --always-wake` keeps the neural path active for every prompt and generated byte. Use it when predictable transitions such as repeated indentation keep the default byte reader on its bigram fallback. It composes with the repetition penalty and reports `always_wake` in the generation JSON. With the flag omitted, default greedy generation retains byte-for-byte parity with `stream --no-adapt`.

## Phase 17 focused and raw-byte training (DEV)

With a six-file corpus, `--focus-domain math`, `code`, or `prose` draws all `3 × --batch-per-domain` sequences per update from that domain. The default `all` keeps the mixed batch. The evaluator still reports all three held-out domains. The exported byte memories fit only the selected training stream in focused mode.

For one arbitrary pair of raw byte files, use `--train-file` and `--eval-file` with no corpus directory. Each update uses `--batch-per-domain` sequences from the single stream. The files must be distinct, contain at least two bytes each, and have different SHA-256 digests. Both digests are bound to the run. The files can contain any byte values.

```sh
python scripts/prepare_real_corpus.py --single-dir ./capture.bin --size-mb 100 --out-dir ../nexus-stream-data
python -m nexus_expanse.cli train --train-file ../nexus-stream-data/stream-train.bin --eval-file ../nexus-stream-data/stream-eval.bin --directory ../nexus-stream-run --skill-backbone --until-complete --save-snapshot ../nexus-stream-run/unified.pt --snapshot-quant int8
```

Use `--single-hf REPO[:CONFIG]` to pack one Hub text stream. The packager verifies zero shared 32-byte train/eval windows before writing the split files and `corpus_manifest.json`. It may use less than the size cap to preserve intact records or raw spans and a leakage-free split.

In the matched CPU DEV study, focused prose beat mixed training in all five seeds and reduced mean held-out prose BPB by 0.50394. Mean held-out math BPB increased. Both new modes reproduced their final hashes and INT8 exports after cold resume. [Preregistration](docs/PHASE17_DOMAIN_FOCUS_PREREG.md) · [Raw evidence](evidence/phase17-domain-focus-dev-001.json)

## Phase 18 multimodal byte skills (DEV)

Train each receiver with `train --train-file ... --eval-file ... --snapshot-quant int8`. Supply the resulting snapshots to the router by name. Audio frames, image tiles, and telemetry packets use the same 256 byte IDs as text and code.

```sh
python -m nexus_expanse.cli route-stream --router hmm_bma \
  --skill-snapshot prose ../prose.pt --skill-snapshot code ../code.pt \
  --skill-snapshot audio ../audio.pt --skill-snapshot image ../image.pt \
  --input-hex 48656c6c6f --input-hex f00080ff
```

The router preserves one history across input chunks. It restores INT8 snapshot weights to FP32 for inference. `--bank` still loads saved banks. The Python `OpenWorldSkillBank` API can register a new receiver after observing a novelty window and adapting a clone of the base receiver.

In five offline CPU seeds, Sticky-HMM BMA beat the uniform mixture and best single model in every run. Mean settled routing accuracy was 89.6%. Telemetry triggered a new skill in 2/5 seeds, and both births lowered held telemetry BPB. Neither cleared all birth criteria, so the DEV verdict is **MIXED**. Each trained INT8 archive was at least 3.104× smaller than its FP32 counterpart. The four-skill bank occupied about 3.36 MB, while the single INT8 monolith occupied about 0.84 MB. The study used synthetic audio, images, and telemetry. [Preregistration](docs/PHASE18_MULTIMODAL_BYTE_SKILLS_PREREG.md) · [Raw evidence](evidence/phase18-multimodal-byte-skills-dev-001.json)

## Phase 19 disk-backed byte Engram (DEV)

Build the index from training bytes, then pass it to generation. A directory can contain raw text, code, or binary files. Suffix history restarts at each file.

```sh
python -m nexus_expanse.cli build-engram --input ../fit-bytes --out ../fit.sqlite
python -m nexus_expanse.cli generate --snapshot ../unified.pt --prompt-text "def " \
  --always-wake --engram-index ../fit.sqlite --engram-alpha 0.35
```

Use `--engram-index-sha256` with the build's reported `index_sha256` to reject a changed index. The default searches orders 12 down to 4 and requires at least two training occurrences with a successor. A miss leaves the original forecast unchanged. With an index, generation reports its digest and how many emitted-byte forecasts used it. Existing generation works as before with the index omitted.

In the five-seed CPU DEV study, average pooled held-out BPB fell from **4.9703 to 4.8994**, with a win in all five seeds. None of the ten prose/code cross-domain pairs worsened. The largest signed change across those pairs was **−0.00309 BPB**. These checks cover local repository text, synthetic arithmetic, and an 11.59 MiB lookup fixture. Live CUDA and multi-GB builds remain unverified. [Preregistration](docs/PHASE19_SSD_ENGRAM_MEMORY_PREREG.md) · [Raw evidence](evidence/phase19-ssd-engram-dev-001.json)

## Phase 20 verified test-time byte search (DEV)

```sh
python -m nexus_expanse.cli search-verified --snapshot ../unified.pt \
  --verifier arithmetic --prompt-text '123+45=' --always-wake --candidates 16 --max-bytes 8
```

For `--verifier python_fn`, end the prompt with a plain `def` signature and supply `--tests-json` as an inline list or local file of `{"args": [...], "expected": ...}` cases. Candidates may supply a `return` continuation or one matching function definition. The verifier interprets a bounded AST and checks every supplied case. Search ranks passing candidates by causal log probability. When none pass, the result explicitly reports `verified: false` and returns the highest-logprob candidate it tried.

The five-seed CPU DEV comparison solved **6/80, 15/80, and 18/80** tasks at `K=1,8,16`, respectively, with the same counts in the Engram arm. All solves were arithmetic. Python remained at **0/30** under both arms at every budget. The `K=16` arm spent about **16×** the `K=1` candidate time. [Preregistration](docs/PHASE20_VERIFIED_TEST_TIME_SEARCH_PREREG.md) · [Raw evidence](evidence/phase20-verified-search-dev-001.json)

## Phase 21 local five-category scoreboard (DEV)

```sh
python -m nexus_expanse.cli eval-livebench --snapshot ../unified.pt \
  --builtin-dev-suite --always-wake --candidates 16
```

Use `--tasks-jsonl ../questions.jsonl` for local LiveBench-shaped rows. Each row identifies a `question_id`, `category`, and single text prompt in `turns`. Custom tasks can provide the matching `verifier` and `spec` or Python `tests`. The report lists uncovered rows with reasons and reports the macro average across categories with graded rows. Official grading rules and leaderboard scores are outside this local report. [Task schema](docs/ARCHITECTURE_V1.md#phase-21-local-five-category-scoreboard)

The CPU DEV macro score improved in **5/5 seeds**, from **1.33% to 7.33%**. With 30 held tasks per category across seeds, `K=16` solved **9 math**, **1 coding**, and **1 instruction following** task. Reasoning and table formatting each scored **0/30**. Cumulative candidate time rose from 3.26 s to 66.52 s. [Preregistration](docs/PHASE21_LIVEBENCH_VERIFIERS_PREREG.md) · [Raw evidence](evidence/phase21-livebench-verifiers-dev-001.json)

## Phase 22 verified trace harvesting (DEV)

```sh
python -m nexus_expanse.cli harvest-verified --snapshot ../unified.pt \
  --tasks-jsonl ../train-tasks.jsonl --eval-file ../held.bin --always-wake \
  --candidates 16 --out-bin ../verified.bin --out-jsonl ../verified-audit.jsonl
```

Use training-only task rows or `--builtin-train-suite`. The optional `--eval-file` rejects shared 32-byte windows before publication, including windows across trace joins. The JSONL audit binds each accepted record to its byte range and output digest. A nonempty `verified.bin` is compatible with `train --train-file`. An empty harvest reports zero accepted tasks and has no training data.

The offline run kept **59/200** traces, all independently re-verified. Verified adaptation beat both controls in **1/5 seeds** at `K=1` and **2/5** at `K=16`, yielding **MIXED**. Greedy held macro accuracy stayed at **2.00%**, and `K=16` moved from **9.33% to 10.67%** versus the unchanged base. [Preregistration](docs/PHASE22_VERIFIED_SELF_DISTILLATION_PREREG.md) · [Raw evidence](evidence/phase22-verified-self-distillation-dev-001.json)

## Phase 22B clean-memory decode and Windows Engram support

```sh
python -m nexus_expanse.cli generate --snapshot ../unified.pt --prompt-text 'Once upon a time' \
  --always-wake --no-episodic --max-bytes 64
```

`generate`, `search-verified`, `eval-livebench`, and `harvest-verified` accept `--no-episodic` and report its value in JSON. It bypasses the snapshot's episodic forecast and online episodic updates for the decode session. The neural or patch forecast still drives decoding, and an optional `--engram-index` can still contribute. With the flag omitted, generation retains its existing parity with `stream --no-adapt`.

SSD Engram opening compares path identity before hashing and after connecting. It also checks the number of bytes hashed against the file size. This handles the Windows NTFS descriptor-ID mismatch and detects file replacement or size changes during open. [Architecture](docs/ARCHITECTURE_V1.md#phase-22b-clean-memory-decoding-and-engram-identity)

## Phase 23 fine-tuning from a native snapshot (DEV)

```sh
python scripts/prepare_reasoning_curriculum.py --out-dir ../curriculum --size-mb 1 --seed 3701
python -m nexus_expanse.cli train --init-snapshot ../pretrained.pt \
  --train-file ../curriculum/stream-train.bin --eval-file ../curriculum/stream-eval.bin \
  --directory ../nexus-finetune --epochs 2 --epoch-limit 1 --until-complete \
  --lr 0.001 --lr-schedule cosine --save-snapshot ../nexus-finetune/unified.pt --snapshot-quant int8
```

`--init-snapshot` loads neural weights from a verified FP32, FP16, or INT8 unified snapshot and starts a fresh optimizer. Omitted geometry comes from the archive. Explicit width and depth must match. Context can grow, keeping the learned position rows. Keep using the same source archive to resume. The curriculum writes balanced, verifier-checked train and eval streams and verifies their exact 32-byte separation from each other and the built-in DEV prompts and answers.

All five scoped CPU runs reproduced the uninterrupted INT8 export after cold resume. The scientific result was **MIXED** under the preregistered rule. Fine-tuning improved one seed at `K=16`, while aggregate solves fell from **3/150 to 1/150**. Greedy and all four non-math categories stayed at zero. [Preregistration](docs/PHASE23_SNAPSHOT_FINETUNE_PREREG.md) · [Raw evidence](evidence/phase23-snapshot-finetune-dev-001.json)

## Phase 24 scratchpad grading and training scale (DEV)

`search-verified` and `eval-livebench` accept `--allow-think`. The verifier grades the bytes after the first closing `</think>` when a continuation starts with `<think>`. An unclosed block fails. Untagged answers use the existing rules. Use the offline curriculum builder to include worked math and logic examples.

```sh
python scripts/prepare_reasoning_curriculum.py --out-dir ../scratchpad-curriculum --size-mb 1 --seed 3801 --include-think
python -m nexus_expanse.cli eval-livebench --snapshot ../unified.pt --builtin-dev-suite --allow-think --always-wake --no-episodic
```

`train` accepts widths 32–1024 in increments of 32 and layer depths 2, 4, 6, 8, 12, and 16. Select `--use-sdpa` or `--skill-backbone` for a fresh attention model at depths other than two. Set `--n-heads` to 4, 8, or 16, with four as the default for fresh training. `--grad-accum` accepts 1–32 micro-batches per optimizer update. `--grad-checkpoint` recomputes layer activations during training.

The largest CPU fixture had 139,134,992 parameters. It produced finite three-byte logits and a 141,316,269-byte INT8 archive. The eight-head CPU training case with two micro-batches per update matched epoch hashes, final weights, and INT8 bytes after cold resume. The curriculum passed 660/660 verifier checks with zero shared 32-byte windows.

The five-seed scientific DEV verdict was **FAIL**. The direct and scratchpad curricula scored **0/60 and 0/60** at K=1 and **0/60 and 0/60** at K=16, respectively. Live 12 GB CUDA training and official LiveBench performance remain unmeasured. [Protocol](docs/PHASE24_COT_AND_SCALING_PREREG.md) · [Raw results](evidence/phase24-cot-and-scaling-dev-001.json)

## Phase 25 LiveBench JSONL and distillation (DEV)

The opt-in Hub export uses the five LiveBench test splits. It records the Hub revisions, row counts by category and release, and the JSONL SHA-256 in a sidecar manifest. Omit `--release-date` to export all available dates. Install the optional `datasets` and `huggingface_hub` packages for Hub inputs.

```sh
python scripts/fetch_livebench_jsonl.py --out ../livebench.jsonl
python -m nexus_expanse.cli eval-livebench --snapshot ../unified.pt --tasks-jsonl ../livebench.jsonl --allow-think
python scripts/prepare_distill_corpus.py --out-dir ../distill --input-jsonl ../traces.jsonl --exclude-jsonl ../livebench.jsonl --size-mb 3 --seed 42
python -m nexus_expanse.cli train --init-snapshot ../unified.pt --train-file ../distill/stream-train.bin --eval-file ../distill/stream-eval.bin --directory ../distill-train
```

The adapter reports local exact grading for supported rows and lists uncovered rows with their task, release, and reason. Coding coverage requires complete bounded argument/expected tests for the native pure Python verifier. The packager consumes structured prompt, optional reasoning, and answer fields. Use `--hf-dataset REPO[:CONFIG]` for opt-in streaming of training records. With `--exclude-jsonl`, both output streams are checked for exact 32-byte overlaps against every prompt and answer representation in the file, including rows the evaluator cannot grade.

Offline verification passed seven supported fixtures across five categories and reported five uncovered fixtures. It rejected both injected records, trained from the resulting files, and scored the same JSONL from the resulting INT8 snapshot. This qualifies the adapter and packager on local fixtures. [Protocol](docs/PHASE25_OFFICIAL_LIVEBENCH_PREREG.md) · [Raw evidence](evidence/phase25-official-livebench-dev-001.json)

## Phase 26 LiveBench coverage and checkpoint retention

LiveBench JSONL accepts prompts up to 16,384 UTF-8 bytes through the model's existing rolling context. Local grading covers bounded Zebra references, AMC and AIME answers, and other supported competition math references. Expanded IFEval checks cover quotation, exact endings, titles, postscripts, sentence counts, sections, paragraph openings, JSON, capitalization, punctuation, highlights, placeholders, and repeated prompts. External coding harnesses still appear in the unsupported list.

Add `--keep-last-checkpoint` when starting a training run. Use the same flag when resuming it. After a successor epoch verifies on disk, training removes its predecessor's epoch `.pt` file and retains the JSON custody records. Budget space for the old and new epoch blobs during the write. The usual final model and optional unified export take separate space.

## Phase 27 verified search batching and stop handling

`search-verified` and `eval-livebench` ignore a whitespace-only stop delimiter until the candidate emits answer content. With `--allow-think`, the answer begins after the closing `</think>`. This lets a candidate such as `\n\n42\n\n` reach the grader. The output retains the generated bytes.

With `--always-wake --no-episodic` on an attention snapshot, verified search prefills the prompt once and advances the candidates in a shared batch on CUDA. CPU search uses the same shared prefill with a scalar greedy lane to preserve exact parity with `generate`. An optional `--engram-index` remains available. Episodic memory and `--adapt` use independent serial candidates.

The offline K=8 timing fixture uses one CPU thread and a width-64, two-layer dense attention model. It compares end-to-end search time and checks that the greedy bytes match. Compare wall time when measuring latency, because per-candidate timings overlap during batched search. Phase 27 CUDA timing and the official LiveBench retest remain open. [Offline fixture](tests/test_phase27_batched_verified_search.py) · [Owner Windows baseline](docs/LIVE_COLAB_RECEIPTS.md#windows-11-rtx-5070-ti-1391m-snapshots-and-livebench-baseline)

## Phase 29 training regularization and scaled standalone skills

`train --vicreg-weight 0.05` adds a variance floor and covariance penalty to the final pre-norm training features. The default weight is zero. The five-seed CPU DEV run improved effective rank in 5/5 seeds, raised held-out BPB by 0.00816, and left the unique eight-gram ratio unchanged at about 0.87%. It met the preregistered gate. Both arms remained highly repetitive. [Exact per-seed results](evidence/phase29-vicreg-dev-001.json)

`assimilate-zero-exec --student-dim 1024 --student-layers 16 --snapshot-quant int8` exports a 16-head standalone skill. The 512×8 shape also uses 16 heads. Verify the exported file with `verify --snapshot PATH --snapshot-sha256 HASH`. To warm-start, pass `train --init-skill PATH` with the matching `--dim`. Offline fixtures streamed one donor shard at a time and verified both INT8 archives after removing the donor files. [Architecture](docs/ARCHITECTURE_V1.md#phase-29-vicreg-and-scaled-zero-exec-assimilation)

## Release-candidate evidence

The Phase 21 CPU DEV scoreboard and Phase 22 self-distillation experiment are linked above. The Windows RTX 5070 Ti receipts include **1.4363 BPB** on held-out FineWeb-Edu and **0.0%** on the local five-category DEV suite for the same uninstructed prose snapshot. The owner later recorded a separate **0/20** official-task baseline on a 139.1M-parameter OpenOrca fine-tune. The post-fix evaluation and independent scientific qualification remain open. [Owner Windows receipts](docs/LIVE_COLAB_RECEIPTS.md)

## Windows consumer-GPU launch

With CUDA-enabled PyTorch, place `math-train.bin`, `math-eval.bin`, `code-train.bin`, `code-eval.bin`, `prose-train.bin`, and `prose-eval.bin` in `data`. Use separate train and evaluation files. The example covers roughly one pass over up to 4 MiB per training domain. Use a local NTFS run directory outside the clean source checkout.

```powershell
python -m nexus_expanse.cli train --device cuda --dtype bf16 --corpus-dir .\data --directory ..\nexus-gpu-run --dim 64 --context 256 --batch-per-domain 4 --steps-per-epoch 64 --epochs 64 --epoch-limit 1 --until-complete --save-snapshot ..\nexus-gpu-run\unified.pt
```

Use `--dtype fp32` if the device lacks native BF16. Repeat an interrupted run with identical source, bytes, device and training settings to resume from the last fully committed epoch. The exact training receipt and unified CPU snapshot are written when training completes. The owner recorded FP32 and BF16 512×8 runs on an RTX 5070 Ti with exact snapshot verification. [Scaling protocol](docs/GATE17_PREREG.md) · [Owner Windows receipt](docs/LIVE_COLAB_RECEIPTS.md#windows-rtx-5070-ti-laptop-gpu-training-and-generation)

## Snapshot weight storage

Use `train --save-snapshot PATH --snapshot-quant fp16` or `int8` to reduce the exported snapshot size. The default `fp32` retains the existing archive bytes and reads as `fp32` in verification JSON. Compressed archives record their storage mode. FP16 stores matrix and higher-rank neural weights in half precision. INT8 uses symmetric per-output-channel scales. Biases, norms, adaptive memories, and the stream cursor retain their original precision. Both encodings restore to FP32 for inference, including `generate --always-wake`.

```sh
python -m nexus_expanse.cli verify --snapshot ../unified.pt --save-snapshot ../unified-int8.pt --snapshot-quant int8
```

The export reports exact parity for the stored representation after restore. Quantization can change probabilities relative to the source FP32 weights. The training export's `neural_state_sha256` identifies the original training checkpoint, and `snapshot_sha256` identifies the exported archive.

On the offline trained 256×6 fixture, the FP16 archive was 1.94× smaller and the INT8 archive was 3.63× smaller. The largest absolute held-out BPB change across the three domains was 0.000089 for FP16 and 0.002095 for INT8.

<details>
<summary>Historical research and API notes</summary>

## Baseline custody

Original archive SHA-256: `241b0c365a2d46eea49e06cf5337f06798250b7561de5ccce9574c59f684119e`.
Original import: `bb22c229aebae264d5b85fcc5e5a16901bbfeae8`, tree `fce3c3d7fd89f2996a15bfbc4685115353552b62`.
`gate1_results.json` is imported historical evidence, not a reproduced result. The original benchmark uses an unavailable local Yggdrasil path and an external hard-coded dense score. It is retained unchanged.

## Engineering

Python with PyTorch and pytest. Run `python -m pytest -q`. The new qualification preflight only checks explicit train/validation byte files and emits their SHA-256 identities; it does not train or consume a held-out scientific trial.

`python benchmarks/qualification_preflight.py --train PATH --validation PATH --output NEW.json`

## Research status

The initial import lacked a checkpoint, frozen source corpus, independently reproduced dense control and scientific first-use authorization. Keep original evidence immutable. [Historical research notes](docs/RESEARCH.md)

## Matched development ablation

`python benchmarks/ablation_dev.py --output /path/to/new-evidence.json` runs a CPU-only, three-seed comparison on embedded, known synthetic fixtures. It trains dense and Monarch variants with and without gating, matches non-FFN initialization and optimizer steps, and clones trained state for six online/static ablations per variant plus memory-only controls. It requires a clean Git tree and exclusive output creation. The results are development diagnostics, not held-out evidence, equal-FLOP comparisons or a reproduction of Gate 1. Reported tensor bytes exclude episodic Python storage. The original default model and benchmark are preserved; callers may now explicitly select a dense FFN and use frozen fast weights without resetting them.

## Opt-in bounded episodic memory

`from nexus_expanse import BoundedEpisodicByteMemory`; assign `model.episodic = BoundedEpisodicByteMemory(max_contexts=4096)` to opt in. The context budget evicts least recently observed contexts, not least recently read contexts. `memory.save(Path('new-memory.json'), max_bytes=2_000_000)` writes an exclusive-create versioned JSON snapshot. `BoundedEpisodicByteMemory.load(path, max_bytes=2_000_000, max_contexts=4096)` checks the externally supplied limits. It restores episodic state only, not neural parameters or Hebbian weights. The byte limit applies to serialized data, not live allocator size, and the context cap applies after each observation. Eviction can cause forgetting; do not confuse exact checkpoint replay with learned retention under interference. No deployment or automatic checkpointing is enabled.

## Opt-in adaptive arbitration

Pass a fresh `ReliabilityArbitrator(bins=1)` as `arbitrator` to `evaluate_streaming`, with `online_arbitration_update=True` to adapt after each scored byte. The optional four-bin version separates reliability by memory confidence. Both start at equal odds and use a fixed 1% share to permit recovery from a shift. A caller may keep the instance or freeze updates; arbitration state is not part of the model checkpoint. The original fixed blend remains the default; `mem_blend_cap` applies only to that rule. Run `python benchmarks/arbitration_dev.py --output NEW.json` on the known synthetic development fixture. No held-out data, Hebbian adaptation, or scientific first-use is included in this comparison.

## Stronger training development diagnostic

`python benchmarks/complementarity_dev.py --output NEW.json` runs a bounded 12-epoch, three-seed comparison of dense/Monarch with/without gating, on the prior synthetic fixture and a constructed complementary fixture. Adaptive fusion beats the standalone controls on the latter, but dense full leads and the original gated Monarch still does not beat memory alone in mean BPB. The 40-epoch attempt timed out without complete evidence. This diagnostic deliberately favors different experts in different regions; it is not a held-out trial or a context-matched strongest-control comparison. See `docs/RESEARCH.md` and `evidence/complementarity-dev-001.json`.

## Opt-in fast-weight checkpoint (CPU float32)

`save_fast_weights(model, path, max_bytes=40000)` and `load_fast_weights(model, path, max_bytes=40000)` preserve the bounded fast tensor and update count. Supply the exact same neural backbone, inference settings, adapter configuration, source implementation and PyTorch version on restore. The checksum is corruption detection, not authentication. The file is exclusively created; no automatic checkpoint or overwrite. Restore checks the externally supplied size budget, identity, finite values and clamp range before mutating state. After restore use `evaluate_streaming(..., use_fast_weights=True, reset_fast_state=False)`; the original default still resets fast weights. This is not a complete model, episodic memory, or arbitration checkpoint. GPU and cross-platform restore are unqualified. Use a quiescent model during save/restore; concurrent writers are unsupported. Run `python benchmarks/fast_retention_dev.py --output NEW.json` for the known synthetic A/B/A diagnostic. Cold checkpoint replay works, but interference persists; see the research notes.

### v0.6 — interference decomposition (development only)

Optional `ContextBankFastWeightAdapter` uses disjoint hidden-feature slices and causal suffix hashing with the same fast tensor capacity. It did not pass retention on the known A/B fixture. Shared fast weights with decay disabled passed provisional retention and B-learning thresholds in all three seeds; default behavior is unchanged. See `evidence/interference-dev-001.json` and `docs/RESEARCH.md` for controls, caveats and next steps. Source-bound v0.5 fast checkpoints are not automatically compatible with v0.6.

### v0.7 longitudinal development diagnostic

`python benchmarks/longitudinal_dev.py --output results/longitudinal-new.json` (create `results/` first; use a clean tree and new output path). Eight regimes, two acquisition passes, three seeds, two cue conditions and four controls. Target-byte retention gate **FAIL** for all arms; no-decay improves average target prediction but does not prevent forgetting. No observed clamping does not establish absence of long-term saturation. See `docs/RESEARCH.md` and `evidence/longitudinal-dev-001.json` for exact provenance, limitations and full trajectories. No change to model defaults.

### v0.8 — selective consolidation (development only)

`nexus_expanse.consolidation.ConsolidatingMemory` is an opt-in episodic-memory policy with exact serialized byte accounting, full-context LRU/support eviction, and sparse suffix support. It is not wired into default model behavior. Run `python benchmarks/consolidation_dev.py --output /path/to/new-output.json` from a clean source checkout (exclusive new output). See `docs/RESEARCH.md` and `evidence/consolidation-dev-002.json` for source-pinned results. Sparse support improves final synthetic target-byte accuracy substantially against full-budget LRU, but all arms fail the predeclared worst-case retention limit. No scientific qualification or deployment.

### v0.9 — projected neural plasticity (development only)

Optional `ProjectedFastWeightAdapter(dim, lr=..., rank=8)` can replace `model.fast_weights`. It freezes confident observed directions and projects later no-decay Hebbian updates orthogonally, with bounded scalar updates. Checkpoint stores basis and weights; prior source-bound checkpoints are not migrated. `python benchmarks/plasticity_dev.py --output /path/to/new-output.json` reuses the common comparison harness. Both ranks fail acquisition/retention and predict worse than decay-free shared weights; no default changes. See `evidence/plasticity-dev-001.json` and `docs/RESEARCH.md`.

**Historical engineering blocker before the Gate 1 repair:** existing gated prefix invariant failed final regression; deterministic 100-seed diagnostic reproduces 16 identical failures on v0.8 and v0.9. Run `python benchmarks/prefix_causality_dev.py` (expected nonzero until repair). No scientific or deployment acceptance. See `evidence/prefix-causality-dev-001.json`.

</details>

## Phase 52 inline tools (audit branch)

`search-verified`, `eval-ladder` and `harvest-verified` accept `--inline-tools` and `--max-inline-tools` (default 3). Candidate-emitted `<calc>expression</calc>` and `<py>return expression</py>` blocks receive a bounded `<out>value</out>` frame during decoding. The frame consumes the byte budget and advances the candidate cursor before continuation. Python runs through the existing subprocess AST sandbox. Invalid or unsafe calls produce ERROR. A complete frame requires at least 15 remaining bytes.

Enabled candidates use sequential cursors. The omitted flag preserves the existing decoding path. The corrected five-seed scripted integration gate passed 5/5 with exact INT8 restore and zero prefix differences. The initial invalid control receipt is retained. Learned tool-use accuracy and CUDA performance remain unmeasured. [Protocol](docs/PHASE52_INLINE_TOOLS_PREREG.md) · [Receipt](evidence/phase52-inline-tools-dev-001.json)
