# Phase 78 multi-layer surgery and DoLa CPU development gate

Freeze this source and protocol as a clean direct child of Phase 75 `33e12aa9e21a7fa7888f18099ffb52fc1ec83673` before scoring. This is a synthetic CPU comparison. Independent generalist, GPU performance and deployment qualification remain separate.

## Matched edit comparison

- Seeds 9001–9005. Train the identical Phase 75 width-64, lower-width-48, six-layer cut-4 backbone for 64 FIT updates. Use the matched seeded initialization, batches, optimizer, and existing Phase 65 corpus manifest. The frozen Phase 75 edit, unseen paraphrase, projector and held-out anchor fixtures are reused. They have audited disjoint 32-byte windows and protected math byte shares. Native dense, cut-4 and 1024/768 geometry compatibility is checked in regression tests.
- Compare the base, the existing single-layer Phase 75 protected edit at highest layer 5, and the Phase 78 spread across layers 4 and 5. The old CPU path retains 24 target steps and L2 0.02 for flag-off archive parity. The opt-in arm uses 40 target steps and L2 0.005 at layer 5, followed by sequential residual updates with protection recomputed for each layer. Use damped ridge 0.1. The matched unconstrained spread uses the same optimized target vectors and layer sequence with projection disabled.
- Each edit-winning seed must strictly improve both direct exact match and target BPB versus Phase 75, and reach 80% exact match or at least double a positive control rate. Doubling is undefined at zero, so that control requires 80%. Unseen paraphrase exact match must hold or improve and paraphrase BPB must hold or improve against the same control. Protected held-out anchor drift must be at most +0.01 BPB and strictly below unconstrained drift. At least four seeds must pass all three requirements. Report each domain and preserve all negative measurements.
- CUDA runs compact batched observed activations and target optimization on device, using FP32 covariance and ridge solves. The new CPU path evaluates the established native activations and uses FP64 ridge math. Exports and exact verification run on CPU and report separate timing. A 135.5M sub-five-second CUDA result requires the actual target hardware and bound snapshot.

## DoLa comparison

- Tap zero-based layer 3, with alpha 0.5 and deep plausibility 0.1, against the same snapshot with DoLa disabled. Compute two readouts with the existing head and retain a fixed shallow residual only for upper-boundary taps. No extra attention keys or values are created. Lower taps are compatible with an existing rolled INT8 cursor. Upper taps support fresh and pre-eviction cursors; the immutable native schema lacks the old upper shallow residual for an already-evicted snapshot cursor.
- Check two synthetic factual statements using a hand-set contrast fixture. Each prompt states its label and ends in a distinct cue; the frozen toy readout arranges a plausible deep distractor with stronger shallow support. This is a causal decode and decision control. Report exact output bytes and the success count on each seed.
- Time 24-byte native cache decode on the corresponding trained narrow-stem snapshot, with the same context and Fast-KV option in both arms. Use two untimed warmups, eight alternating pairs, and the ratio of total decode times. Exclude model loading and prefill. DoLa must hold or improve factual matches, match ordinary/Fast-KV and INT8 replay exactly, allocate zero additional attention KV, and stay within 1.10× on all five seeds.
- Require bare offline `pytest -q` with zero warnings, donor forwards zero, and zero discrepancy across 100 prefix probes each for the base, the edited weights, and lower and upper DoLa. Compare native snapshots and legacy CPU edit receipts against the clean Phase 75 and v3.15.0 reference fixtures. Keep overall CPU and deployment verdicts separate.

```sh
PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python benchmarks/phase78_memit_and_dola_gate.py \
  --parent /path/to/phase75 --release /path/to/v3.15.0 --out /external/phase78.json
```

## Frozen fixture digests

```json
{
  "phase75": {
    "corpus": {
      "splits": {
        "fit": {
          "prose": {
            "bytes": 40960,
            "sha256": "d04cb66e0021c49e9f77929415d81cc1a9c5e0878f231d5d1ed3f795452b1364"
          },
          "code": {
            "bytes": 25600,
            "sha256": "e170ba7f3eb430a291b25a019bd43ea30fa34df2aab0bfd9390ef722118dde31"
          },
          "instruction": {
            "bytes": 20480,
            "sha256": "b86f0d7c4b185bf8012e1f9992f8f152d46666a7a332962c8de4267fa45c391c"
          },
          "math": {
            "bytes": 15360,
            "sha256": "bdfabf3bdd791852eaef3425c22cbd7f2d94c79962524418ddda302becd04be2"
          }
        },
        "check": {
          "prose": {
            "bytes": 7680,
            "sha256": "2248e3b205e35ce7bb0eef7eb2c5fcae0a375644455331951d875041941b0df7"
          },
          "code": {
            "bytes": 4800,
            "sha256": "02cebe80439c609e4aa78b0005a78cc78bf8eda0e36e8ac6c91db688506c53e8"
          },
          "instruction": {
            "bytes": 3840,
            "sha256": "6b20ffd6f0a3d13d73344ad43b07124d27e3057ec4e7806df09fba8cff093c71"
          },
          "math": {
            "bytes": 2880,
            "sha256": "dd24935fdb561f1ecbebb3e6ab0ecb44f164c1dfe3b896a425a36fc4a04fda93"
          }
        }
      },
      "shared_32_byte_windows": {
        "prose": 0,
        "code": 0,
        "instruction": 0,
        "math": 0
      },
      "pairwise_shared_32_byte_windows": {
        "fit/prose vs fit/code": 0,
        "fit/prose vs fit/instruction": 0,
        "fit/prose vs fit/math": 0,
        "fit/prose vs check/prose": 0,
        "fit/prose vs check/code": 0,
        "fit/prose vs check/instruction": 0,
        "fit/prose vs check/math": 0,
        "fit/code vs fit/instruction": 0,
        "fit/code vs fit/math": 0,
        "fit/code vs check/prose": 0,
        "fit/code vs check/code": 0,
        "fit/code vs check/instruction": 0,
        "fit/code vs check/math": 0,
        "fit/instruction vs fit/math": 0,
        "fit/instruction vs check/prose": 0,
        "fit/instruction vs check/code": 0,
        "fit/instruction vs check/instruction": 0,
        "fit/instruction vs check/math": 0,
        "fit/math vs check/prose": 0,
        "fit/math vs check/code": 0,
        "fit/math vs check/instruction": 0,
        "fit/math vs check/math": 0,
        "check/prose vs check/code": 0,
        "check/prose vs check/instruction": 0,
        "check/prose vs check/math": 0,
        "check/code vs check/instruction": 0,
        "check/code vs check/math": 0,
        "check/instruction vs check/math": 0
      }
    },
    "edit_jsonl_sha256": "447d5ee225c32e0ad1282242db104926416a0a7b4658d12f2e5821118816030f",
    "paraphrase_sha256": "a7092694519edd173873618725b3d1e0eda8f2e6da4ada39245b1968493787d8",
    "projection_anchor": {
      "bytes": 1600,
      "sha256": "5e91e5ec481957cbba6966bcf0e5432911e7239ac2d55c2dfbd000952413397d",
      "shared_32_byte_windows": 0
    },
    "heldout_anchor": {
      "prose": {
        "bytes": 1280,
        "sha256": "9d6f2e0e63c5c48174bacd3ea4abaf562b0d29796c759fab08a61d45ba1acc13"
      },
      "code": {
        "bytes": 800,
        "sha256": "04536920943240c1f69813e35e043854f7963b5108376d6858ed0e12904b58d8"
      },
      "instruction": {
        "bytes": 640,
        "sha256": "77c50f4bb908c5f083c62b61627c1142e6b2aff98b7b00a73aa16e67ef7c5091"
      },
      "math": {
        "bytes": 480,
        "sha256": "6165254f04662e458fbd9986d125bd39cb2e786f4d7763efa0a7f1680cb639f7"
      }
    },
    "fixture_tasks": 8,
    "math_tasks": 1,
    "math_byte_shares": {
      "direct": 0.0856269113149847,
      "paraphrase": 0.119533527696793
    },
    "shared_edit_paraphrase_prompts": 0,
    "shared_32_byte_windows": 0
  },
  "factual_fixture_sha256": "a06d1f593272d710382628727bf9e9b487401e77832ffe2ea6af3f661d1af885",
  "latency_prompt_sha256": "e3c0bef9a1a2160ef8ea02cfe0db6e1e407918a2fb61ef6ed363896ec840916f",
  "latency_suffix_sha256": "e3536a23b96a6a0e36355ec6fd4c982df006d41bfd0da343ab7ad7cb219eec39"
}
```
