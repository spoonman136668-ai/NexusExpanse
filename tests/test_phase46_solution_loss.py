"""Loss labels use raw coordinates and retain record boundaries."""

import math

import pytest
import torch

from benchmarks.gate17_gpu_scaling_harness import (
    Geometry, accumulated_update, loss_for, make_batch, model_for,
)
from nexus_expanse.solution_loss import index_corpora, markers, selected_bytes
from nexus_expanse.vicreg import VICReg

CPU = torch.device("cpu")


@pytest.mark.parametrize("marker", ["Answer:", "\n\nSolution:\n", "### Response:\n", "Réponse:"])
def test_separator_and_full_corpus_alignment(marker):
    delimiter, sep = markers(marker, "\n\n")
    a, b = b"first?" + delimiter, b"second?" + delimiter
    raw = a + b"one" + sep + b + b"two" + sep
    index = index_corpora({"x": raw}, (delimiter, sep))
    expected = (False,) * len(a) + (True,) * 5 + (False,) * len(b) + (True,) * 5
    for context in (7, 13, len(raw)):
        rows = [(raw, block) for block in range((len(raw) - 2) // context + 1)]
        batch, keep, count = make_batch(rows, context, CPU, solution_index=index, fallback=False)
        assert count == len(raw) - 1
        for i, (_, block) in enumerate(rows):
            start = block * context + 1
            wanted = expected[start:start+context]
            assert keep[i].tolist() == [*wanted, *([False] * (context-len(wanted)))]
            assert bytes(batch[i, 1:1+len(wanted)].tolist()) == raw[start:start+len(wanted)]


def test_prompt_only_fallback_and_absent_eval_targets():
    raw = b"question without its answer"
    opts = index_corpora({"x": raw}, markers("Answer:", "\n\n"))
    rows = [(raw, 0), (raw, 1)]
    batch, normal, n = make_batch(rows, 16, CPU)
    other, kept, measured = make_batch(rows, 16, CPU, solution_index=opts)
    _, evaluation, _ = make_batch(rows, 16, CPU, solution_index=opts, fallback=False)
    assert torch.equal(batch, other) and torch.equal(normal, kept)
    assert selected_bytes(rows, 16, opts) == n == measured
    assert not evaluation.any()


def test_masked_update_with_sdpa_accumulation_checkpointing_and_vicreg():
    raw = b"prompt Answer:xyz\n\nlong question without anything else\n\n"
    geometry = Geometry(81, 32, 16, 1, 1, 1, 1, grad_accum=2, grad_checkpoint=True)
    model = model_for(geometry, "causal_attention_monarch", CPU, use_sdpa=True)
    options = index_corpora({"x": raw}, markers("Answer:", "\n\n"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    updates = [[(raw, 0)], [(raw, 1)]]
    # The first chunk is cut within the solution and the second begins inside it.
    sizes = []
    for rows in updates:
        batch, mask, _ = make_batch(rows, geometry.context, CPU, solution_index=options)
        assert math.isfinite(float(loss_for(model, batch, mask, "fp32", CPU).detach()))
        sizes.append(int(mask.sum()))
    assert sizes == [3, 2] and sum(sizes) == sum(selected_bytes(rows, 16, options) for rows in updates)
    loss, raw_bytes = accumulated_update(model, optimizer, updates, geometry, "fp32", CPU,
                                          solution_index=options, vicreg=VICReg(.02))
    assert math.isfinite(loss) and raw_bytes == 32


@pytest.mark.parametrize(("left", "right"), [("", "\n\n"), ("A", ""), ("x", "x"), ("z"*257, "\n\n")])
def test_invalid_boundaries(left, right):
    with pytest.raises(ValueError, match="distinct"):
        markers(left, right)
