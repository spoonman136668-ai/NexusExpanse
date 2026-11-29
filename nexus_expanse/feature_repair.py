"""Export a self-contained snapshot with one SAE-directed affine repair."""

import math

import torch

from nexus_expanse.checkpoint_transport import ImportedSkill
from nexus_expanse.concept_sae import collect_residuals, encode, sha256
from nexus_expanse.diagnostic_archive import backbone_of, context_of
from nexus_expanse.weight_editing import dampen_affine_output

DEFAULT_PROMPT = b"Repair diagnostic prefix."
DEFAULT_EVAL = bytes(range(256)) * 2


def repair_feature(model, sae, feature_id, scale):
    if type(feature_id) is not int or not 0 <= feature_id < sae["features"]:
        raise ValueError("SAE feature ID is outside the dictionary")
    backbone = backbone_of(model)
    layer_idx = sae["layer"]
    layer = backbone.layers[layer_idx]
    direction = sae["decoder"][feature_id]
    if hasattr(layer, "attn"):
        target = "attn.out_proj"
        affine = layer.attn.out_proj
    else:
        target = "output_proj"
        affine = layer.output_proj
    audit = dampen_affine_output(affine, direction, scale)
    # Unified snapshots contain cached forecasts from the previous weights.
    reset = scale != 1.0 and not isinstance(model, ImportedSkill)
    if reset:
        model.reset_context()
    return dict(feature_id=feature_id, layer=layer_idx, target_module=target, scale=scale,
                cursor_reset=reset, **audit)


def _logits(model, raw):
    tokens = torch.tensor([list(raw)], dtype=torch.long)
    if isinstance(model, ImportedSkill):
        return model(tokens)[0]
    return model.forward_neural(tokens)[0][0]


@torch.inference_mode()
def repair_metrics(model, sae, feature_id, prompt, holdout, *, target_byte=None):
    window = min(sae["window"], context_of(model))
    prefix = prompt[-window:]
    residuals = collect_residuals(model, prefix, (sae["layer"],), window)[sae["layer"]]
    activation = float(encode(sae, residuals[-1])[feature_id])
    logits = _logits(model, prefix)[-1]
    target_byte = int(logits.argmax()) if target_byte is None else target_byte
    nll, count = 0.0, 0
    # Use independent causal windows. Reuse a boundary byte as the next window's initial context.
    block = max(1, window)
    for offset in range(0, len(holdout) - 1, block):
        span = holdout[offset:offset + block + 1]
        target = torch.tensor(list(span[1:]))
        logp = _logits(model, span[:-1]).double().log_softmax(dim=-1)
        nll -= float(logp.gather(1, target[:, None]).sum())
        count += len(target)
    if not count:
        raise ValueError("repair evaluation requires at least two held-out bytes")
    return dict(target_byte=target_byte, feature_activation=activation, target_logit=float(logits[target_byte]),
                heldout_bpb=nll / (count * math.log(2)), heldout_predictions=count,
                prompt_sha256=sha256(prompt), heldout_sha256=sha256(holdout))
