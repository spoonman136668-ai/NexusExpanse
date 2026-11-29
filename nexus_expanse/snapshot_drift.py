"""Weight-space and centered representation telemetry for verified snapshots."""

import math

import torch

from nexus_expanse.checkpoint_transport import CorrectedLinear, ImportedSkill
from nexus_expanse.concept_sae import collect_residuals, resolve_window, sha256
from nexus_expanse.diagnostic_archive import backbone_of, context_of
from nexus_expanse.substrate import DirectMonarchLinear

DEFAULT_EVAL = bytes(range(256)) * 2


def _stats(old, new):
    delta = new.double() - old.double()
    frobenius = float(torch.linalg.vector_norm(delta))
    if frobenius == 0.0 or delta.ndim < 2:
        return frobenius, frobenius
    if delta.ndim == 2:
        spectral = float(torch.linalg.svdvals(delta)[0])
    else:
        # The final two axes are the matrices of individual Monarch blocks.
        spectral = float(torch.linalg.svdvals(delta)[..., 0].max())
    return frobenius, spectral


def _effective_monarch(module):
    return torch.einsum("gij,jgo->jogi", module.b1.double(), module.b2.double()).reshape(
        module.out_dim, module.in_dim,
    )


def _group(name):
    parts = name.removeprefix("core.").split(".")
    return ".".join(parts[:2]) if parts[0] == "layers" else parts[0]


def _effective_corrected(module):
    if module.method == "block2":
        residual = _effective_monarch(module.correction)
    elif module.method == "residual16":
        residual = module.half_error.double()
    elif module.method == "residual8":
        residual = module.codes.double() * module.scale.double()
    else:
        residual = module.left.double() @ module.right.double()
    return _effective_monarch(module.base) + residual


def _weight_stats(before, after):
    pairs = list(zip(before.named_parameters(), after.named_parameters(), strict=True))
    groups = {}
    for (name, old), (new_name, new) in pairs:
        if name != new_name or old.shape != new.shape:
            raise ValueError("snapshot parameter layouts differ")
        if not (old.isfinite().all() and new.isfinite().all()):
            raise ValueError("nonfinite snapshot weights")
        item = groups.setdefault(_group(name), dict(frobenius=0.0, top_singular_value=0.0, parameters={},
                                                  effective_monarch={}, effective_corrected={}))
        norm, peak = _stats(old, new)
        item["parameters"][name] = dict(frobenius=norm, top_singular_value=peak)
        item["frobenius"] = math.hypot(item["frobenius"], norm)
        if old.ndim == 2:
            item["top_singular_value"] = max(item["top_singular_value"], peak)
    right_modules = dict(after.named_modules())
    for name, old in before.named_modules():
        if isinstance(old, DirectMonarchLinear):
            metric, matrix = "effective_monarch", _effective_monarch
        elif isinstance(old, CorrectedLinear):
            metric, matrix = "effective_corrected", _effective_corrected
        else:
            continue
        new = right_modules[name]
        identical = all(torch.equal(a, b) for a, b in zip(old.state_dict().values(), new.state_dict().values(), strict=True))
        norm, peak = (0.0, 0.0) if identical else _stats(matrix(old), matrix(new))
        group = groups[_group(name)]
        group[metric][name] = dict(frobenius=norm, top_singular_value=peak)
        group["top_singular_value"] = max(group["top_singular_value"], peak)
    return groups


def _center(x):
    values = x.double()
    return values - values.mean(dim=0)


def _rank(centered):
    power = torch.linalg.eigvalsh(centered.T @ centered).clamp_min_(0)
    positive = power[power > 0]
    if len(positive) == 0:
        return 0.0
    probs = positive / positive.sum()
    return float((-probs * probs.log()).sum().exp())


def _representation(a, b):
    x, y = _center(a), _center(b)
    rank_a = _rank(x)
    if torch.equal(a, b):
        return dict(effective_rank_before=rank_a, effective_rank_after=rank_a, effective_rank_shift=0.0, linear_cka=1.0)
    rank_b = _rank(y)
    denominator = torch.linalg.matrix_norm(x.T @ x) * torch.linalg.matrix_norm(y.T @ y)
    cka = float(torch.linalg.matrix_norm(x.T @ y).square() / denominator) if denominator > 0 else 0.0
    return dict(effective_rank_before=rank_a, effective_rank_after=rank_b, effective_rank_shift=rank_b - rank_a,
                linear_cka=min(1.0, max(0.0, cka)))


@torch.inference_mode()
def diff_snapshots(before, after, before_raw, after_raw, *, evaluation=None, window=None):
    standalone = isinstance(before, ImportedSkill)
    if (type(before) is not type(after) or context_of(before) != context_of(after)
            or (not standalone and before._config() != after._config())):
        raise ValueError("snapshot backbones must have matching architecture and geometry")
    if standalone:
        old_layout = [(name, type(module), getattr(module, "method", None)) for name, module in before.named_modules()]
        new_layout = [(name, type(module), getattr(module, "method", None)) for name, module in after.named_modules()]
        if old_layout != new_layout:
            raise ValueError("standalone snapshots must have matching layer layouts")
    groups = _weight_stats(before, after) if standalone else _weight_stats(before.backbone, after.backbone)
    window = resolve_window(before, window)
    corpus = DEFAULT_EVAL if evaluation is None else evaluation
    layers = range(len(backbone_of(before).layers))
    old = collect_residuals(before, corpus, layers, window)
    new = old if before_raw == after_raw else collect_residuals(after, corpus, layers, window)
    for index in layers:
        groups[f"layers.{index}"].update(_representation(old[index], new[index]))
    return dict(before_sha256=sha256(before_raw), after_sha256=sha256(after_raw),
                eval_sha256=sha256(corpus), eval_bytes=len(corpus), builtin_eval=evaluation is None,
                window=window, groups=groups,
                total_weight_frobenius=math.hypot(*(group["frobenius"] for group in groups.values())),
                peak_weight_singular_value=max(group["top_singular_value"] for group in groups.values()))
