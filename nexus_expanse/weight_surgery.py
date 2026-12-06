"""Local null-space protected edits to the native upper FFN down-projection."""

from dataclasses import dataclass
import hashlib
import math
import time

import torch
from torch import nn
from torch.nn import functional as F

from nexus_expanse.boundary_compute import boundary_mask
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.structured_verifiers import strict_json
from nexus_expanse.substrate import DirectMonarchLinear
from nexus_expanse.unified import NexusExpanseUnified

TARGET_STEPS = 24
TARGET_LR = 0.3
TARGET_L2 = 0.02
EDIT_RIDGE = 1e-3
MAX_EDITS = 256
MAX_EDIT_FILE = 4 << 20


@dataclass(frozen=True)
class Edit:
    prompt: bytes
    target: bytes


def parse_edits(raw):
    if not 1 <= len(raw) <= MAX_EDIT_FILE:
        raise ValueError("expected a nonempty edit file of at most 4 MiB")
    edits = []
    for number, line in enumerate(raw.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = strict_json(line.decode("utf-8"))
            if (type(row) is not dict or set(row) != {"prompt", "target"}
                    or any(type(value) is not str or not value for value in row.values())):
                raise ValueError("expected nonempty prompt and target strings")
            edits.append(Edit(row["prompt"].encode("utf-8"), row["target"].encode("utf-8")))
        except (ValueError, RecursionError) as exc:
            raise ValueError(f"edit line {number}: {exc}") from exc
    if not 1 <= len(edits) <= MAX_EDITS or len({edit.prompt for edit in edits}) != len(edits):
        raise ValueError("expected 1..256 edits with unique prompts")
    return tuple(edits)


def load_edits(path):
    with path.open("rb") as source:
        return parse_edits(source.read(MAX_EDIT_FILE + 1))


def _tokens(raw):
    return torch.tensor([list(raw)], dtype=torch.long)


def _layer(model, requested):
    if not isinstance(model, NexusExpanseByteCore):
        raise ValueError("weight surgery requires a native attention snapshot")
    end = len(model.layers)
    start = model.boundary_upper_start if model.boundary_gate is not None else end // 2
    index = (start + end) // 2 if requested is None else requested
    if type(index) is not int or not start <= index < end:
        raise ValueError(f"edit layer must be an upper layer in [{start}, {end - 1}]")
    return index, model.layers[index].ffn.fc2


@torch.no_grad()
def _keys(model, down, raw, *, output=False):
    """Capture the actual down-projection inputs and exclude dense gate padding."""
    keys = []
    if output:
        hook = down.register_forward_hook(lambda _module, _args, result: keys.append(result))
    else:
        hook = down.register_forward_pre_hook(lambda _module, args: keys.append(args[0]))
    try:
        model.forward_neural(_tokens(raw))
    finally:
        hook.remove()
    if not keys:
        raise ValueError("target down-projection received no activations")
    return torch.cat(keys)[:len(raw)]


@torch.no_grad()
def _grouped_keys(down, keys):
    dtype = torch.float32 if keys.is_cuda else torch.float64
    if isinstance(down, nn.Linear):
        return keys.to(dtype)[None]
    # Monarch's editable final factor sees the output of its frozen first
    # factor. Use those actual group-local coordinates rather than densifying.
    groups = down.n_blocks
    grouped = keys.reshape(-1, groups, down.b_in)
    mixed = torch.einsum("ngi,gij->ngj", grouped, down.b1)
    return mixed.permute(2, 0, 1).contiguous().to(dtype)


@torch.no_grad()
def _covariance(model, down, anchor):
    if model.emb.weight.is_cuda:
        windows = [anchor[offset:offset + model.max_seq_len]
                   for offset in range(0, len(anchor), model.max_seq_len)]
        gram, count = None, 0
        for offset in range(0, len(windows), 16):
            captured = _batched_activations(model, down, windows[offset:offset + 16], last_only=False)
            grouped = _grouped_keys(down, captured)
            product = grouped.transpose(-1, -2) @ grouped
            gram = product if gram is None else gram + product
            count += grouped.shape[1]
        return gram / count, count
    gram, count = None, 0
    for offset in range(0, len(anchor), model.max_seq_len):
        raw = anchor[offset:offset + model.max_seq_len]
        grouped = _grouped_keys(down, _keys(model, down, raw))
        product = grouped.transpose(-1, -2) @ grouped
        gram = product if gram is None else gram + product
        count += grouped.shape[1]
    return gram / count, count


@torch.enable_grad()
def _hidden_target(model, down, edit):
    """Optimize only an FFN output vector through a frozen causal suffix."""
    start = len(edit.prompt) - 1
    row = start
    if model.boundary_gate is not None:
        row = int(boundary_mask(_tokens(edit.prompt), model.boundary_stride_cap).sum()) - 1
    raw = _tokens(edit.prompt + edit.target[:-1])
    answers = _tokens(edit.target)[0]
    width = down.out_features if isinstance(down, nn.Linear) else down.out_dim
    delta = torch.zeros(width, requires_grad=True)
    position = torch.tensor([row])
    optimizer = torch.optim.Adam([delta], lr=TARGET_LR)

    def inject(_module, _inputs, output):
        return output.index_add(0, position, delta[None])

    # Restored weights are frozen, dropout-free, and use fully open FFNs.
    # The batched training geometry permits differentiation at the chosen row.
    model.train()
    hook = down.register_forward_hook(inject)
    try:
        for _ in range(TARGET_STEPS):
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_neural(raw)[0][0, start:]
            loss = F.cross_entropy(logits, answers) + TARGET_L2 * delta.square().mean()
            gradient, = torch.autograd.grad(loss, delta)
            if not bool(torch.isfinite(gradient).all()):
                raise ValueError("nonfinite localized target gradient")
            delta.grad = gradient
            optimizer.step()
    finally:
        hook.remove()
        model.eval()
    return delta.detach()


@torch.no_grad()
def solve_update(covariance, keys, change, null_reg, *, protected=True):
    """Solve one joint ridge system in each native projection block.

    Rows are examples. Apply P to the edit keys through a linear solve so no
    dense projector or dense effective Monarch weight needs materialization.
    """
    energy = covariance.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
    regularization = (keys.square().sum(-1).mean(-1) * EDIT_RIDGE).clamp_min(1e-12)
    key_columns = keys.transpose(-1, -2)
    if protected:
        damping = (null_reg * energy)[:, None, None]
        feature_eye = torch.eye(keys.shape[-1], dtype=keys.dtype, device=keys.device)
        directions = torch.linalg.solve(covariance + damping * feature_eye, damping * key_columns)
    else:
        directions = key_columns
    gram = keys @ directions
    edit_eye = torch.eye(keys.shape[-2], dtype=keys.dtype, device=keys.device)
    coefficients = torch.linalg.solve((gram + gram.transpose(-1, -2)) * 0.5
                                      + regularization[:, None, None] * edit_eye, change)
    return directions @ coefficients


@torch.no_grad()
def _export(runtime, parameter, original, update, covariance, keys, targets, protected):
    if not bool(torch.isfinite(update).all()):
        raise ValueError("nonfinite closed-form weight patch")
    patch = update[0].T if parameter.ndim == 2 else update
    parameter.copy_(original + patch.to(original))
    # Diagnose the actual applied FP32 patch before the existing INT8 codec.
    applied = (parameter - original).double()
    effective = applied.T[None] if applied.ndim == 2 else applied
    leakage = (effective * (covariance @ effective)).sum(dim=-2).mean()
    fit_error = (keys @ effective - targets).square().mean()
    runtime.reset_context()
    runtime.snapshot_quant = "fp32"
    encoded, checks = snapshot_checks(runtime, snapshot_quant="int8")
    repack = NexusExpanseUnified.restore(encoded).snapshot(snapshot_quant="int8") == encoded
    if not repack:
        raise ValueError("edited snapshot does not repack exactly")
    return encoded, dict(protected=protected, snapshot_sha256=hashlib.sha256(encoded).hexdigest(),
                         snapshot_bytes=len(encoded), patch_l2=float(applied.norm()),
                         projector_anchor_rms=float(leakage.clamp_min(0).sqrt()),
                         edit_vector_residual_rms=float(fit_error.sqrt()),
                         int8_repack_exact=repack, **checks)


@torch.inference_mode(False)
def _edit_single(raw, edits, anchor, *, edit_layer=None, null_reg=0.1, compare_unconstrained=False):
    """Return verified native snapshots, optionally with a matched no-P control."""
    _validate_inputs(edits, anchor, null_reg)
    with forbid_donor_forward() as guard:
        runtime = NexusExpanseUnified.restore(raw)
        model = runtime.backbone
        index, down = _layer(model, edit_layer)
        if any(not edit.prompt or not edit.target or len(edit.prompt) + len(edit.target) - 1 > model.max_seq_len
               for edit in edits):
            raise ValueError("each prompt and teacher-forced continuation must fit the snapshot context")
        covariance, anchor_keys = _covariance(model, down, anchor)
        keys = _grouped_keys(down, torch.stack([_keys(model, down, edit.prompt)[-1] for edit in edits]))
        width = model.layers[index].attn.embed_dim
        vectors = torch.stack([_hidden_target(model, down, edit) for edit in edits]).double()
        groups = keys.shape[0]
        targets = vectors.reshape(len(edits), groups, width // groups).transpose(0, 1)
        parameter = down.weight if isinstance(down, nn.Linear) else down.b2
        field = f"layers.{index}.ffn.fc2." + ("weight" if parameter.ndim == 2 else "b2")
        original = parameter.detach().clone()
        results = {}
        for protect in ((True, False) if compare_unconstrained else (True,)):
            patch = solve_update(covariance, keys, targets, null_reg, protected=protect)
            encoded, report = _export(runtime, parameter, original, patch, covariance, keys, targets, protect)
            results["protected" if protect else "unconstrained"] = (encoded, report)
        provenance = dict(source_sha256=hashlib.sha256(raw).hexdigest(), anchor_sha256=hashlib.sha256(anchor).hexdigest(),
                          anchor_bytes=len(anchor), anchor_keys=anchor_keys, edits=len(edits), edit_layer=index,
                          edited_parameter=field, null_reg=null_reg, target_steps=TARGET_STEPS,
                          model_parameter_backprop=False, donor_forward_calls=guard.donor_forward_calls)
    return {name: (encoded, dict(provenance, **report)) for name, (encoded, report) in results.items()}


def _validate_inputs(edits, anchor, null_reg):
    if not math.isfinite(null_reg) or null_reg <= 0:
        raise ValueError("null-reg must be finite and positive")
    if type(anchor) is not bytes or len(anchor) < 2:
        raise ValueError("anchor must contain at least two raw bytes")
    if (not 1 <= len(edits) <= MAX_EDITS or any(type(edit) is not Edit or type(edit.prompt) is not bytes
                                                or type(edit.target) is not bytes for edit in edits)
            or len({edit.prompt for edit in edits}) != len(edits)):
        raise ValueError("expected 1..256 raw-byte edits with unique prompts")


def _padded(raw, device):
    size = max(map(len, raw))
    tokens = torch.tensor([list(row.ljust(size, b"\0")) for row in raw], device=device)
    lengths = torch.tensor(list(map(len, raw)), device=device)
    return tokens, lengths


def _activation_lengths(model, tokens, lengths):
    if model.boundary_gate is None:
        return lengths
    mask = boundary_mask(tokens, model.boundary_stride_cap)
    observed = torch.arange(tokens.shape[1], device=tokens.device)[None] < lengths[:, None]
    return (mask & observed).sum(-1)


@torch.no_grad()
def _batched_activations(model, down, raw, *, output=False, last_only=True):
    tokens, lengths = _padded(raw, model.emb.weight.device)
    counts = _activation_lengths(model, tokens, lengths)
    seen = []
    if output:
        hook = down.register_forward_hook(lambda _module, _args, value: seen.append(value))
    else:
        hook = down.register_forward_pre_hook(lambda _module, args: seen.append(args[0]))
    model.train()
    try:
        model.forward_neural(tokens)
    finally:
        hook.remove()
        model.eval()
    captured, = seen
    captured = captured.reshape(len(raw), -1, captured.shape[-1])
    rows = torch.arange(len(raw), device=tokens.device)
    if last_only:
        return captured[rows, counts - 1]
    return captured[torch.arange(captured.shape[1], device=tokens.device)[None] < counts[:, None]]


def _prompt_activations(model, down, edits, *, output=False):
    if model.emb.weight.is_cuda:
        prompts = [edit.prompt for edit in edits]
        return torch.cat([_batched_activations(model, down, prompts[i:i + 16], output=output)
                          for i in range(0, len(prompts), 16)])
    return torch.stack([_keys(model, down, edit.prompt, output=output)[-1] for edit in edits])


@torch.enable_grad()
def _hidden_targets(model, down, edits, steps, l2, *, statistics=None):
    """Optimize one residual per edit in a jointly evaluated causal suffix."""
    device = model.emb.weight.device
    raw, lengths = _padded([edit.prompt + edit.target[:-1] for edit in edits], device)
    prompt_lengths = torch.tensor([len(edit.prompt) for edit in edits], device=device)
    answers, answer_lengths = _padded([edit.target for edit in edits], device)
    rows = torch.arange(len(edits), device=device)
    offsets = torch.arange(answers.shape[1], device=device)
    ratings = offsets[None] < answer_lengths[:, None]
    positions = (prompt_lengths[:, None] - 1 + offsets).clamp_max(raw.shape[1] - 1)
    extent = raw.shape[1] if model.boundary_gate is None else int(_activation_lengths(
        model, raw, torch.full_like(lengths, raw.shape[1]),
    ).max())
    index = rows * extent + _activation_lengths(model, raw, prompt_lengths) - 1
    width = down.out_features if isinstance(down, nn.Linear) else down.out_dim
    delta = torch.zeros(len(edits), width, device=device, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=TARGET_LR)
    hook = down.register_forward_hook(lambda _m, _i, value: value.index_add(0, index, delta))
    model.train()
    best_loss, previous = math.inf, math.inf
    best_delta, stagnant, completed, stopped = None, 0, 0, False
    try:
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_neural(raw)[0][rows[:, None], positions]
            nll = F.cross_entropy(logits.flatten(0, 1), answers.flatten(), reduction="none").view_as(answers)
            loss = ((nll * ratings).sum(-1) / answer_lengths + l2 * delta.square().mean(-1)).sum()
            value = float(loss.detach())
            if not math.isfinite(value):
                raise ValueError("nonfinite target optimization loss")
            if value < best_loss:
                best_loss, best_delta = value, delta.detach().clone()
            stagnant = stagnant + 1 if previous - value <= 1e-3 else 0
            previous = value
            if stagnant >= 3:
                stopped = True
                delta = best_delta
                break
            delta.grad, = torch.autograd.grad(loss, delta)
            optimizer.step()
            completed += 1
    finally:
        hook.remove()
        model.eval()
    if statistics is not None:
        statistics.append(dict(optimizer_steps=completed, early_stopped=stopped, best_loss=best_loss))
    if not bool(torch.isfinite(delta).all()):
        raise ValueError("nonfinite localized target residual")
    return delta.detach()


@torch.no_grad()
def _apply(down, update, covariance, keys, change):
    if not bool(torch.isfinite(update).all()):
        raise ValueError("nonfinite closed-form weight patch")
    parameter = down.weight if isinstance(down, nn.Linear) else down.b2
    before = parameter.clone()
    parameter.add_((update[0].T if parameter.ndim == 2 else update).to(parameter))
    applied = (parameter - before).to(update.dtype)
    effective = applied.T[None] if applied.ndim == 2 else applied
    leakage = (effective * (covariance @ effective)).sum(dim=-2).mean()
    fit_error = (keys @ effective - change).square().mean()
    return dict(parameter="weight" if parameter.ndim == 2 else "b2", patch_l2=float(applied.norm()),
                projector_anchor_rms=float(leakage.clamp_min(0).sqrt()), edit_vector_residual_rms=float(fit_error.sqrt()))


def _verify_export(runtime):
    runtime.reset_context()
    runtime.snapshot_quant = "fp32"
    encoded, report = snapshot_checks(runtime, snapshot_quant="int8")
    exact = NexusExpanseUnified.restore(encoded).snapshot(snapshot_quant="int8") == encoded
    if not exact:
        raise ValueError("edited snapshot does not repack exactly")
    return encoded, dict(snapshot_sha256=hashlib.sha256(encoded).hexdigest(), snapshot_bytes=len(encoded),
                         int8_repack_exact=exact, **report)


def parse_layers(raw):
    try:
        return tuple(int(value) for value in raw.split(","))
    except ValueError as exc:
        raise ValueError("edit-layers must be comma-separated upper-layer indices") from exc


@torch.inference_mode(False)
def edit_snapshots(raw, edits, anchor, *, edit_layer=None, edit_layers=None, null_reg=0.1, device="auto",
                   target_steps=None, target_l2=None, compare_unconstrained=False):
    """Keep the CPU legacy arm and apply sequential, device-local multi-layer updates."""
    from benchmarks.gate17_gpu_scaling_harness import device_for

    if str(device) not in ("auto", "cpu", "cuda"):
        raise ValueError("edit device must be auto, cpu or cuda")
    resolved = device_for(str(device), "fp32")
    if edit_layers is None and resolved.type == "cpu" and target_steps is None and target_l2 is None:
        return _edit_single(raw, edits, anchor, edit_layer=edit_layer, null_reg=null_reg,
                            compare_unconstrained=compare_unconstrained)
    if edit_layers is not None:
        if edit_layer is not None:
            raise ValueError("choose edit-layer or edit-layers")
        if not isinstance(edit_layers, (tuple, list)) or not edit_layers or any(type(i) is not int for i in edit_layers):
            raise ValueError("expected increasing unique edit layers")
        if list(edit_layers) != sorted(set(edit_layers)):
            raise ValueError("expected increasing unique edit layers")
    steps = 28 if target_steps is None else target_steps
    l2 = 0.005 if target_l2 is None else target_l2
    if type(steps) is not int or not 1 <= steps <= 256 or not math.isfinite(l2) or l2 < 0:
        raise ValueError("target-steps must be in 1..256 and target-l2 finite and nonnegative")
    _validate_inputs(edits, anchor, null_reg)

    with forbid_donor_forward() as guard:
        results, desired = {}, None
        target_statistics = []
        for protect in ((True, False) if compare_unconstrained else (True,)):
            runtime = NexusExpanseUnified.restore(raw)
            model = runtime.backbone.to(resolved)
            selected = [_layer(model, index) for index in (edit_layers if edit_layers is not None else (edit_layer,))]
            if any(not edit.prompt or not edit.target or len(edit.prompt) + len(edit.target) - 1 > model.max_seq_len
                   for edit in edits):
                raise ValueError("each prompt and teacher-forced continuation must fit the snapshot context")
            highest = selected[-1][1]
            started = time.perf_counter()
            if desired is None:
                original = _prompt_activations(model, highest, edits, output=True)
                delta = torch.cat([_hidden_targets(model, highest, edits[i:i + 16], steps, l2, statistics=target_statistics)
                                   for i in range(0, len(edits), 16)])
                desired = original + delta
            layers = []
            for position, (index, down) in enumerate(selected):
                current = _prompt_activations(model, highest, edits, output=True)
                remainder = (desired - current) / (len(selected) - position)
                covariance, count = _covariance(model, down, anchor)
                keys = _grouped_keys(down, _prompt_activations(model, down, edits))
                groups = keys.shape[0]
                change = remainder.reshape(len(edits), groups, -1).transpose(0, 1).to(keys)
                update = solve_update(covariance, keys, change, null_reg, protected=protect)
                metrics = _apply(down, update, covariance, keys, change)
                field = f"layers.{index}.ffn.fc2.{metrics.pop('parameter')}"
                layers.append(dict(layer=index, edited_parameter=field, anchor_keys=count, **metrics))
            if resolved.type == "cuda":
                torch.cuda.synchronize(resolved)
            compute_seconds = time.perf_counter() - started
            started = time.perf_counter()
            model.to("cpu")
            encoded, checks = _verify_export(runtime)
            results["protected" if protect else "unconstrained"] = (encoded, dict(
                protected=protect, edit_layer=selected[-1][0], edit_layers=[row[0] for row in selected],
                layers=layers, edited_parameter=layers[-1]["edited_parameter"],
                target_steps=steps, target_optimization=list(target_statistics), target_l2=l2, device=str(resolved), null_reg=null_reg,
                source_sha256=hashlib.sha256(raw).hexdigest(), anchor_sha256=hashlib.sha256(anchor).hexdigest(),
                anchor_bytes=len(anchor), edits=len(edits), model_parameter_backprop=False,
                edit_compute_seconds=compute_seconds, export_verify_seconds=time.perf_counter() - started,
                **checks,
            ))
    return {name: (encoded, dict(report, donor_forward_calls=guard.donor_forward_calls))
            for name, (encoded, report) in results.items()}
