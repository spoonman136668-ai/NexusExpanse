"""Weight-only codecs for unified byte-runtime snapshots."""

import torch


SNAPSHOT_QUANTS = ("fp32", "fp16", "int8")


def _channel_reduction(name, weight):
    # A Monarch factor is [group, inputs, outputs]. Dense and embedding
    # matrices use axis zero for output channels or embedding rows.
    if weight.ndim == 3 and name.rsplit(".", 1)[-1] in ("b1", "b2"):
        return (1,)
    return tuple(range(1, weight.ndim))


def pack_weights(backbone, state, mode):
    scales = {}
    for name, parameter in backbone.named_parameters():
        if parameter.ndim < 2:
            continue
        weight = state[name]
        if mode == "fp16":
            encoded = weight.to(torch.float16)
            if not torch.isfinite(encoded).all():
                raise ValueError(f"weight exceeds the finite fp16 range: {name}")
        else:
            peak = weight.abs().amax(dim=_channel_reduction(name, weight), keepdim=True)
            scale = torch.where(peak == 0, 1.0, (peak / 127.0).clamp_min(torch.finfo(torch.float32).tiny))
            # Canonicalize the scale under the FP32 multiply/divide used when
            # the peak int8 code is dequantized and the weights are packed again.
            scale = (scale * 127.0) / 127.0
            if not torch.isfinite(scale * 127.0).all():
                raise ValueError(f"weight exceeds the finite int8 dequantization range: {name}")
            encoded = (weight / scale).round().clamp(-127, 127).to(torch.int8)
            scales[name] = scale
        state[name] = encoded
    return scales


def _decode_weight(name, value, reference_shape, mode, scale):
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "int8": torch.int8}[mode]
    if not isinstance(value, torch.Tensor) or value.shape != reference_shape or value.dtype != dtype:
        raise ValueError(f"snapshot has invalid tensor: {name}")
    decoded = value.float()
    if mode == "int8":
        axes = _channel_reduction(name, value)
        shape = tuple(1 if axis in axes else size for axis, size in enumerate(reference_shape))
        if (not isinstance(scale, torch.Tensor) or scale.dtype != torch.float32 or scale.shape != shape
                or not torch.isfinite(scale).all() or (scale <= 0).any() or (value == -128).any()):
            raise ValueError(f"int8 snapshot has invalid channel data: {name}")
        decoded.mul_(scale)
    if not torch.isfinite(decoded).all():
        raise ValueError(f"snapshot has nonfinite weight: {name}")
    return decoded


def migrate_legacy_single_mode(backbone, state, mode, scales):
    """Read Phase 81 singleton archives without constructing their dormant routers."""
    if getattr(backbone, "holographic_modes", 0) != 1 or not isinstance(state, dict):
        return
    for index in range(backbone.holographic_start, len(backbone.layers)):
        prefix = f"layers.{index}.ffn."
        router, bias = prefix + "router.weight", prefix + "router_bias"
        if router not in state and bias not in state:
            continue
        width = backbone.layers[index].ffn.dim
        for field in ("in_key", "out_key", "router.weight"):
            name = prefix + field
            scale = scales.get(name) if isinstance(scales, dict) else None
            decoded = _decode_weight(name, state.get(name), (1, width), mode, scale)
            if field != "router.weight":
                state[name] = decoded.squeeze(0)
            if mode == "int8":
                del scales[name]
        _decode_weight(bias, state.get(bias), (1,), "fp32", None)
        del state[router], state[bias]


def unpack_weights(backbone, state, mode, scales):
    expected = backbone.state_dict()
    weights = {name for name, parameter in backbone.named_parameters() if parameter.ndim >= 2}
    if not isinstance(state, dict) or state.keys() != expected.keys():
        raise ValueError("quantized snapshot has invalid backbone keys")
    if mode == "int8" and (not isinstance(scales, dict) or scales.keys() != weights):
        raise ValueError("int8 snapshot has invalid scale keys")
    if mode == "fp16" and scales is not None:
        raise ValueError("fp16 snapshot cannot contain int8 scales")
    for name, reference in expected.items():
        value = state[name]
        if name in weights:
            state[name] = _decode_weight(name, value, reference.shape, mode, scales[name] if mode == "int8" else None)
        elif not isinstance(value, torch.Tensor) or value.shape != reference.shape or value.dtype != reference.dtype:
            raise ValueError(f"quantized snapshot has invalid tensor: {name}")
