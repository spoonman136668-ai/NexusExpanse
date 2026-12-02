"""Preserve native attention snapshots while adding trainable residual blocks."""

from copy import deepcopy
import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_quant import SNAPSHOT_QUANTS, _channel_reduction
from nexus_expanse.substrate import DirectMonarchLinear
from nexus_expanse.unified import NexusExpanseUnified

STRATEGIES = ("interleave", "top")


def _placement(base_depth, target_depth, strategy):
    added = target_depth - base_depth
    if strategy == "top":
        return [(index, False) for index in range(base_depth)] + [
            (index % base_depth, True) for index in range(added)]
    layers = []
    for index in range(base_depth):
        layers.append((index, False))
        copies = ((index + 1) * added // base_depth) - (index * added // base_depth)
        layers.extend([(index, True)] * copies)
    return layers


def _zero_projection(projection):
    if isinstance(projection, DirectMonarchLinear):
        # The other factor remains nonzero so the zero output factor receives gradient.
        projection.b2.zero_()
    else:
        projection.weight.zero_()
    if projection.bias is not None:
        projection.bias.zero_()


def _layer_storage(layer, mode):
    """Count serialized tensor data, including INT8 channel scales."""
    matrices = {key for key, value in layer.named_parameters() if value.ndim >= 2}
    size = 0
    for name, value in layer.state_dict().items():
        if name not in matrices or mode == "fp32":
            size += value.numel() * value.element_size()
        elif mode == "int8":
            reduction = _channel_reduction(name, value)
            channels = math.prod(length for i, length in enumerate(value.shape) if i not in reduction)
            size += value.numel() + 4 * channels
        else:
            size += 2 * value.numel()
    return size


def _probe(backbone):
    """Measure per-byte logits without changing the archived stream cursor."""
    fixture = b"\x00nexus\xffgrowth\x80!"
    stream = backbone.new_kv_cache()
    result = torch.stack([stream.append(byte) for byte in fixture[:-1]])
    if not torch.isfinite(result).all():
        raise ValueError("snapshot produced nonfinite step-zero logits")
    targets = torch.tensor(list(fixture[1:]))
    return result, float(F.cross_entropy(result.double(), targets) / math.log(2))


@torch.inference_mode()
def grow_snapshot(raw, target_layers, *, strategy="interleave", snapshot_quant=None):
    if strategy not in STRATEGIES:
        raise ValueError("unsupported depth-growth strategy")
    with forbid_donor_forward() as guard:
        source = NexusExpanseUnified.restore(raw)
        if not isinstance(source.backbone, NexusExpanseByteCore):
            raise ValueError("depth growth requires a unified attention snapshot")
        base_depth = len(source.backbone.layers)
        if type(target_layers) is not int or target_layers <= base_depth:
            raise ValueError("target depth must strictly exceed the source depth")
        mode = source.snapshot_quant if snapshot_quant is None else snapshot_quant
        if mode not in SNAPSHOT_QUANTS:
            raise ValueError("unsupported depth-growth snapshot quantization")
        kind, config = source._config()
        budget = source._snapshot_limit(kind, dict(config, n_layers=target_layers))
        sizes = [_layer_storage(layer, mode) for layer in source.backbone.layers]
        if min(sizes) * target_layers > budget:
            raise ValueError("grown snapshot tensors exceed the archive size limit")

        original_logits, original_bpb = _probe(source.backbone)
        source_mode = source.snapshot_quant
        reference_size = len(raw)
        if mode != source_mode:
            reference_archive = source.snapshot(snapshot_quant=mode)
            reference_size = len(reference_archive)
            del source
            source = NexusExpanseUnified.restore(reference_archive)
            del reference_archive
            reference_logits, reference_bpb = _probe(source.backbone)
        else:
            reference_logits, reference_bpb = original_logits, original_bpb

        placement = _placement(base_depth, target_layers, strategy)
        if reference_size + sum(sizes[parent] for parent, added in placement if added) > budget:
            raise ValueError("grown snapshot tensors exceed the archive size limit")
        parents = source.backbone.layers
        layers = nn.ModuleList()
        inserted = []
        for index, (parent, added) in enumerate(placement):
            layer = parents[parent]
            if added:
                layer = deepcopy(layer)
                _zero_projection(layer.attn.out_proj)
                _zero_projection(layer.ffn.fc2)
                inserted.append(index)
            layers.append(layer)
        source.backbone.layers = layers
        archive = source.snapshot(snapshot_quant=mode)
        del source, parents, layers, layer

        grown = NexusExpanseUnified.restore(archive)
        logits, bpb = _probe(grown.backbone)
        max_diff = float((reference_logits - logits).abs().max())
        if max_diff > 1e-6 or reference_bpb != bpb:
            raise ValueError("inserted layers changed step-zero logits or BPB")

    return archive, dict(source_layers=base_depth, target_layers=target_layers, strategy=strategy,
                         inserted_layers=inserted, layer_parents=[parent for parent, _ in placement],
                         dim=config["dim"], n_heads=config["n_heads"], context=config["max_seq_len"],
                         snapshot_quant=mode, source_quant=source_mode, source_sha256=hashlib.sha256(raw).hexdigest(),
                         snapshot_sha256=hashlib.sha256(archive).hexdigest(), snapshot_bytes=len(archive),
                         max_logit_diff=max_diff, source_bpb=original_bpb, reference_bpb=reference_bpb,
                         grown_bpb=bpb, source_logit_diff=float((original_logits - logits).abs().max()),
                         donor_forward_calls=guard.donor_forward_calls)
