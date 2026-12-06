"""Native dense-to-upper-MoE conversion and a training-only router warmup."""

from copy import deepcopy
import math

import torch

from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.upper_moe import SparseUpperFFN, validate


def validate_options(experts, top_k, noise_std, router_noise_std, balance, warmup=0, cut=None):
    validate(experts, top_k, balance)
    if any(not math.isfinite(value) or value < 0 for value in (noise_std, router_noise_std)):
        raise ValueError("upcycle noise must be finite and nonnegative")
    if (type(warmup) is not int or warmup < 0 or cut is not None and
            (type(cut) is not int or cut < 0)):
        raise ValueError("upcycle cut and warmup steps must be nonnegative integers")
    if not experts and (noise_std or router_noise_std or cut is not None):
        raise ValueError("upcycle jitter or cut requires a positive expert count")


@torch.no_grad()
def upcycle_dense_to_moe(parent, n_experts=0, *, top_k=2, cut=None, noise_std=0.0,
                        router_noise_std=0.0, balance_coeff=0.01, seed=0):
    """Return an isolated copy with the same attention, stem and readout."""
    validate_options(n_experts, top_k, noise_std, router_noise_std, balance_coeff, cut=cut)
    if not isinstance(parent, NexusExpanseByteCore) or parent.ffn_kind != "dense" or parent.upper_moe_experts:
        raise ValueError("upcycling requires an unconverted native attention model with dense FFNs")
    if not n_experts:
        return deepcopy(parent)
    if type(seed) is not int:
        raise ValueError("upcycle seed must be an integer")
    start = parent.boundary_upper_start
    cut = (start if start >= 0 else len(parent.layers) // 2) if cut is None else cut
    if not 0 <= cut < len(parent.layers) or (start >= 0 and cut != start):
        raise ValueError("upcycle cut must name an upper layer and match a boundary parent's cut")
    target = deepcopy(parent)
    device = parent.emb.weight.device
    cuda = [device.index] if device.type == "cuda" else []
    rng = torch.Generator(device=device).manual_seed(seed)

    def perturb(parameter, deviation):
        if deviation:
            noise = torch.randn(parameter.shape, generator=rng, dtype=parameter.dtype, device=device)
            parameter.add_(noise, alpha=deviation)

    with torch.random.fork_rng(devices=cuda):
        for layer in target.layers[cut:]:
            old = layer.ffn
            layer.ffn = SparseUpperFFN(old, n_experts, top_k, balance_coeff)
            layer.ffn.requires_grad_(old.fc1.weight.requires_grad).train(old.training)
            perturb(layer.ffn.router.weight, router_noise_std)
            for expert in layer.ffn.experts:
                for parameter in expert.parameters():
                    perturb(parameter, noise_std)
    target.upper_moe_experts, target.upper_moe_top_k = n_experts, top_k
    target.upper_moe_aux_weight, target.upcycle_cut = balance_coeff, cut
    return target


def upcycle_runtime(parent, **options):
    """Preserve portable runtime memories while starting a fresh decode cursor."""
    from nexus_expanse.unified import NexusExpanseUnified

    converted = upcycle_dense_to_moe(parent.backbone, **options)
    runtime = NexusExpanseUnified(converted, parent.reader.counts, memory=deepcopy(parent.episodic),
                                  sleep_budget=parent.sleep_budget)
    runtime.reasoning.restore(parent.reasoning.snapshot())
    runtime.arbitrator = deepcopy(parent.arbitrator)
    return runtime


def router_warmup(model, enabled):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(not enabled or ".ffn.router." in name)


def footprint(model):
    """Worst-case active weights and exact nominal FFN/router matrix MACs."""
    stored = sum(parameter.numel() for parameter in model.parameters())
    inactive = 0
    dense_macs, routed_macs, router_macs = 0, 0, 0
    upper = []
    for index, layer in enumerate(model.layers):
        ffn = layer.ffn
        if not isinstance(ffn, SparseUpperFFN):
            continue
        per_expert = sum(parameter.numel() for parameter in ffn.experts[0].parameters())
        inactive += (len(ffn.experts) - ffn.top_k) * per_expert
        matrix = 2 * ffn.dim * ffn.hidden_dim
        router = ffn.dim * len(ffn.experts)
        dense_macs += matrix
        routed_macs += matrix * ffn.top_k
        router_macs += router
        upper.append(dict(layer=index, dense_ffn_macs=matrix, routed_ffn_macs=matrix * ffn.top_k,
                          router_macs=router, active_expert_parameters=ffn.top_k * per_expert))
    return dict(total_parameters=stored, max_active_parameters=stored - inactive,
                upper_dense_ffn_macs=dense_macs, upper_routed_ffn_macs=routed_macs,
                upper_router_macs=router_macs, layers=upper)
