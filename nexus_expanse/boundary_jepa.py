"""Checkpoint-owned training objective over consecutive causal byte boundaries."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from nexus_expanse.boundary_compute import boundary_mask
from nexus_expanse.vicreg import forward_with_pre_norm


def validate_coefficient(coeff):
    if not math.isfinite(coeff) or coeff < 0:
        raise ValueError("boundary JEPA coefficient must be finite and nonnegative")


def dense_pairs(hidden, tokens, keep, stride=16):
    """Pair adjacent valid events with a short-window fallback at the final valid byte."""
    boundaries = boundary_mask(tokens, stride) & keep
    lengths = keep.sum(1)
    rows = ((boundaries.sum(1) < 2) & (lengths >= 2)).nonzero(as_tuple=True)[0]
    boundaries[rows, lengths[rows] - 1] = True
    lane, position = boundaries.nonzero(as_tuple=True)
    same_lane = lane[:-1] == lane[1:]
    return (hidden[lane[:-1][same_lane], position[:-1][same_lane]],
            hidden[lane[1:][same_lane], position[1:][same_lane]])


class BoundaryJEPA(nn.Module):
    """Training checkpoint bundle. Only its backbone is eligible for native export."""

    def __init__(self, backbone, coeff):
        super().__init__()
        validate_coefficient(coeff)
        self.backbone = backbone
        self.coeff = coeff
        dim = backbone.dim
        mid = min(128, max(8, dim // 2))
        device = next(backbone.parameters()).device
        # Keep model stochasticity independent of predictor initialization.
        with torch.random.fork_rng(devices=[]):
            self.predictor = nn.Sequential(nn.Linear(dim, mid), nn.SiLU(), nn.Linear(mid, dim)).to(device)

    @property
    def readout_weight(self):
        return getattr(self.backbone, "readout_weight", getattr(getattr(self.backbone, "readout", None), "weight", None))

    def _packed_pairs(self, upper, boundaries, lower, keep):
        count = (boundaries & keep).sum(1)
        mask = torch.arange(upper.shape[1] - 1, device=upper.device)[None] < (count - 1)[:, None]
        source, target = upper[:, :-1][mask], upper[:, 1:][mask]
        lengths = keep.sum(1)
        short = ((count == 1) & (lengths >= 2)).nonzero(as_tuple=True)[0]
        if len(short):
            # The native stream may not have reached its stride in a short lane.
            # Compute the synthetic second boundary as an auxiliary target only.
            model = self.backbone
            device = upper.device
            devices = [device.index] if device.type == "cuda" else []
            with torch.no_grad(), torch.random.fork_rng(devices=devices):
                extra = torch.stack((lower[short, 0], lower[short, lengths[short] - 1]), dim=1)
                causal = None if model.use_sdpa else torch.ones(2, 2, device=device, dtype=torch.bool).triu(1)
                for layer in model.layers[model.boundary_upper_start:]:
                    extra, _, _ = layer(extra, causal, model.out_norm, model.readout_weight, valid_length=2)
                target = torch.cat((target.detach(), extra[:, 1]))
            source = torch.cat((source, upper[short, 0]))
        return source, target

    def cosine_loss(self, source, target):
        prediction = self.predictor(source).float()
        target = F.layer_norm(target.detach().float(), (target.shape[-1],))
        distances = 1 - F.cosine_similarity(prediction, target, dim=-1)
        return distances.sum() / max(1, len(distances))

    def training_features(self, tokens, keep):
        if not self.training or not self.backbone.training:
            raise ValueError("boundary JEPA requires a training-mode backbone")
        pairs = []
        options = {}
        if getattr(self.backbone, "boundary_gate", None) is not None:
            def observe(upper, boundaries, lower):
                pairs.append(self._packed_pairs(upper, boundaries, lower, keep))
            options["boundary_observer"] = observe
        outputs, hidden = forward_with_pre_norm(self.backbone, tokens, **options)
        source, target = pairs[0] if options else dense_pairs(hidden, tokens, keep)
        return outputs, hidden, self.cosine_loss(source, target), len(source)


def training_bundle(backbone, coeff):
    return BoundaryJEPA(backbone, coeff) if coeff else backbone


def inference_backbone(training_model):
    return training_model.backbone if isinstance(training_model, BoundaryJEPA) else training_model
