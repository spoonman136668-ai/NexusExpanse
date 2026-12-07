"""Standalone FP32 GaLore-style AdamW; no model or inference modifications."""
import math
import torch
from torch import nn


class GaLoreAdamW(torch.optim.AdamW):
    """Groups with galore=True project; all other groups use native AdamW.

    Refresh resets both moments and their local bias-correction clock because
    coordinates change. This is an explicit conservative GaLore variant.
    FP32 parameter storage only for projected groups; dense gradients required.
    """

    def __init__(self, params, *, rank_divisor=8, update_gap=200, scale=1.0,
                 lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if (type(rank_divisor) is not int or rank_divisor < 1 or
                type(update_gap) is not int or update_gap < 1 or
                not math.isfinite(scale) or scale <= 0 or eps <= 0):
            raise ValueError("invalid projection configuration")
        super().__init__(params, lr=lr, betas=betas, eps=eps,
                         weight_decay=weight_decay, foreach=False, fused=False)
        for group in self.param_groups:
            group.update(rank_divisor=rank_divisor, update_gap=update_gap,
                         scale=scale)
            group.setdefault("galore", False)
            if group["galore"]:
                for p in group["params"]:
                    if p.ndim != 2 or p.dtype != torch.float32 or min(p.shape) == 0:
                        raise ValueError("projected weights must be nonempty FP32 matrices")

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        projected = []
        # Validate before updating any parameter (not an AMP overflow handler).
        for group in self.param_groups:
            for p in group["params"]:
                g = p.grad
                if g is None:
                    continue
                if g.layout != torch.strided or not torch.isfinite(g).all():
                    raise ValueError("dense finite gradients required")
                if group["galore"]:
                    if p.dtype != torch.float32 or p.ndim != 2:
                        raise ValueError("projected weights must remain FP32 matrices")
                    projected.append((group, p, g))
        # Native AdamW handles every excluded parameter, without dense states
        # being created for projected matrices.
        try:
            for _, p, _ in projected:
                p.grad = None
            super().step()
        finally:
            for _, p, g in projected:
                p.grad = g
        for group, p, g in projected:
            s = self.state[p]
            t = s.get("projection_step", 0)
            if t % group["update_gap"] == 0:
                u, _, vh = torch.linalg.svd(g, full_matrices=False)
                r = max(1, min(g.shape) // group["rank_divisor"])
                left = g.shape[0] <= g.shape[1]
                basis = u[:, :r] if left else vh[:r, :].T
                # clone is essential: a view retains the entire SVD storage.
                s["basis"] = basis.contiguous().clone()
                s["left"] = int(left)
                del u, vh, basis, _
                shape = (r, g.shape[1]) if left else (g.shape[0], r)
                s["exp_avg"] = g.new_zeros(shape)
                s["exp_avg_sq"] = g.new_zeros(shape)
                s["age"] = 0
            b = s["basis"]
            low = b.T @ g if s["left"] else g @ b
            m, v = s["exp_avg"], s["exp_avg_sq"]
            beta1, beta2 = group["betas"]
            m.mul_(beta1).add_(low, alpha=1 - beta1)
            v.mul_(beta2).addcmul_(low, low, value=1 - beta2)
            age = s["age"] + 1
            step = (m / (1 - beta1 ** age)) / (
                (v / (1 - beta2 ** age)).sqrt() + group["eps"])
            p.mul_(1 - group["lr"] * group["weight_decay"])
            alpha = -group["lr"] * group["scale"]
            # In-place GEMM avoids materializing a full normalized update.
            if s["left"]:
                p.addmm_(b, step, alpha=alpha)
            else:
                p.addmm_(step, b.T, alpha=alpha)
            s["age"], s["projection_step"] = age, t + 1
            # AdamW checkpoint machinery requires a scalar step entry.
            s["step"] = torch.tensor(float(t + 1), device="cpu")
        return loss


def make_optimizer(model, *, optimizer="adamw", exclude=(), **kwargs):
    """Only explicitly eligible hidden nn.Linear weights are projected.

    Pass additional excluded modules (including nonstandard heads) in exclude.
    Tied embeddings and standard named heads are excluded by parameter identity.
    adamw is literally the stock AdamW path; projection options are GaLore-only.
    """
    if optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), **kwargs)
    if optimizer != "galore":
        raise ValueError("unknown optimizer")
    blocked, eligible = set(), set()
    heads = {"lm_head", "head", "output", "output_head", "readout", "classifier"}
    for name, module in model.named_modules(remove_duplicate=False):
        if (isinstance(module, nn.Embedding) or name.split(".")[-1] in heads
                or any(module is item for item in exclude)):
            blocked.update(id(p) for p in module.parameters())
        elif isinstance(module, nn.Linear):
            eligible.add(id(module.weight))
    groups = {True: [], False: []}
    for p in model.parameters():
        if p.requires_grad:
            groups[p.ndim == 2 and id(p) in eligible and id(p) not in blocked].append(p)
    return GaLoreAdamW([{"params": ps, "galore": flag}
                       for flag, ps in groups.items() if ps], **kwargs)


def state_bytes(optimizer, params=None):
    """Actual unique tensor storage bytes, including projectors and step tensors."""
    selected = None if params is None else {id(p) for p in params}
    seen = set()
    total = 0
    for p, state in optimizer.state.items():
        if selected is not None and id(p) not in selected:
            continue
        for value in state.values():
            if torch.is_tensor(value):
                storage = value.untyped_storage()
                key = (value.device, storage.data_ptr())
                if key not in seen:
                    seen.add(key)
                    total += storage.nbytes()
    return total
