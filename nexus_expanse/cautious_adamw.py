"""Cautious AdamW from Liang et al. (arXiv:2411.16085)."""

import math

import torch


class CautiousAdamW(torch.optim.Optimizer):
    """Apply sign alignment to the update while leaving both Adam moments intact."""

    def __init__(self, params, *, lr=0.003, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        if (not math.isfinite(lr) or lr < 0 or not math.isfinite(eps) or eps <= 0
                or not math.isfinite(weight_decay) or weight_decay < 0
                or any(not 0 <= beta < 1 for beta in betas)):
            raise ValueError("invalid Cautious AdamW hyperparameters")
        beta1, beta2 = betas
        super().__init__(params, dict(lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (beta1, beta2) = group["lr"], group["betas"]
            for param in group["params"]:
                grad = param.grad
                if grad is None or not param.numel():
                    continue
                if grad.layout != torch.strided or param.is_complex():
                    raise ValueError("Cautious AdamW requires real dense gradients")
                state = self.state[param]
                if not state:
                    state.update(step=torch.zeros((), device="cpu"), exp_avg=torch.zeros_like(param),
                                 exp_avg_sq=torch.zeros_like(param))
                state["step"].add_(1)
                step = state["step"].item()
                exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                param.mul_(1 - lr * group["weight_decay"])
                exp_avg.lerp_(grad, 1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                mask = (exp_avg * grad > 0).to(grad.dtype)
                mask.div_(mask.mean().clamp_min_(1e-3))
                direction = mask.mul_(exp_avg)
                denom = exp_avg_sq.sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
                param.addcdiv_(direction, denom, value=-lr / (1 - beta1 ** step))
