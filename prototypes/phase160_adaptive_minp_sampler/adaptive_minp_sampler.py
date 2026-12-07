"""Stateless, raw-byte entropy-adaptive sampling; no model or KV ownership."""
from dataclasses import dataclass
import math
import torch

H_MAX = math.log(256)


@dataclass(frozen=True)
class AdaptiveMinP:
    enabled: bool = True
    t_min: float = 0.1
    t_max: float = 1.5
    theta: float = 1.0
    min_p: float = 0.05

    def __post_init__(self):
        if not all(map(math.isfinite, (self.t_min, self.t_max, self.theta, self.min_p))):
            raise ValueError("configuration must be finite")
        if not (0 <= self.t_min <= self.t_max and self.theta > 0 and 0 <= self.min_p <= 1):
            raise ValueError("invalid temperature, theta or min_p")

    @torch.no_grad()
    def sample(self, logits, *, generator=None, baseline=None):
        """One [256] floating-point vector; return byte int, never mutate input.

        Disabled delegates verbatim to the existing sampler (including RNG).
        Enabled NaN/-inf are impossible; +inf ties share mass; all-invalid -> 0.
        For reproducibility, supply a generator on the logits device.
        """
        if not self.enabled:
            if baseline is None:
                raise ValueError("disabled mode requires the original sampler")
            return baseline(logits, generator=generator)
        if logits.shape != (256,) or not logits.is_floating_point():
            raise ValueError("expected one floating-point vector of 256 byte logits")
        x = logits if logits.dtype in (torch.float32, torch.float64) else logits.float()
        logp = torch.log_softmax(x, dim=0)
        h = torch.special.entr(logp.exp()).sum().item()
        if not math.isfinite(h):
            # Exceptional path only: sanitize NaN, infinities and overflow.
            pos = torch.isposinf(x)
            if pos.any().item():
                x = torch.zeros_like(x).masked_fill_(~pos, -math.inf)
            else:
                x = x.masked_fill(~torch.isfinite(x), -math.inf)
                if not torch.isfinite(x).any().item():
                    return 0
            logp = torch.log_softmax(x, dim=0)
            h = torch.special.entr(logp.exp()).sum().item()
        ratio = min(1.0, max(0.0, h / H_MAX))
        temp = self.t_min + (self.t_max - self.t_min) * ratio ** self.theta
        if temp == 0 or temp < torch.finfo(logp.dtype).tiny:
            return int(x.argmax().item())
        if temp > torch.finfo(logp.dtype).max:
            logp = logp.double()
        # Relative weights have max exactly 1: Min-P needs no normalization.
        weights = ((logp - logp.max()) / temp).exp_()
        weights.masked_fill_(weights < self.min_p, 0)
        return int(torch.multinomial(weights, 1, generator=generator).item())
