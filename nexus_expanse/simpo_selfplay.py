"""Reference-free, response-masked byte SimPO with transactional anchor protection."""
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

DOMAINS = ('prose', 'code', 'instruction', 'math', 'safety')


@dataclass(frozen=True)
class BytePreference:
    prompt: bytes
    chosen: bytes
    rejected: bytes
    domain: str


def validate_preferences(rows, *, blocked=()):
    if not rows:
        raise ValueError('empty preference corpus')
    total = math_bytes = 0
    forbidden = set()
    for raw in blocked:
        forbidden.update(raw[i:i+32] for i in range(len(raw)-31))
    for row in rows:
        if row.domain not in DOMAINS:
            raise ValueError('unknown preference domain')
        for response in (row.chosen, row.rejected):
            for raw in (row.prompt, response):
                if type(raw) is not bytes or not raw:
                    raise ValueError('nonempty raw UTF-8 byte prompt/response required')
                raw.decode('utf-8', errors='strict')
            raw = row.prompt + response
            if forbidden.intersection(raw[i:i+32] for i in range(len(raw)-31)):
                raise ValueError('training overlaps held-out 32-byte window')
            total += len(raw)
            if row.domain == 'math':
                math_bytes += len(raw)
    if math_bytes > 0.15 * total:
        raise ValueError('math byte share exceeds 15%')
    return dict(training_bytes=total, math_bytes=math_bytes, math_share=math_bytes/total,
                shared_32_byte_windows=0)


def response_log_probability(logits, targets, response_mask):
    """Length-normalized log p(response|prompt); prompt and padding contribute zero."""
    if logits.ndim != 3 or logits.shape[-1] != 256 or targets.shape != logits.shape[:2] or response_mask.shape != targets.shape:
        raise ValueError('expected [batch,time,256] byte logits and aligned targets/mask')
    if targets.dtype != torch.long or response_mask.dtype != torch.bool or (targets < 0).any() or (targets > 255).any():
        raise ValueError('targets must be bytes and mask must be boolean')
    count = response_mask.sum(-1)
    if (count == 0).any():
        raise ValueError('every row requires at least one response byte')
    logp = logits.float().log_softmax(-1).gather(-1, targets[..., None]).squeeze(-1)
    return logp.masked_fill(~response_mask, 0.0).sum(-1) / count.float()


def simpo_loss(chosen, rejected, *, beta=2.0, gamma=0.5, sft_weight=1.0):
    if (not math.isfinite(beta) or beta <= 0 or not math.isfinite(gamma) or gamma < 0
            or not math.isfinite(sft_weight) or sft_weight < 0):
        raise ValueError('invalid SimPO hyperparameters')
    if chosen.shape != rejected.shape or not chosen.numel():
        raise ValueError('aligned nonempty preference scores required')
    chosen, rejected = chosen.float(), rejected.float()
    return F.softplus(gamma - beta*(chosen-rejected)).mean() - sft_weight*chosen.mean()


def augment_sft_loss(base_loss, chosen=None, rejected=None, *, weight=0.0, **options):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('simpo weight must be finite and nonnegative')
    if weight == 0.0:
        return base_loss  # Same object and graph; no reference, scorer or extra forward.
    return base_loss + weight*simpo_loss(chosen, rejected, **options)


def preference_scores(model, row):
    device = next(model.parameters()).device
    joined = [row.prompt + row.chosen, row.prompt + row.rejected]
    limit = model.max_seq_len
    if max(map(len, joined)) - 1 > limit:
        raise ValueError('preference exceeds model context; truncation is forbidden')
    length = max(map(len, joined)) - 1
    inputs = torch.zeros(2, length, device=device, dtype=torch.long)
    targets = inputs.clone()
    mask = torch.zeros_like(inputs, dtype=torch.bool)
    for index, raw in enumerate(joined):
        values = torch.tensor(list(raw), device=device, dtype=torch.long)
        inputs[index, :len(raw)-1] = values[:-1]
        targets[index, :len(raw)-1] = values[1:]
        mask[index, len(row.prompt)-1:len(raw)-1] = True
    logits = model.forward_neural(inputs)[0]
    return response_log_probability(logits, targets, mask)


@torch.no_grad()
def fw128_bpb(model, raw):
    if type(raw) is not bytes or len(raw) < 2:
        raise ValueError('fw128 anchor requires at least two raw bytes')
    total = count = 0
    device = next(model.parameters()).device
    window = min(128, model.max_seq_len)
    training = model.training
    model.eval()
    try:
        for start in range(0, len(raw)-1, window):
            block = raw[start:start+window+1]
            tokens = torch.tensor(list(block), device=device, dtype=torch.long)[None]
            logits = model.forward_neural(tokens[:, :-1])[0].float()
            total += float(F.cross_entropy(logits.reshape(-1, 256), tokens[:, 1:].reshape(-1), reduction='sum'))
            count += len(block)-1
    finally:
        model.train(training)
    return total/(count*math.log(2))


class SimPOSelfPlayTrainer:
    """One base model, no reference model or inference-state additions."""
    def __init__(self, model, optimizer, rows, anchor, *, weight=1.0, beta=2.0,
                 gamma=0.5, sft_weight=1.0, blocked=(), score=fw128_bpb):
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('simpo weight must be finite and nonnegative')
        # Validate even when the optional loss is off; the existing CLI bypasses
        # this trainer entirely for exact legacy SFT parity at weight=0.
        simpo_loss(torch.zeros(1), torch.zeros(1), beta=beta, gamma=gamma, sft_weight=sft_weight)
        self.corpus = validate_preferences(rows, blocked=(anchor, *blocked))
        self.model, self.optimizer, self.rows, self.anchor = model, optimizer, rows, anchor
        self.weight, self.beta, self.gamma, self.sft_weight = weight, beta, gamma, sft_weight
        self.score = score
        self.baseline = float(score(model, anchor))
        if not math.isfinite(self.baseline):
            raise ValueError('nonfinite fw128 baseline')
        self.ledger = []
        self.stopped = False

    def step(self, index):
        if self.stopped:
            raise RuntimeError('anchor guard stopped adaptation')
        if self.weight == 0:
            return dict(accepted=False, reason='disabled', weight_max_diff=0.0)
        state = {key: val.detach().clone() for key, val in self.model.state_dict().items()}
        optimizer_state = deepcopy(self.optimizer.state_dict())
        gradients = [None if p.grad is None else p.grad.detach().clone() for p in self.model.parameters()]
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        mode = self.model.training
        before = float(self.score(self.model, self.anchor))
        try:
            # Eval mode allows gradients while retaining deterministic calibrated gates.
            self.model.eval()
            scores = preference_scores(self.model, self.rows[index % len(self.rows)])
            loss = self.weight*simpo_loss(scores[:1], scores[1:], beta=self.beta, gamma=self.gamma, sft_weight=self.sft_weight)
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in self.model.parameters()):
                raise ValueError('nonfinite gradient')
            self.optimizer.step()
            after = float(self.score(self.model, self.anchor))
            if not math.isfinite(after) or after-self.baseline > 0.01:
                raise ValueError('fw128 rollback guard')
            record = dict(accepted=True, loss=float(loss.detach()), fw128_bpb=after, anchor_drift=after-self.baseline)
        except BaseException as exc:
            self.model.load_state_dict(state)
            self.optimizer.load_state_dict(optimizer_state)
            for p, grad in zip(self.model.parameters(), gradients, strict=True):
                p.grad = grad
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)
            self.stopped = True
            self.ledger.append(dict(accepted=False, reason=str(exc), rollback_bit_exact=all(
                torch.equal(val, self.model.state_dict()[key]) for key, val in state.items()), fw128_bpb=before))
            if not isinstance(exc, (ValueError, RuntimeError)):
                raise
            return self.ledger[-1]
        finally:
            self.model.train(mode)
        self.ledger.append(record)
        return record
