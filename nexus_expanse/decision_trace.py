"""Native causal replay and direct next-byte logit attribution."""

import math
import random
import sys

import torch
import torch.nn.functional as F

from nexus_expanse.byte_decode import engram_forecast
from nexus_expanse.checkpoint_transport import ImportedSkill
from nexus_expanse.concept_sae import encode, feature_vector, sha256
from nexus_expanse.diagnostic_archive import backbone_of, context_of, restore_diagnostic_snapshot
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.kv_cache import CausalKVCache
from nexus_expanse.unified import ByteForecast


class _DecisionProbe:
    decompose = True

    def __init__(self, intervention, sae):
        self.intervention = intervention
        self.sae = sae
        self.components = {}
        self.layers = {}
        self.position = 0
        self.neural_logits = None

    def _row(self, tensor):
        return tensor.reshape(-1, tensor.shape[-1])[self.position]

    def _remove(self, residual, vector):
        patched = residual.clone()
        self._row(patched).sub_(vector.to(patched))
        return patched

    def begin(self, initial, length):
        self.position = length - 1
        self.components[("input", None, None)] = self._row(initial).double()

    def readout(self, logits):
        self.neural_logits = self._row(logits).clone()

    def attention(self, layer, before, after, context, projection, heads):
        for index, chunk in enumerate(context.view(heads, -1)):
            start = index * chunk.numel()
            weight = projection.weight[:, start:start + chunk.numel()]
            key = ("attention_head", layer, index)
            self.components[key] = F.linear(chunk.double(), weight.double())
        pieces = [self.components["attention_head", layer, index] for index in range(heads)]
        self.components["attention_bias_and_roundoff", layer, None] = (
            self._row(after).double() - self._row(before).double() - torch.stack(pieces).sum(0)
        )
        if self.intervention in self.components and self.intervention[:2] == ("attention_head", layer):
            after = self._remove(after, self.components[self.intervention])
        return after

    def addition(self, layer, name, residual, update):
        key = (name, layer, None)
        self.components[key] = self._row(update).double()
        return self._remove(residual, self.components[key]) if self.intervention == key else residual

    def residual(self, layer, residual):
        row = self._row(residual)
        if self.intervention is not None and self.intervention[:2] == ("sae_feature", layer):
            vector = feature_vector(self.sae, encode(self.sae, row), self.intervention[2])
            residual = self._remove(residual, vector)
        self.layers[layer] = self._row(residual).clone()
        return residual


def _prefill_with_probe(model, prompt, probe):
    stream = model.stream
    if isinstance(stream, CausalKVCache):
        stream.probe = probe
        try:
            forecast = model.prefill(prompt, adapt=False)
        finally:
            stream.probe = None
        if model.reader.pending is None:
            # The fast path reads a single cache rebuild. Its return is retained
            # below via the scoped wrapper in _run.
            return forecast
        probe.layers.clear()
        return forecast

    if len(prompt) > 1:
        model.prefill(prompt[:-1], adapt=False)
    native = stream.append
    remaining = 1 + int(model.reader.pending is not None)

    def append(byte):
        nonlocal remaining
        remaining -= 1
        stream.probe = probe if remaining == 0 else None
        return native(byte)

    stream.append = append
    try:
        return model.step(prompt[-1], adapt=False)
    finally:
        stream.probe = None
        stream.append = native


@torch.inference_mode()
def _run(snapshot, prompt, intervention, sae, engram, engram_alpha, always_wake, no_episodic):
    model = restore_diagnostic_snapshot(snapshot)
    probe = _DecisionProbe(intervention, sae)
    if isinstance(model, ImportedSkill):
        tokens = torch.tensor([list(prompt[-context_of(model):])])
        logits = model(tokens, probe=probe)[0, -1]
        neural = probe.neural_logits
        patch = neural.double().softmax(0)
        forecast = ByteForecast(logits.double().softmax(0), patch, patch, 0.0)
    else:
        model.no_episodic = no_episodic
        if always_wake:
            model.reader.minimum_probability = 2.0
        stream = model.stream
        logits = []
        # Capture the real neural logits returned to the patch reader, preserving
        # the native computation, saved cursor and patch-sleep decisions.
        method = "rebuild" if isinstance(stream, CausalKVCache) else "append"
        native = getattr(stream, method)

        def capture(*args, **kwargs):
            result = native(*args, **kwargs)
            if stream.probe is not None:
                logits.append(result)
            return result

        setattr(stream, method, capture)
        try:
            forecast = _prefill_with_probe(model, prompt, probe)
        finally:
            delattr(stream, method)
        neural = logits[-1] if probe.layers else None
    final, gain = (engram_forecast(forecast.mixed, prompt, engram, engram_alpha)
                   if engram is not None else (forecast.mixed, 0.0))
    return model, probe, neural, forecast, final, gain


def _log_target(probabilities, target):
    return math.log(max(float(probabilities[target]), sys.float_info.min))


def _identity(key):
    kind, layer, index = key
    return dict(component=kind, layer=layer, index=index)


def _neural_report(model, probe, sae, target, neural):
    if neural is None:
        return [], [], None, None
    backbone = backbone_of(model)
    norm = backbone.out_norm
    weights = model.readout.weight if isinstance(model, ImportedSkill) else getattr(backbone, "readout_weight", backbone.emb.weight)
    readout = weights[target].double()
    final = probe.layers[len(backbone.layers) - 1].double()
    # Fix final LayerNorm's mean-centering operator and baseline variance.
    # Each residual vector projects linearly through this common readout.
    scale = (final.var(unbiased=False) + norm.eps).rsqrt()
    direction = (readout * norm.weight.double()) * scale
    direction = direction - direction.mean()
    bias = float(readout @ norm.bias.double())
    sum_vectors = torch.stack(tuple(probe.components.values())).sum(0)
    probe.components["residual_roundoff", None, None] = final - sum_vectors
    scores = [(key, float(vector @ direction)) for key, vector in probe.components.items()]
    features = []
    if sae is not None:
        layer = sae["layer"]
        code = encode(sae, probe.layers[layer])
        features = [(("sae_feature", layer, index), float(feature_vector(sae, code, index).double() @ direction))
                    for index in torch.nonzero(code, as_tuple=True)[0].tolist()]
    error = float(neural[target]) - (sum(value for _, value in scores) + bias)
    return scores, features, bias, error


def trace_decision(snapshot, prompt, *, sae=None, engram=None, engram_alpha=0.35,
                   always_wake=False, no_episodic=False, control_seed=42):
    if type(prompt) is not bytes or not 1 <= len(prompt) <= 4096:
        raise ValueError("trace prompt must contain 1..4096 raw bytes")
    if not math.isfinite(engram_alpha) or not 0 <= engram_alpha <= 0.9:
        raise ValueError("invalid engram alpha")
    if sae is not None and sae.get("snapshot_sha256") != sha256(snapshot):
        raise ValueError("SAE parent snapshot SHA-256 mismatch")
    args = (sae, engram, engram_alpha, always_wake, no_episodic)
    with forbid_donor_forward() as guard:
        model, probe, neural, forecasts, final, gain = _run(snapshot, prompt, None, *args)
        target = int(final.argmax())
        target_log = _log_target(final, target)
        raw_target = None if neural is None else float(neural[target])
        scores, features, bias, error = _neural_report(model, probe, sae, target, neural)
        patch_log = _log_target(forecasts.patch, target)
        mixed_log = _log_target(forecasts.mixed, target)
        no_memory = (engram_forecast(forecasts.patch, prompt, engram, engram_alpha)[0]
                     if engram is not None else forecasts.patch)
        standalone = isinstance(model, ImportedSkill)
        episodic_enabled = not no_episodic and not standalone
        expert_delta = _log_target(no_memory, target) - target_log
        memory = {
            "episodic": dict(enabled=episodic_enabled, confidence=forecasts.confidence,
                             mixture_weight=model.arbitrator.weight(forecasts.confidence) if episodic_enabled else 0.0,
                             attribution_log_probability=mixed_log - patch_log if episodic_enabled else 0.0,
                             ablation_log_probability_delta=expert_delta if episodic_enabled else 0.0),
            "ssd_engram": dict(enabled=engram is not None, mixture_weight=gain,
                               index_sha256=None if engram is None else engram.index_sha256,
                               attribution_log_probability=target_log - mixed_log,
                               ablation_log_probability_delta=mixed_log - target_log),
        }
        if standalone:
            memory["static_byte_prior"] = dict(enabled=bool(model.prior_alpha), mixture_weight=model.prior_alpha,
                                               attribution_log_probability=mixed_log - patch_log,
                                               ablation_log_probability_delta=expert_delta)
        removable = {"attention_head", "mlp", "delta_recurrent", "entity_slots"}
        candidates = features if len(features) >= 2 else [(key, value) for key, value in scores if key[0] in removable]
        space = "sae_feature" if len(features) >= 2 else "neural_component"
        if not candidates:
            candidates = [((name, None, None), row["attribution_log_probability"])
                          for name, row in memory.items() if row["enabled"]]
            space = "active_memory_expert"

        def ablate(key):
            if key[0] in memory:
                delta = memory[key[0]]["ablation_log_probability_delta"]
                return dict(**_identity(key), target_log_probability=target_log + delta,
                            log_probability_delta=delta, neural_logit_delta=None)
            _, _, patched_logits, _, patched, _ = _run(snapshot, prompt, key, *args)
            log_probability = _log_target(patched, target)
            patched_neural = None if patched_logits is None else float(patched_logits[target])
            return dict(**_identity(key), target_log_probability=log_probability,
                        log_probability_delta=log_probability - target_log,
                        neural_logit_delta=None if patched_neural is None else patched_neural - raw_target)

        top, control = None, None
        if candidates:
            best = max(range(len(candidates)), key=lambda index: abs(candidates[index][1]))
            top = ablate(candidates[best][0])
            alternatives = [key for index, (key, _) in enumerate(candidates) if index != best]
            if alternatives:
                control = ablate(random.Random(control_seed).choice(alternatives))

    return dict(target_byte=target, target_hex=f"{target:02x}", target_probability=float(final[target]),
                target_log_probability=target_log, neural_active=neural is not None, neural_logit=raw_target,
                output_norm_bias=bias, neural_dla_error=error, log_probability_floor=sys.float_info.min,
                neural_dla=[dict(**_identity(key), logit=value) for key, value in scores],
                sae_dla=[dict(**_identity(key), logit=value) for key, value in features],
                memory=memory, ablation=dict(space=space, control_seed=control_seed, top=top, control=control),
                donor_forward_calls=guard.donor_forward_calls)
