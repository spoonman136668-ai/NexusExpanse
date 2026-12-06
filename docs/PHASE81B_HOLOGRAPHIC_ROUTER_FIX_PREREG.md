# Phase 81b holographic router CPU gate

Base and comparator receipt: `2f2557f349b0af1aa2c2d57cbcbd0c5e85bac4a8`.
Reuse the [Phase 81 preregistration](PHASE81_HOLOGRAPHIC_WEIGHT_FOLDING_PREREG.md)
and [corpus manifest](PHASE81_CORPUS_MANIFEST.json). Seeds 9301–9305, dense
control, geometry, initialization, update order and count, byte streams,
optimizer, evaluation, and all acceptance thresholds carry forward. The
original +0.01 BPB check missed on seeds 9302 and 9304. Seed 9305 also missed
the stricter zero-regression check. Both checks remain in force.

The Phase 81b treatment keeps four modes and one physical FFN per boundary.
It uses a symmetric 0.5 tanh logit cap, a 0.1 proportional post-step bias
gain, and the exact unit-forward straight-through factor from the unbiased
full-mode softmax. The original learned keys and their initialization carry
forward. Record held-out assignments from the actual bounded selector. Report
all five seeds and both protected-domain checks. Run bare offline pytest and
the standalone 100-probe causality check, in addition to the original gate's
100 probes for each exported arm. Compare explicit flag-off training and
output bytes with the Phase 81 tip. GPU and 122M deployment are unverified.
