# Phase 60 cached stem and Byte-Rho

Phase 60 extends native warm-start training. See the current protocol
for cache bounds, codecs, CLI usage and qualification.

```sh
python -m nexus_expanse.cli train --device cuda --dtype bf16 --use-sdpa \
  --init-snapshot base.pt --train-file fit.bin --eval-file held.bin \
  --directory /path/to/run --stem-cache-dir /path/to/stem_cache \
  --optimizer adamw --lr-schedule wsd --ema-decay .98 \
  --cache-stem-layers 9 --stem-cache-quant int8 --max-cache-gb 16 \
  --byte-rho-topk .30 --byte-rho-anchor .05 \
  --until-complete --save-snapshot /path/to/trained.pt --snapshot-quant int8
```

[Phase 60 protocol](PHASE60_CSSB_BYTERHO_PREREG.md)
