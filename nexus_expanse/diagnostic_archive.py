"""Read the native archive formats accepted by snapshot verification."""

from io import BytesIO

import torch

from nexus_expanse.checkpoint_transport import ImportedSkill
from nexus_expanse.unified import NexusExpanseUnified
from nexus_expanse.weight_editing import SCHEMA, SKILL_SNAPSHOT_LIMIT, restore_skill_payload


def restore_diagnostic_snapshot(raw):
    if not 1 <= len(raw) <= NexusExpanseUnified.SNAPSHOT_LIMIT:
        raise ValueError("snapshot is empty or exceeds its size limit")
    payload = torch.load(BytesIO(raw), weights_only=True, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("expected a verified model snapshot")
    if payload.get("schema") == SCHEMA:
        if len(raw) > SKILL_SNAPSHOT_LIMIT:
            raise ValueError("standalone skill exceeds the snapshot size limit")
        return restore_skill_payload(payload)
    return NexusExpanseUnified._restore_payload(payload, len(raw), fast_decode=True)


def backbone_of(model):
    return model.core if isinstance(model, ImportedSkill) else model.backbone


def context_of(model):
    return model.core.max_seq_len if isinstance(model, ImportedSkill) else model.max_seq_len
