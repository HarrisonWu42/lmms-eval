"""Batch already-processed Qwen Omni rows without sharing audio or video timing."""

from collections import defaultdict
from typing import Optional

import torch
import torch.nn.functional as F
from loguru import logger as eval_logger


# The leading dimension here counts media/patches, not prompts. Order must
# match the placeholders in the concatenation of the unpadded text rows.
_MEDIA_FIELDS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_values_videos",
    "video_grid_thw",
    "video_second_per_grid",
    "second_per_grid_ts",
)
_TEXT_FIELDS = ("input_ids", "attention_mask", "token_type_ids")
_AUDIO_FIELDS = ("input_features", "feature_attention_mask")


class OmniBatchError(ValueError):
    """An incompatibility for which a smaller generation group can be retried."""


def collate_omni_inputs(rows: list[dict], pad_token_id: Optional[int]) -> dict:
    """Keep each processor's placeholder expansion and seconds/grid intact."""
    if not rows:
        raise OmniBatchError("Cannot collate an empty Omni batch")
    if len(rows) == 1:
        return dict(rows[0])

    keys = set().union(*rows)
    unsupported = keys.difference(_TEXT_FIELDS, _MEDIA_FIELDS, _AUDIO_FIELDS)
    if unsupported:
        # Let the caller split this group rather than discard unknown metadata.
        raise OmniBatchError(f"Unsupported Omni processor fields: {sorted(unsupported)}")

    ids = [row["input_ids"] for row in rows]
    if any(t.ndim != 2 or t.shape[0] != 1 for t in ids):
        raise OmniBatchError("Each Omni request must produce exactly one input row")
    width = max(t.shape[1] for t in ids)
    if pad_token_id is None and any(t.shape[1] != width for t in ids):
        raise OmniBatchError("Missing pad token for variable-length prompts")

    batch = {}
    for key in _TEXT_FIELDS:
        if key == "token_type_ids" and key not in keys:
            continue
        padded = []
        for row, tokens in zip(rows, ids):
            values = row.get(key)
            if key == "attention_mask" and values is None:
                values = torch.ones_like(tokens)
            if values is None or values.shape != tokens.shape:
                raise OmniBatchError(f"Invalid {key} for a single Omni prompt")
            fill = (pad_token_id or 0) if key == "input_ids" else 0
            padded.append(F.pad(values, (width - tokens.shape[1], 0), value=fill))
        batch[key] = torch.cat(padded, dim=0)

    for key in _MEDIA_FIELDS:
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            batch[key] = torch.cat(values, dim=0)

    # Both families use per-request mel widths. Pad features and masks together on the right.
    audio_rows = [r for r in rows if r.get("input_features") is not None or r.get("feature_attention_mask") is not None]
    if audio_rows:
        for row in audio_rows:
            features, mask = row.get("input_features"), row.get("feature_attention_mask")
            if features is None or mask is None:
                raise OmniBatchError("Missing Omni mel features or frame mask")
            if features.ndim != 3 or mask.shape != (features.shape[0], features.shape[-1]):
                raise OmniBatchError("Omni mel features and frame mask disagree")
        frames = max(r["input_features"].shape[-1] for r in audio_rows)
        for key in _AUDIO_FIELDS:
            batch[key] = torch.cat([F.pad(r[key], (0, frames - r[key].shape[-1])) for r in audio_rows], dim=0)
    return batch


def generate_omni_rows(rows, generate, *, isolate_audio=False, separate_visuals=False):
    """Generate compatible rows together. None slots are retried by the single-item path.

    The caller groups by generation kwargs and processes one bounded chunk.
    Rows are (processor inputs, use_audio_in_video) or None on media failure.
    """
    results = [None] * len(rows)
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        if row is None:
            continue
        inputs, embedded_audio = row
        # Transformers 4.57.3 Qwen3 audio attention packs all clips together.
        # Only FA2 consumes its sequence boundaries; eager/SDPA can leak audio.
        isolated = isolate_audio and inputs.get("input_features") is not None
        visual = None
        if separate_visuals:
            visual = (inputs.get("image_grid_thw") is not None, inputs.get("video_grid_thw") is not None)
        groups[embedded_audio, index if isolated else None, visual].append(index)

    pending = [(indices, embedded) for (embedded, _, _), indices in reversed(groups.items())]
    while pending:
        indices, embedded_audio = pending.pop()
        try:
            answers = generate([rows[i][0] for i in indices], embedded_audio)
            if len(answers) != len(indices):
                raise OmniBatchError(f"Expected {len(indices)} Omni answers, got {len(answers)}")
        except (torch.OutOfMemoryError, OmniBatchError) as exc:
            eval_logger.warning("Omni generation failed for {} row(s): {}", len(indices), exc)
        except (ValueError, RuntimeError, TypeError) as exc:
            # A model exception does not identify the offending row. Isolate
            # it once on the prepared inputs, without decoding media again.
            eval_logger.error("Omni model failed for {} row(s): {}", len(indices), exc)
            if len(indices) == 1:
                results[indices[0]] = ""
            else:
                pending.extend(([i], embedded_audio) for i in reversed(indices))
            continue
        else:
            for i, answer in zip(indices, answers):
                results[i] = answer
            continue
        # Leave the exception scope before retrying so failed GPU tensors
        # aren't kept alive by a traceback. Never touch a successful sibling.
        if len(indices) > 1:
            mid = len(indices) // 2
            pending.extend([(indices[mid:], embedded_audio), (indices[:mid], embedded_audio)])
    return results
