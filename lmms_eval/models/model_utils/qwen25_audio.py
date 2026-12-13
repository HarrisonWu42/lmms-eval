"""Per-row Qwen2.5-Omni audio coverage and sampled video timing for lmms-eval."""

from contextlib import contextmanager

import numpy as np
import torch
from loguru import logger as eval_logger


def _av_chunk_ranges(token_indices, tokens_per_chunk, remove_index=0):
    """Include empty two-second windows when a sampled grid skips a window."""
    times = token_indices - remove_index
    edges = torch.arange(0, int(times[-1]) + 1, tokens_per_chunk, device=times.device)
    offsets = torch.searchsorted(times.contiguous(), edges).tolist() + [len(times)]
    return list(zip(offsets, offsets[1:]))


def _align_av_clip(inputs, clip, start, end, audio_id, video_id, merge_size, rate, seconds_per_chunk):
    """Keep each spatial grid together, before the audio of its actual time window."""
    ids = inputs["input_ids"][0, start:end]
    t, h, w = inputs["video_grid_thw"][clip].tolist()
    per_grid = h * w // merge_size ** 2
    step = int(rate * seconds_per_chunk)
    # Use the Thinker's float32 arithmetic even on boundaries near an integer.
    times = (torch.arange(t) * inputs["video_second_per_grid"][clip] * rate).long()
    video = torch.where(ids == video_id)[0]
    audio = torch.where(ids == audio_id)[0]
    if len(video) != t * per_grid or len(video) + len(audio) != len(ids):
        raise ValueError(f"Video {clip}: inconsistent grid and joint placeholders")
    # A stable sort preserves the original order within each modality.
    keys = torch.cat([(times // step * 2).repeat_interleave(per_grid), torch.arange(len(audio)) // step * 2 + 1])
    order = torch.cat([video, audio])[torch.argsort(keys, stable=True)]
    ids[:] = ids[order]


@contextmanager
def qwen25_av_chunks(model, embedded):
    """Use the same windows for Thinker positions as for joint placeholders."""
    if not embedded:
        yield
        return
    thinker = model.thinker
    original = vars(thinker).get("get_chunked_index")
    thinker.get_chunked_index = _av_chunk_ranges
    try:
        yield
    finally:
        if original is None:
            del thinker.get_chunked_index
        else:
            thinker.get_chunked_index = original


def check_audio_budget(model, length, max_new_tokens):
    config = getattr(getattr(model, "thinker", None), "config", None)
    limit = getattr(getattr(config, "text_config", None), "max_position_embeddings", None)
    if limit and length + max_new_tokens > limit:
        raise ValueError(f"Prompt ({length}) plus generation ({max_new_tokens}) exceeds context ({limit})")


def process_qwen25_row(processor, text, audios, images, videos, embedded, sources, rates, *, config=None, **options):
    """Expand one conversation and validate every decoded waveform against its span."""
    expected = len(sources)
    if len(audios or []) != expected:
        raise ValueError(f"Expected {expected} audio clips, got {len(audios or [])}")
    if audios:
        extractor = processor.feature_extractor
        hop = extractor.hop_length
        for i, wave in enumerate(audios):
            if np.ndim(wave) != 1 or len(wave) <= 2 * hop:
                raise ValueError(f"Audio clip {i}: need mono audio with at least {2 * hop + 1} samples")
        capacity = (max(extractor.n_samples, max(map(len, audios))) + hop - 1) // hop * hop
        options["audio_kwargs"] = {"max_length": capacity, "truncation": False}
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt",
                       padding=True, use_audio_in_video=embedded, **options)
    if videos and rates is not None and (sources or len(videos) > 1):
        patch = processor.video_processor.temporal_patch_size
        inputs["video_second_per_grid"] = torch.tensor([patch / f for f in rates], dtype=torch.float32)
    if embedded:
        # Task-local runners preprocess before a model is available.
        # Use the Qwen2.5 processor defaults in that case.
        merge = config.vision_config.spatial_merge_size if config is not None else processor.video_processor.merge_size
        rate = config.position_id_per_seconds if config is not None else 25
        seconds = config.seconds_per_chunk if config is not None else 2
        video_id = processor.tokenizer.convert_tokens_to_ids(processor.video_token)
    if audios:
        mask = inputs.get("feature_attention_mask")
        shape = getattr(inputs.get("input_features"), "shape", ())
        if mask is None or mask.shape != (expected, capacity // hop) or len(shape) != 3 or shape[::2] != mask.shape:
            raise ValueError(f"Expected audio shape {(expected, capacity // hop)}, got features {shape} and mask {getattr(mask, 'shape', None)}")
        ids = inputs["input_ids"][0].tolist()
        token, bos, eos = (processor.tokenizer.convert_tokens_to_ids(t) for t in
                           (processor.audio_token, processor.audio_bos_token, processor.audio_eos_token))
        if ids.count(bos) != expected or ids.count(eos) != expected:
            raise ValueError(f"Expected {expected} audio spans, got {ids.count(bos)} starts and {ids.count(eos)} ends")
        positions = torch.arange(mask.shape[1])
        end = total = video_index = 0
        for i, wave in enumerate(audios):
            frames = (len(wave) + hop - 1) // hop
            if not torch.equal(mask[i], positions < frames):
                raise ValueError(f"Audio clip {i}: expected {frames} consecutive frames, got {mask[i].sum().item()}")
            start = ids.index(bos, end)
            end = ids.index(eos, start)
            tokens = (frames + 1) // 4
            if ids[start:end].count(token) != tokens:
                raise ValueError(f"Audio clip {i}: expected {tokens} audio placeholders, got {ids[start:end].count(token)}")
            if sources[i] == "video":
                _align_av_clip(inputs, video_index, start + 1, end, token, video_id, merge, rate, seconds)
                video_index += 1
            eval_logger.debug("Audio clip {}: rate={} samples={} capacity={} expected={} actual={} audio_tokens={}",
                              i, extractor.sampling_rate, len(wave), capacity, frames, int(mask[i].sum()), tokens)
            total += tokens
        if ids.count(token) != total:
            raise ValueError(f"Expected {total} audio placeholders, got {ids.count(token)}")
    return inputs


def process_task_inputs(processor, qwen25, *, text, audio, images, videos, use_audio_in_video,
                        forward_video_fps=True, **options):
    """Task-local protocols use one video and either its track or one separate waveform."""
    if (not qwen25 or not hasattr(processor, "feature_extractor")
            or (not use_audio_in_video and audio is None and processor.audio_token not in text)):
        return processor(text=text, audio=audio, images=images, videos=videos, use_audio_in_video=use_audio_in_video,
                         return_tensors="pt", padding=True, **options)
    fps = options.get("fps")
    if forward_video_fps and videos and (fps is None or not np.isfinite(fps) or fps <= 0):
        raise ValueError(f"Expected sampled video fps for Qwen2.5-Omni audio, got {fps}")
    return process_qwen25_row(processor, text, audio, images, videos, use_audio_in_video,
                              ["video" if use_audio_in_video else "audio"], [fps] if fps is not None else None, **options)


def move_task_inputs(inputs, model, qwen25, max_new_tokens):
    """Keep the grid interval in fp32 even when model features use bfloat16."""
    if not qwen25 or "input_features" not in inputs:
        return inputs.to(model.device).to(model.dtype)
    check_audio_budget(model, inputs["input_ids"].shape[-1], max_new_tokens)
    inputs = inputs.to(model.device)
    seconds = inputs.get("video_second_per_grid")
    inputs = inputs.to(model.dtype)
    if seconds is not None:
        inputs["video_second_per_grid"] = seconds
    return inputs
