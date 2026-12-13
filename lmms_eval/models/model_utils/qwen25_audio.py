"""Per-row Qwen2.5-Omni audio coverage and sampled video timing for lmms-eval."""

import re
from contextlib import contextmanager

import torch
from loguru import logger as eval_logger

from .qwen_omni_preprocess import (
    audio_clips,
    call_omni_processor,
    compute_dynamic_audio_max_length,
    move_inputs_to_device,
    normalize_video_fps_list,
    warn_if_long_context_or_eager,
)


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


def process_qwen25_row(processor, text, audios, images, videos, embedded, sources, rates, *, config=None, **options):
    """Expand once and validate the actual waveform lengths against each span."""
    expected = len(sources)
    audios = audio_clips(audios)
    if len(audios) != expected:
        raise ValueError(f"Expected {expected} audio clips, got {len(audios)}")
    inputs, lengths = call_omni_processor(
        processor, text=text, audios=audios, images=images, videos=videos, use_audio_in_video=embedded,
        video_fps_list=rates, is_qwen3=False, return_audio_lengths=True, logger=eval_logger, **options,
    )
    if expected:
        extractor = processor.feature_extractor
        hop = extractor.hop_length
        capacity = compute_dynamic_audio_max_length(max(lengths), extractor)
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
        for i, samples in enumerate(lengths):
            frames = (samples + hop - 1) // hop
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
                              i, extractor.sampling_rate, samples, capacity, frames, int(mask[i].sum()), tokens)
            total += tokens
        if ids.count(token) != total:
            raise ValueError(f"Expected {total} audio placeholders, got {ids.count(token)}")
    return inputs


def process_task_inputs(processor, qwen25, *, text, audio, images, videos, use_audio_in_video,
                        forward_video_fps=True, fps=None, **options):
    """Task runners own the media protocol, including the explicit no-FPS ablation."""
    rates = normalize_video_fps_list({"fps": fps}) if forward_video_fps else []
    if not hasattr(processor, "feature_extractor"):
        # Non-Omni reference processors may expose only the original flat interface.
        if rates:
            options["fps"] = rates[0] if len(rates) == 1 else rates
        return processor(text=text, audio=audio, images=images, videos=videos, use_audio_in_video=use_audio_in_video,
                         return_tensors="pt", padding=True, **options)
    if videos and forward_video_fps and len(rates) != len(videos):
        if fps is not None or use_audio_in_video or audio is not None:
            raise ValueError(f"Expected one sampled fps per video, got {fps}")
        eval_logger.warning("Missing video sampling metadata, using processor defaults")
    if qwen25:
        audio = audio_clips(audio)
        sources = ["audio"] * len(audio)
        if use_audio_in_video:
            # Native expansion consumes both kinds of audio in prompt order.
            prompt = text if isinstance(text, str) else text[0]
            names = {processor.audio_token: "audio", processor.video_token: "video"}
            sources = [names[token] for token in re.findall("|".join(map(re.escape, names)), prompt)]
            if sources.count("video") != len(videos):
                raise ValueError("Embedded video count does not match the task prompt")
        return process_qwen25_row(processor, text, audio, images, videos, use_audio_in_video, sources, rates, **options)
    return call_omni_processor(
        processor, text=text, audios=audio, images=images, videos=videos, use_audio_in_video=use_audio_in_video,
        video_fps_list=rates, is_qwen3=True, logger=eval_logger, **options,
    )


def move_task_inputs(inputs, model, qwen25, max_new_tokens, *, context_policy="warn"):
    thinker = getattr(model, "thinker", model)
    tower = getattr(thinker, "audio_tower", None)
    warn_if_long_context_or_eager(
        inputs, getattr(thinker, "config", getattr(model, "config", None)), is_qwen3=not qwen25,
        attn_implementation=getattr(getattr(tower, "config", None), "_attn_implementation", None),
        max_new_tokens=max_new_tokens, context_policy=context_policy, logger=eval_logger,
    )
    return move_inputs_to_device(inputs, model.device, model.dtype)
