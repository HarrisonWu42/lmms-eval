"""Shared audio/video preprocessing helpers for Qwen2.5-Omni and Qwen3-Omni wrappers.

First-principles contract aligned with `transformers == 4.57.3` and `qwen_omni_utils`:
1. Never silently truncate audio: pass a fresh call-site `audio_kwargs={"truncation": False, ...}`.
   For Qwen2.5-Omni (`padding="max_length"`), dynamically set `max_length` rounded up to a hop
   multiple >= `max_audio_len + n_fft // 2` (and >= `n_fft`), matching 300s zero-pad Mel values
   to 0.0 max_diff while supporting arbitrary >300s multi-audio batches without 300s STFT waste.
2. Preserve real sampled video FPS and `float32` `video_second_per_grid`:
   - Single video / uniform FPS: pass scalar `fps` natively to HF processor.
   - Multi-video heterogeneous FPS + `use_audio_in_video=False`: pass scalar `fps`, write exact
     per-video `float32` `video_second_per_grid`.
   - Multi-video heterogeneous FPS + `use_audio_in_video=True`: compose the processor's own
     sub-components (`feature_extractor`, `image_processor`, `video_processor`,
     `replace_multimodal_special_tokens`, `tokenizer`) with exact per-video `float32`
     `video_second_per_grid` so `input_ids` interleaving and TMRoPE stay 100% consistent.
3. Keep `use_audio_in_video` sample-scoped (`None`=PyAV auto-probe, `True`/`False` respected,
   `False` when no video is present) and protect `video_second_per_grid` from BF16 downcasting.
4. Support explicit optional `max_audio_seconds` truncation with warning, plus non-destructive
   warnings when sequence length exceeds `max_position_embeddings` or non-FA2 sees long audio.

Qwen2.5 low-FPS placeholder and Thinker chunk alignment are applied by qwen25_audio
after media expansion, before collating independent requests.
"""

from __future__ import annotations

import math
from inspect import Parameter, signature
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np

try:
    import av
except ImportError:  # pragma: no cover - optional runtime dependency
    av = None

VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv", ".webm")
_FEATURE_DTYPE_KEYS: frozenset[str] = frozenset({"pixel_values", "pixel_values_videos", "input_features", "audio_features"})
_FP32_PROTECTED_KEYS: frozenset[str] = frozenset({"video_second_per_grid", "second_per_grid_ts"})


def require_greedy_generation(generation, task):
    """Check both public and Thinker overrides before evaluating or caching a question."""
    required = {"do_sample": False, "temperature": 0, "num_beams": 1, "num_return_sequences": 1}
    for prefix in ("", "thinker_"):
        for key, default in required.items():
            value = generation.get(prefix + key, default)
            if value != default or (key == "do_sample" and value is not False):
                raise ValueError(f"{task} requires greedy generation ({prefix}{key}={default})")
    if generation.get("thinker_generation_config") is not None:
        raise ValueError(f"{task} requires greedy generation without a custom Thinker config")


def is_video_path(value: Any) -> bool:
    return isinstance(value, str) and value.lower().endswith(VIDEO_EXTENSIONS)


def strip_file_scheme(path: str) -> str:
    return path[len("file://") :] if path.startswith("file://") else path


def normalize_use_audio_in_video(value: Optional[Union[bool, int, str]]) -> Optional[bool]:
    """Normalize `use_audio_in_video` model arg into `True`, `False`, or `None` (auto)."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "0", "no"}:
            return False
        if normalized in {"none", "auto"}:
            return None
    raise ValueError(f"Invalid use_audio_in_video value: {value}")


def normalize_optional_float(value: Optional[Union[int, float, str]], *, name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return parsed


def normalize_audio_waveform(
    audio: Any,
    current_sample_rate: int,
    *,
    target_sample_rate: int = 16000,
    max_audio_seconds: Optional[float] = None,
    logger: Any = None,
) -> np.ndarray:
    """Convert audio to 1D mono float32 at `target_sample_rate` with optional explicit truncation."""
    if not isinstance(audio, np.ndarray):
        if hasattr(audio, "detach"):
            audio = audio.detach().cpu().numpy()
        else:
            audio = np.asarray(audio)

    if audio.ndim == 2:
        axis = 0 if audio.shape[0] <= audio.shape[1] else 1
        audio = np.mean(audio, axis=axis)
    elif audio.ndim > 2:
        audio = audio.mean(axis=tuple(range(audio.ndim - 1)))

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    if current_sample_rate != target_sample_rate:
        import librosa

        audio = librosa.resample(audio, orig_sr=current_sample_rate, target_sr=target_sample_rate).astype(np.float32)

    return apply_max_audio_seconds(
        audio,
        max_audio_seconds=max_audio_seconds,
        sample_rate=target_sample_rate,
        logger=logger,
    )


def apply_max_audio_seconds(
    audio: np.ndarray,
    *,
    max_audio_seconds: Optional[float],
    sample_rate: int = 16000,
    logger: Any = None,
) -> np.ndarray:
    """Explicitly truncate audio ONLY when `max_audio_seconds` is configured, logging a clear warning."""
    if max_audio_seconds is None:
        return audio
    limit_samples = max(1, int(round(float(max_audio_seconds) * sample_rate)))
    if len(audio) > limit_samples:
        if logger is not None:
            logger.warning(
                f"Explicitly truncating audio from {len(audio) / sample_rate:.2f}s "
                f"to max_audio_seconds={float(max_audio_seconds):.2f}s ({limit_samples} samples)."
            )
        return np.ascontiguousarray(audio[:limit_samples], dtype=np.float32)
    return audio


def check_video_has_audio(
    video_path: str,
    *,
    fallback_checker: Optional[Callable[[str], bool]] = None,
) -> bool:
    """Return True iff `video_path` has an audio stream; always closes underlying handles."""
    resolved = strip_file_scheme(video_path)
    if av is not None:
        container = None
        try:
            container = av.open(resolved)
            return any(stream.type == "audio" for stream in container.streams)
        except Exception:
            pass
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
    if fallback_checker is not None:
        return bool(fallback_checker(resolved))
    from moviepy import VideoFileClip

    with VideoFileClip(resolved) as clip:
        return clip.audio is not None


def probe_video_duration(video_path: str) -> Optional[float]:
    """Return video duration in seconds via PyAV metadata (or MoviePy fallback), or None."""
    resolved = strip_file_scheme(video_path)
    if av is not None:
        container = None
        try:
            container = av.open(resolved)
            stream = container.streams.video[0]
            if stream.frames and stream.average_rate and float(stream.average_rate) > 0:
                return float(stream.frames) / float(stream.average_rate)
            if stream.duration is not None and stream.time_base is not None:
                dur = float(stream.duration * stream.time_base)
                if dur > 0:
                    return dur
            if container.duration is not None and av.time_base:
                dur = float(container.duration) / float(av.time_base)
                if dur > 0:
                    return dur
        except Exception:
            pass
        finally:
            if container is not None:
                try:
                    container.close()
                except Exception:
                    pass
    try:
        from moviepy import VideoFileClip

        with VideoFileClip(resolved) as clip:
            if clip.duration and float(clip.duration) > 0:
                return float(clip.duration)
    except Exception:
        pass
    return None


def compute_sampled_fps(
    num_frames: int,
    duration_sec: Optional[float],
    *,
    frame_factor: int = 2,
    fallback_fps: Optional[float] = None,
) -> float:
    """Compute effective sampled FPS matching even-frame (`FRAME_FACTOR=2`) video padding."""
    if num_frames > 0 and duration_sec is not None and duration_sec > 0:
        padded_frames = (
            ((num_frames + frame_factor - 1) // frame_factor) * frame_factor
            if frame_factor > 1
            else num_frames
        )
        return float(padded_frames) / float(duration_sec)
    if fallback_fps is not None and math.isfinite(float(fallback_fps)) and float(fallback_fps) > 0:
        return float(fallback_fps)
    return 2.0


def prepare_custom_video_tensor(
    frames: np.ndarray,
    *,
    patch_size: int = 14,
    merge_size: int = 2,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
    total_pixels: Optional[int] = None,
    frame_factor: int = 2,
) -> Any:
    """Convert `(N, H, W, 3)` uint8 frames to a resized `(T, C, H', W')` tensor aligned to `patch_size*merge_size`.

    Bypasses `installed_qwen_omni_utils.fetch_video`'s frame-list path (which mispasses
    `image_factor` as `image_patch_size`, causing double-factor 56/64 alignment).
    """
    import torch
    import torch.nn.functional as F

    if frames.ndim != 4 or frames.shape[0] == 0:
        raise ValueError(f"Expected (N, H, W, 3) frames array, got shape {getattr(frames, 'shape', None)}")

    vid = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)  # (T, C, H, W)
    if frame_factor > 1 and (vid.shape[0] % frame_factor != 0):
        pad_n = frame_factor - (vid.shape[0] % frame_factor)
        vid = torch.cat([vid, vid[-1:].repeat(pad_n, 1, 1, 1)], dim=0)

    nframes, _, height, width = vid.shape
    factor = int(patch_size) * int(merge_size)
    eff_min_pixels = int(128 * factor * factor) if min_pixels is None else int(min_pixels)
    eff_max_cap = int(768 * factor * factor) if max_pixels is None else int(max_pixels)
    eff_total_pixels = int(128000 * factor * factor * 0.9) if total_pixels is None else int(total_pixels)
    eff_max_pixels = max(min(eff_max_cap, int(eff_total_pixels / nframes * frame_factor)), int(eff_min_pixels * 1.05))
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > eff_max_pixels:
        beta = math.sqrt((height * width) / eff_max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < eff_min_pixels:
        beta = math.sqrt(eff_min_pixels / (height * width))
        h_bar = math.ceil(height / factor * beta) * factor
        w_bar = math.ceil(width / factor * beta) * factor

    if (h_bar, w_bar) != (height, width):
        vid = F.interpolate(vid.float(), size=(h_bar, w_bar), mode="bicubic", align_corners=False, antialias=True)
        vid = vid.round().clamp(0.0, 255.0).to(torch.uint8)
    return vid


def extract_video_sources(messages: Sequence[dict[str, Any]]) -> list[Any]:
    """Collect all `type == 'video'` payloads from HF-format chat messages."""
    sources: list[Any] = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for ele in content:
            if isinstance(ele, dict) and ele.get("type") == "video":
                if "video" in ele:
                    sources.append(ele["video"])
                elif "video_url" in ele:
                    sources.append(ele["video_url"])
    return sources


def resolve_use_audio_in_video(
    setting: Optional[bool],
    video_sources: Sequence[Any],
    *,
    has_audio_fn: Callable[[str], bool],
    logger: Any = None,
) -> bool:
    """Resolve effective `use_audio_in_video` for a single sample/conversation.

    - No videos -> False (standalone audio never sets `use_audio_in_video=True`).
    - Explicit `True`/`False` -> respected.
    - `None` (auto) -> True iff every video source is a file path with an audio stream;
      mixed audio/silent videos fall back to False with a warning to avoid qwen_omni_utils assert.
    """
    if not video_sources:
        return False
    if setting is not None:
        return bool(setting)

    flags: list[bool] = []
    for src in video_sources:
        if isinstance(src, str):
            flags.append(bool(has_audio_fn(strip_file_scheme(src))))
        else:
            flags.append(False)
    if all(flags):
        return True
    if any(flags) and logger is not None:
        logger.warning(
            f"Mixed video audio tracks detected in a single request ({sum(flags)}/{len(flags)} videos have audio); "
            "disabling use_audio_in_video to satisfy qwen_omni_utils preconditions."
        )
    return False


def get_image_patch_size(processor: Any, default: int = 14) -> int:
    img_proc = getattr(processor, "image_processor", None)
    ps = getattr(img_proc, "patch_size", None)
    return int(ps) if ps is not None else int(default)


def _resolve_temporal_patch_size(processor: Any) -> int:
    for attr in ("video_processor", "image_processor"):
        sub = getattr(processor, attr, None)
        tps = getattr(sub, "temporal_patch_size", None)
        if tps is not None:
            return int(tps)
    return 2


def compute_dynamic_audio_max_length(max_audio_len: int, feature_extractor: Any) -> int:
    """Compute hop-aligned `max_length >= max_audio_len + n_fft//2` (and `>= n_fft`) for bit-exact STFT parity."""
    n_fft = int(getattr(feature_extractor, "n_fft", 400) or 400)
    hop = int(getattr(feature_extractor, "hop_length", 160) or 160)
    target = max(int(max_audio_len) + n_fft // 2, n_fft)
    return ((target + hop - 1) // hop) * hop


def audio_clips(audios):
    """Normalize a single waveform or batch without testing an array for truthiness."""
    if audios is None:
        return []
    if isinstance(audios, (list, tuple)):
        if audios and np.isscalar(audios[0]) and not isinstance(audios[0], str):
            return [np.asarray(audios)]
        return list(audios)
    if getattr(audios, "ndim", None) == 2:
        return list(audios)
    return [audios]


def _guard_and_cap_audios(
    audios: Any,
    processor: Any,
    *,
    is_qwen3: bool = False,
    max_audio_seconds: Optional[float] = None,
    logger: Any = None,
) -> Any:
    """Normalize audio shapes, enforce model-safe minimum waveform lengths, and align Qwen3 hop framing.

    - Empty list/tuple `[]` -> `None`.
    - 2D batched `np.ndarray` -> split into per-sample 1D waveforms.
    - Multi-channel individual waveform -> mono downmix (never `.reshape(-1)`).
    - Qwen2.5-Omni requires `>= max(n_fft//2 + 1, 2*hop_length + 1)` (321 samples -> >=3 Mel frames -> >=1 audio token
      without `AvgPool1d` zero-size crash).
    - Qwen3-Omni requires `>= hop-aligned(n_fft//2 + 1)` (320 samples) and trims longer waveforms to a `hop_length`
      multiple (matching `ms-swift` `_trim_omni_v3_audios`), ensuring batching never perturbs per-audio Mel frame counts.
    - Zero-length individual waveforms log a warning and pad to `min_len` silence to keep `<|AUDIO|>` counts consistent.
    """
    audios = audio_clips(audios)
    if not audios:
        return None

    fe = getattr(processor, "feature_extractor", None)
    sr = int(getattr(fe, "sampling_rate", 16000) or 16000)
    n_fft = int(getattr(fe, "n_fft", 400) or 400)
    hop = int(getattr(fe, "hop_length", 160) or 160)
    min_stft_len = n_fft // 2 + 1
    if is_qwen3:
        min_safe_len = ((max(min_stft_len, 2 * hop) + hop - 1) // hop) * hop
    else:
        min_safe_len = max(min_stft_len, 2 * hop + 1)

    def _fix_one(wav: Any) -> np.ndarray:
        if hasattr(wav, "detach"):
            arr = wav.detach().cpu().numpy()
        else:
            arr = np.asarray(wav)
        if arr.ndim == 2:
            axis = 0 if arr.shape[0] <= arr.shape[1] else 1
            arr = np.mean(arr, axis=axis)
        elif arr.ndim > 2:
            arr = arr.mean(axis=tuple(range(arr.ndim - 1)))
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        arr = apply_max_audio_seconds(arr, max_audio_seconds=max_audio_seconds, sample_rate=sr, logger=logger)
        if len(arr) == 0:
            if logger is not None:
                logger.warning(
                    f"Encountered empty (0-sample) audio waveform; padding to {min_safe_len} silent samples "
                    "to preserve audio placeholder alignment."
                )
            return np.zeros(min_safe_len, dtype=np.float32)
        if len(arr) < min_safe_len:
            arr = np.pad(arr, (0, min_safe_len - len(arr)), mode="constant", constant_values=0.0)
        elif is_qwen3:
            trimmed_len = (len(arr) // hop) * hop
            if trimmed_len >= min_safe_len and trimmed_len != len(arr):
                arr = arr[:trimmed_len]
        return arr

    return [_fix_one(a) for a in audios]


def build_omni_audio_kwargs(audios: Any, processor: Any, *, is_qwen25: Optional[bool] = None) -> dict[str, Any]:
    """Build a fresh call-site `audio_kwargs` dict with `truncation=False` and dynamic Qwen2.5 `max_length`."""
    audio_kwargs: dict[str, Any] = {"truncation": False}
    if audios is None:
        return audio_kwargs

    if is_qwen25 is None:
        cls_name = type(processor).__name__.lower()
        is_qwen25 = "qwen2_5" in cls_name or "qwen25" in cls_name

    if is_qwen25:
        if isinstance(audios, (list, tuple)):
            max_len = max((len(a) for a in audios if hasattr(a, "__len__")), default=0)
        else:
            max_len = len(audios) if hasattr(audios, "__len__") else 0
        if max_len > 0:
            fe = getattr(processor, "feature_extractor", None)
            audio_kwargs["max_length"] = compute_dynamic_audio_max_length(max_len, fe)
    return audio_kwargs


def extract_media(fn, messages, *, patch_size=None, **kwargs):
    """Select supported loader options before decoding. An internal TypeError is a real failure."""
    params = signature(fn).parameters
    variadic = any(p.kind == Parameter.VAR_KEYWORD for p in params.values())
    if patch_size is not None:
        if not variadic and "image_patch_size" not in params and patch_size != 14:
            raise ValueError("Qwen3 requires qwen-omni-utils with image_patch_size support")
        kwargs["image_patch_size"] = patch_size
    if not variadic:
        kwargs = {k: v for k, v in kwargs.items() if k in params}
    return fn(messages, **kwargs)


def normalize_video_fps_list(video_kwargs: Any) -> list[float]:
    """Extract finite positive sampled FPS values from `process_mm_info(..., return_video_kwargs=True)`."""
    if not isinstance(video_kwargs, dict):
        return []
    raw_fps = video_kwargs.get("fps")
    if raw_fps is None:
        return []
    if isinstance(raw_fps, (int, float)):
        val = float(raw_fps)
        return [val] if (math.isfinite(val) and val > 0) else []
    if isinstance(raw_fps, (list, tuple)):
        out: list[float] = []
        for v in raw_fps:
            if v is None:
                return []
            fv = float(v)
            if not math.isfinite(fv) or fv <= 0:
                return []
            out.append(fv)
        return out
    return []


def _compute_audio_token_lengths(processor: Any, feature_attention_mask: Any, *, is_qwen3: bool) -> Any:
    mel_lens = feature_attention_mask.sum(-1)
    if is_qwen3:
        leave = mel_lens % 100
        feat = (leave - 1) // 2 + 1
        return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_lens // 100) * 13
    input_lengths = (mel_lens - 1) // 2 + 1
    return (input_lengths - 2) // 2 + 1


def _call_heterogeneous_av_processor(
    processor: Any,
    *,
    text: Any,
    audios: Any,
    images: Any,
    videos: Any,
    fps_vals: list[float],
    audio_kwargs: dict[str, Any],
    do_resize: bool,
    return_tensors: str,
    padding: bool,
    is_qwen3: bool,
) -> Any:
    """Compose HF processor sub-components for heterogeneous multi-video `use_audio_in_video=True` calls.

    Guarantees `replace_multimodal_special_tokens` interleaves `<|VIDEO|>` / `<|AUDIO|>` using the
    exact per-video `video_second_per_grid` instead of a single scalar `fps`.
    """
    from transformers.feature_extraction_utils import BatchFeature

    fe = processor.feature_extractor
    if audios is not None:
        fe_kw = dict(audio_kwargs)
        fe_kw.setdefault("sampling_rate", int(getattr(fe, "sampling_rate", 16000) or 16000))
        fe_kw.setdefault("return_attention_mask", True)
        fe_kw["padding"] = True if is_qwen3 else "max_length"
        audio_inputs = fe(audios, return_tensors=return_tensors, **fe_kw)
        audio_inputs["feature_attention_mask"] = audio_inputs.pop("attention_mask")
        audio_lengths = iter(_compute_audio_token_lengths(processor, audio_inputs["feature_attention_mask"], is_qwen3=is_qwen3))
    else:
        audio_inputs = {}
        audio_lengths = iter([])

    if images is not None:
        images_inputs = processor.image_processor(images=images, do_resize=do_resize, return_tensors=return_tensors)
        image_grid_thw = iter(images_inputs["image_grid_thw"])
    else:
        images_inputs = {}
        image_grid_thw = iter([])

    if is_qwen3:
        try:
            from transformers.video_utils import make_batched_videos

            videos = make_batched_videos(videos)
        except Exception:
            pass
    videos_inputs = processor.video_processor(videos=videos, do_resize=do_resize, return_tensors=return_tensors)
    video_grid_thw = videos_inputs["video_grid_thw"]
    tps = _resolve_temporal_patch_size(processor)
    spg_list = [float(tps) / float(f) for f in fps_vals]
    videos_inputs["video_second_per_grid"] = spg_list

    text_list = [text] if not isinstance(text, list) else list(text)
    if is_qwen3:
        sec_per_chunk, pos_per_sec = 2.0, 13.0
        try:
            from transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe import Qwen3OmniMoeProcessorKwargs

            v_def = Qwen3OmniMoeProcessorKwargs._defaults.get("videos_kwargs", {})
            sec_per_chunk = float(v_def.get("seconds_per_chunk", 2.0))
            pos_per_sec = float(v_def.get("position_id_per_seconds", 13.0))
        except Exception:
            pass
    else:
        sec_per_chunk, pos_per_sec = 2.0, 25
        try:
            from transformers.models.qwen2_5_omni.processing_qwen2_5_omni import Qwen2_5OmniProcessorKwargs

            v_def = Qwen2_5OmniProcessorKwargs._defaults.get("videos_kwargs", {})
            sec_per_chunk = float(v_def.get("seconds_per_chunk", 2.0))
            pos_per_sec = int(v_def.get("position_id_per_seconds", 25))
        except Exception:
            pass

    expanded_text = processor.replace_multimodal_special_tokens(
        text_list,
        audio_lengths,
        image_grid_thw,
        iter(video_grid_thw),
        video_second_per_grid=iter(spg_list),
        use_audio_in_video=True,
        position_id_per_seconds=pos_per_sec,
        seconds_per_chunk=sec_per_chunk,
    )
    text_inputs = processor.tokenizer(
        expanded_text,
        padding=padding,
        padding_side="left",
        return_tensors=return_tensors,
    )
    batch = BatchFeature(
        data={**text_inputs, **images_inputs, **videos_inputs, **audio_inputs},
        tensor_type=return_tensors,
    )
    if "video_second_per_grid" in batch and hasattr(batch["video_second_per_grid"], "float"):
        batch["video_second_per_grid"] = batch["video_second_per_grid"].float()
    return batch


def _needs_grid_resize(media, processor):
    """Some official loaders return 28-aligned frames even for a 32-pixel model grid."""
    if media is None or processor is None:
        return False
    patch = getattr(processor, "patch_size", None)
    if not patch:
        return False
    factor = patch * getattr(processor, "merge_size", 2)
    for item in media:
        shape = getattr(item, "shape", ())
        if len(shape) >= 3:  # CHW / TCHW or HWC / THWC
            h, w = shape[-3:-1] if shape[-1] in (1, 3, 4) else shape[-2:]
        elif hasattr(item, "height") and hasattr(item, "width"):
            h, w = item.height, item.width
        else:
            continue
        if h % factor or w % factor:
            return True
    return False


def call_omni_processor(
    processor: Any,
    *,
    text: Any,
    audios: Any,
    images: Any,
    videos: Any,
    use_audio_in_video: bool,
    video_fps_list: Optional[Sequence[float]] = None,
    do_resize: bool = False,
    return_tensors: str = "pt",
    padding: bool = True,
    max_audio_seconds: Optional[float] = None,
    is_qwen3: Optional[bool] = None,
    return_audio_lengths: bool = False,
    logger: Any = None,
) -> Any:
    """Invoke Qwen2.5-Omni / Qwen3-Omni processor losslessly with real video FPS and FP32 time metadata."""
    if is_qwen3 is None:
        is_qwen3 = "qwen3" in type(processor).__name__.lower()

    do_resize = (
        do_resize
        or _needs_grid_resize(videos, getattr(processor, "video_processor", None))
        or _needs_grid_resize(images, getattr(processor, "image_processor", None))
    )
    audios = _guard_and_cap_audios(
        audios,
        processor,
        is_qwen3=is_qwen3,
        max_audio_seconds=max_audio_seconds,
        logger=logger,
    )
    # Qwen2.5 validation needs post-cap, post-guard lengths, never the raw waveform lengths.
    lengths = tuple(map(len, audios)) if return_audio_lengths and audios is not None else ()
    audio_kwargs = build_omni_audio_kwargs(audios, processor, is_qwen25=(not is_qwen3))
    raw_fps_seq = list(video_fps_list) if video_fps_list is not None else []
    fps_vals: list[float] = []
    if raw_fps_seq:
        valid_all = True
        for f in raw_fps_seq:
            if f is None or not math.isfinite(float(f)) or float(f) <= 0:
                valid_all = False
                break
            fps_vals.append(float(f))
        if not valid_all or (videos is not None and len(fps_vals) != len(videos)):
            if logger is not None:
                logger.warning(
                    f"video_fps_list={raw_fps_seq!r} does not match videos count "
                    f"({len(videos) if videos is not None else 0}) or contains invalid entries; "
                    "falling back to processor default fps."
                )
            fps_vals = []
    heterogeneous_fps = (
        videos is not None
        and len(fps_vals) > 1
        and (max(fps_vals) - min(fps_vals) > 1e-9)
        and len(fps_vals) == len(videos)
    )

    if heterogeneous_fps and use_audio_in_video and hasattr(processor, "replace_multimodal_special_tokens"):
        inputs = _call_heterogeneous_av_processor(
            processor,
            text=text,
            audios=audios,
            images=images,
            videos=videos,
            fps_vals=fps_vals,
            audio_kwargs=audio_kwargs,
            do_resize=do_resize,
            return_tensors=return_tensors,
            padding=padding,
            is_qwen3=is_qwen3,
        )

        return (inputs, lengths) if return_audio_lengths else inputs

    proc_kwargs: dict[str, Any] = {
        "text": text,
        "audio": audios,
        "images": images,
        "videos": videos,
        "return_tensors": return_tensors,
        "padding": padding,
        "padding_side": "left",
        "use_audio_in_video": use_audio_in_video,
        "audio_kwargs": audio_kwargs,
    }
    if images is not None and not do_resize:
        proc_kwargs["images_kwargs"] = {"do_resize": False}
    if videos is not None:
        v_kw: dict[str, Any] = {"use_audio_in_video": use_audio_in_video}
        if not do_resize:
            v_kw["do_resize"] = False
        if fps_vals:
            v_kw["fps"] = fps_vals[0]
        proc_kwargs.pop("use_audio_in_video", None)
        proc_kwargs["videos_kwargs"] = v_kw

    inputs = processor(**proc_kwargs)

    if heterogeneous_fps and not use_audio_in_video:
        tps = _resolve_temporal_patch_size(processor)
        per_video_spg = [float(tps) / float(f) for f in fps_vals]
        existing = inputs.get("video_second_per_grid") if hasattr(inputs, "get") else None
        if existing is not None and hasattr(existing, "new_tensor"):
            import torch

            inputs["video_second_per_grid"] = existing.new_tensor(per_video_spg, dtype=torch.float32)
        else:
            inputs["video_second_per_grid"] = per_video_spg

    if hasattr(inputs, "get") and inputs.get("video_second_per_grid") is not None:
        vspg = inputs["video_second_per_grid"]
        if return_tensors == "pt":
            import torch

            inputs["video_second_per_grid"] = torch.as_tensor(vspg, dtype=torch.float32).reshape(-1)

    return (inputs, lengths) if return_audio_lengths else inputs


def move_inputs_to_device(inputs: Any, device: Any, model_dtype: Any) -> Any:
    """Move processor outputs to `device`, casting only media features to `model_dtype` (keeping time scalars FP32)."""
    import torch

    for k in list(inputs.keys()):
        v = inputs[k]
        if not isinstance(v, torch.Tensor):
            continue
        if k in _FP32_PROTECTED_KEYS:
            inputs[k] = v.to(device=device, dtype=torch.float32)
        elif k in _FEATURE_DTYPE_KEYS and v.is_floating_point():
            inputs[k] = v.to(device=device, dtype=model_dtype)
        else:
            inputs[k] = v.to(device=device)
    return inputs


def get_max_position_embeddings(config: Any) -> Optional[int]:
    """Resolve LLM `max_position_embeddings` from an Omni/Thinker config object."""
    if config is None:
        return None
    thinker_cfg = getattr(config, "thinker_config", None)
    for cand in (
        getattr(thinker_cfg, "text_config", None) if thinker_cfg is not None else None,
        thinker_cfg,
        getattr(config, "text_config", None),
        config,
    ):
        if cand is None:
            continue
        val = getattr(cand, "max_position_embeddings", None)
        if isinstance(val, int) and val > 0:
            return val
    return None


class ContextLengthExceededError(ValueError):
    """Explicit strict evaluation must stop before generation and cache writes."""


def warn_if_long_context_or_eager(
    inputs: Any,
    config: Any,
    *,
    attn_implementation: Optional[str] = None,
    is_qwen3: bool = False,
    max_new_tokens: int = 0,
    context_policy: str = "warn",
    logger: Any = None,
) -> Optional[int]:
    """Check a single, unpadded request before batching or moving any tensors to CUDA."""
    if context_policy not in ("warn", "error"):
        raise ValueError("context_policy must be warn or error")
    ids = inputs.get("input_ids")
    mask = inputs.get("attention_mask")
    seq_len = int(mask.sum(-1).max().item()) if mask is not None else (int(ids.shape[-1]) if ids is not None else None)
    max_pos = get_max_position_embeddings(config)
    if seq_len is not None and max_pos is not None and seq_len + max_new_tokens > max_pos:
        message = f"Prompt ({seq_len}) plus generation ({max_new_tokens}) exceeds context ({max_pos})"
        if context_policy == "error":
            raise ContextLengthExceededError(message)
        if logger is not None:
            logger.warning(message + ". Uncompressed generation may extrapolate RoPE or OOM.")
    if logger is None:
        return seq_len

    fam = inputs.get("feature_attention_mask") if hasattr(inputs, "get") else None
    if fam is not None and attn_implementation != "flash_attention_2":
        max_mel = int(fam.sum(-1).max().item()) if hasattr(fam, "sum") else 0
        audio_sec = max_mel / 100.0
        thresh = 300.0 if is_qwen3 else 120.0
        if audio_sec > thresh:
            logger.warning(
                f"Long audio ({audio_sec:.1f}s) with attn_implementation={attn_implementation!r} (non-FA2); "
                "dense audio attention mask/scores risk OOM (and Qwen3 native eager lacks window mask). "
                "Prefer attn_implementation='flash_attention_2'."
            )
    return seq_len
