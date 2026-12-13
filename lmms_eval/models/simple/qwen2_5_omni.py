import json
import os
import shutil
import subprocess
from typing import List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.load_video import read_video
from lmms_eval.models.model_utils.omni_batch import OmniBatchError, collate_omni_inputs, generate_omni_rows
from lmms_eval.models.model_utils.qwen25_audio import process_qwen25_row, qwen25_av_chunks
from lmms_eval.models.model_utils.qwen_omni_preprocess import (
    ContextLengthExceededError,
    audio_clips,
    call_omni_processor,
    compute_sampled_fps,
    extract_media,
    get_image_patch_size,
    is_video_path,
    move_inputs_to_device,
    normalize_audio_waveform,
    normalize_optional_float,
    normalize_use_audio_in_video,
    normalize_video_fps_list,
    prepare_custom_video_tensor,
    probe_video_duration,
    resolve_use_audio_in_video,
    strip_file_scheme,
    warn_if_long_context_or_eager,
)

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; Please install it via `pip install qwen-omni-utils[decord]`")


_AUDIO_STREAM_CACHE: dict[tuple[str, Optional[int], Optional[int]], bool] = {}


def _has_audio_stream(video_path: str) -> bool:
    """Probe each file version once without retaining decoder handles."""
    video_path = strip_file_scheme(os.fspath(video_path))
    stat = os.stat(video_path) if os.path.isfile(video_path) else None
    cache_key = (video_path, stat.st_size if stat else None, stat.st_mtime_ns if stat else None)
    if cache_key in _AUDIO_STREAM_CACHE:
        return _AUDIO_STREAM_CACHE[cache_key]
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            result = subprocess.run(
                [ffprobe, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", video_path],
                capture_output=True, text=True, check=True, timeout=30,
            )
            has_audio = bool(json.loads(result.stdout)["streams"])
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError, KeyError) as exc:
            eval_logger.debug(f"ffprobe audio probe failed for {video_path}: {exc}; trying a decoder")
        else:
            _AUDIO_STREAM_CACHE[cache_key] = has_audio
            return has_audio

    try:
        import av
    except ImportError:
        from moviepy import VideoFileClip

        with VideoFileClip(video_path) as clip:
            has_audio = clip.audio is not None
    else:
        container = av.open(video_path)
        try:
            has_audio = len(container.streams.audio) > 0
        finally:
            container.close()
    _AUDIO_STREAM_CACHE[cache_key] = has_audio
    return has_audio


def _inclusive_video_end(path, end):
    """Map [start, end) to the last PTS before end, including torchvision fallback."""
    from fractions import Fraction
    from math import ceil

    # TorchCodec/decord include floor(end * FPS). Torchvision also includes
    # its end, but rounds UP to a stream tick, cancelling a float nextafter.
    if isinstance(path, str):
        local = path.removeprefix("file://")
        if os.path.isfile(local):
            try:
                import av

                with av.open(local) as container:
                    tick = container.streams.video[0].time_base
                if tick:
                    return (ceil(Fraction(str(end)) / tick) - 1) * tick
            except (ImportError, OSError, ValueError, IndexError) as exc:
                eval_logger.warning(f"Cannot probe video time base for {local}: {exc}. Using a float end bound.")
    return np.nextafter(float(end), -np.inf)


def _decode_generated_text(processor, cont, input_ids):
    """Decode new tokens when the prompt prefix matches, preserving assistant text."""
    if isinstance(cont, tuple):
        cont = cont[0]
    if hasattr(cont, "sequences"):
        cont = cont.sequences
    if cont.ndim == 1:
        cont = cont.unsqueeze(0)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if cont.shape[0] != input_ids.shape[0]:
        raise OmniBatchError(f"Expected {input_ids.shape[0]} generated rows, got {cont.shape[0]}")
    generated_ids = []
    prefix_matches = []
    for in_ids, out_ids in zip(input_ids, cont):
        has_prefix = len(out_ids) >= len(in_ids) and torch.equal(out_ids[: len(in_ids)], in_ids.to(out_ids.device))
        generated_ids.append(out_ids[len(in_ids) :] if has_prefix else out_ids)
        prefix_matches.append(has_prefix)
    decoded = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if len(decoded) != len(generated_ids):
        raise OmniBatchError("Omni decoder returned the wrong number of rows")
    return [text.strip() if has_prefix else text.split("assistant\n")[-1].strip() for text, has_prefix in zip(decoded, prefix_matches)]


def _media_kwargs(fps, max_num_frames, max_pixels, min_pixels, total_pixels=None):
    """Only caller-specified budgets override qwen_omni_utils defaults."""
    image_kwargs = {key: value for key, value in {"max_pixels": max_pixels, "min_pixels": min_pixels}.items() if value is not None}
    video_kwargs = {key: value for key, value in {"fps": fps, "max_frames": max_num_frames, "total_pixels": total_pixels, **image_kwargs}.items() if value is not None}
    return video_kwargs, image_kwargs


def _generation_kwargs(gen_kwargs):
    """Use the same generation limit for the Thinker and per-request context checks."""
    limit = next((gen_kwargs[k] for k in ("thinker_max_new_tokens", "max_new_tokens", "max_gen_toks")
                  if gen_kwargs.get(k) is not None), 4096)

    def effective(name, default=None):
        return next((gen_kwargs[key] for key in ("thinker_" + name, name) if gen_kwargs.get(key) is not None), default)

    # Reject invalid shared options once, before decoding media or retrying any rows.
    beams = effective("num_beams", 1)
    if limit <= 0 or beams <= 0:
        raise ValueError("Omni max_new_tokens and num_beams must be positive")
    if effective("num_return_sequences", 1) != 1:
        raise ValueError("Omni evaluation requires one answer per request")
    temperature = effective("temperature")
    sampling = effective("do_sample")
    do_sample = bool(sampling) if sampling is not None else bool(temperature and temperature > 0)
    result = {
        "max_new_tokens": limit, "thinker_max_new_tokens": limit,
        "do_sample": do_sample, "thinker_do_sample": do_sample,
        "num_beams": beams,
    }
    if do_sample:
        for key in ("temperature", "top_p", "top_k"):
            if effective(key) is not None:
                result[key] = effective(key)
    for key, value in gen_kwargs.items():
        if not do_sample and key in ("thinker_temperature", "thinker_top_p", "thinker_top_k"):
            continue
        if key.startswith("thinker_") and value is not None:
            result[key] = value
    return result


class QwenOmniGeneration:
    """Shared per-request preprocessing and bounded generation for Simple and Chat."""

    _fatal_inference_errors = (ContextLengthExceededError,)
    _qwen3_omni = False
    _allow_silent_video = False
    context_policy = "warn"
    max_audio_seconds = None
    use_custom_video_loader = False

    def _check_if_video_has_audio(self, path):
        return _has_audio_stream(path)

    def resample_audio(self, audio, current_sample_rate):
        return normalize_audio_waveform(audio, int(current_sample_rate), logger=eval_logger)

    def _decode_audio(self, audio_obj) -> dict:
        """Decode an AudioDecoder object or audio dict to a standard dict format."""
        if isinstance(audio_obj, dict) and "array" in audio_obj and "sampling_rate" in audio_obj:
            return audio_obj

        type_name = type(audio_obj).__name__
        if type_name != "AudioDecoder":
            raise ValueError(f"Unknown audio type: {type(audio_obj)}")

        try:
            return self._decode_audio_decoder(audio_obj)
        except Exception as e:
            raise ValueError(f"Failed to decode AudioDecoder object: {e}") from e

    def _decode_audio_decoder(self, audio_obj) -> dict:
        """Extract audio array and sampling rate from AudioDecoder object."""
        if hasattr(audio_obj, "get_all_samples"):
            decoded_audio = audio_obj.get_all_samples()
            audio_array = self._extract_audio_array(decoded_audio)
            sampling_rate = self._extract_sampling_rate(decoded_audio, audio_obj)
            return {"array": audio_array, "sampling_rate": sampling_rate}

        if hasattr(audio_obj, "decode"):
            decoded_audio = audio_obj.decode()
            if isinstance(decoded_audio, dict):
                return decoded_audio
            if hasattr(decoded_audio, "array") and hasattr(decoded_audio, "sampling_rate"):
                return {
                    "array": decoded_audio.array,
                    "sampling_rate": decoded_audio.sampling_rate,
                }

        if hasattr(audio_obj, "__call__"):
            decoded_audio = audio_obj()
            if isinstance(decoded_audio, dict):
                return decoded_audio
            if hasattr(decoded_audio, "array") and hasattr(decoded_audio, "sampling_rate"):
                return {
                    "array": decoded_audio.array,
                    "sampling_rate": decoded_audio.sampling_rate,
                }

        if hasattr(audio_obj, "array") and hasattr(audio_obj, "sampling_rate"):
            return {"array": audio_obj.array, "sampling_rate": audio_obj.sampling_rate}

        raise ValueError("Could not decode AudioDecoder object")

    def _extract_audio_array(self, decoded_audio):
        """Extract audio array from decoded audio object."""
        if hasattr(decoded_audio, "samples"):
            audio_array = decoded_audio.samples
        elif hasattr(decoded_audio, "array"):
            audio_array = decoded_audio.array
        elif hasattr(decoded_audio, "data"):
            audio_array = decoded_audio.data
        else:
            audio_array = decoded_audio

        # Convert tensor to numpy if needed
        if hasattr(audio_array, "cpu") and hasattr(audio_array, "numpy"):
            return audio_array.cpu().numpy()
        if hasattr(audio_array, "detach"):
            return audio_array.detach().cpu().numpy()
        if type(audio_array).__name__ == "Tensor":
            try:
                return audio_array.cpu().numpy()
            except Exception:
                return np.array(audio_array)
        return audio_array

    def _extract_sampling_rate(self, decoded_audio, audio_obj) -> int:
        """Extract sampling rate from decoded audio or audio object."""
        if hasattr(decoded_audio, "sample_rate"):
            return decoded_audio.sample_rate
        if hasattr(decoded_audio, "sampling_rate"):
            return decoded_audio.sampling_rate
        if hasattr(audio_obj, "metadata") and audio_obj.metadata:
            if hasattr(audio_obj.metadata, "sample_rate"):
                return audio_obj.metadata.sample_rate
            if isinstance(audio_obj.metadata, dict) and "sample_rate" in audio_obj.metadata:
                return audio_obj.metadata["sample_rate"]
        if hasattr(audio_obj, "_desired_sample_rate") and audio_obj._desired_sample_rate:
            return audio_obj._desired_sample_rate
        return 16000  # default

    def _normalize_doc_visuals(self, raw_visuals) -> list:
        if raw_visuals is None:
            return []
        if isinstance(raw_visuals, (list, tuple)):
            items = []
            for v in raw_visuals:
                if v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    items.extend(x for x in v if x is not None)
                else:
                    items.append(v)
            return items
        return [raw_visuals]

    def _simple_messages(self, request):
        context, _, doc_to_visual, doc_id, task, split = request
        items = self._normalize_doc_visuals(doc_to_visual(self.task_dict[task][split][doc_id]))
        system = self.system_prompt
        if items and isinstance(items[0], dict):
            system = items[0].get("system_prompt", system)
        content = []
        for item in items:
            if is_video_path(item) or (isinstance(item, dict) and any(k in item for k in ("video", "video_start", "video_end"))):
                content.append({"type": "video", "video": item, **self.video_kwargs})
            elif isinstance(item, str):
                content.append({"type": "audio", "audio": item})
            elif isinstance(item, Image.Image):
                content.append({"type": "image", "image": item, **self.image_kwargs})
            elif isinstance(item, dict) or type(item).__name__ == "AudioDecoder":
                content.append({"type": "audio", "audio": item})
            else:
                raise ValueError(f"Unknown visual type: {type(item)}")
        content.append({"type": "text", "text": context})
        return [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": content}]

    def _custom_media(self, parts, process_media, embedded, patch_size):
        """Sample video once. Read embedded audio from the original file in message order."""
        audios, videos, rates = [], [], []
        images = [p for p in parts if p["type"] == "image"]
        if images:
            _, images, *_ = extract_media(process_media, [{"role": "user", "content": images}], patch_size=patch_size,
                                        use_audio_in_video=False, return_video_kwargs=True)
        for part in parts:
            if part["type"] == "audio":
                audio = part["audio"]
                if isinstance(audio, str):
                    from qwen_omni_utils import process_audio_info

                    audio = process_audio_info([{"role": "user", "content": [part]}], use_audio_in_video=False)[0]
                audios.append(audio)
            if part["type"] != "video":
                continue
            path = strip_file_scheme(part["video"])
            cap = int(part.get("max_frames") or self.max_num_frames or (128 if self._qwen3_omni else 768))
            frames = read_video(path, num_frm=max(2, cap // 2 * 2), fps=part.get("fps"))
            duration = probe_video_duration(path)
            if not duration:
                eval_logger.warning("Could not determine duration for {}, using fallback FPS", path)
            rates.append(compute_sampled_fps(len(frames), duration, fallback_fps=part.get("fps")))
            budgets = {k: part[k] for k in ("min_pixels", "max_pixels", "total_pixels") if k in part}
            videos.append(prepare_custom_video_tensor(frames, patch_size=patch_size, **budgets))
            if embedded:
                wave, _ = librosa.load(path, sr=16000)
                audios.append(wave)
        return audios or None, images or None, videos, rates

    def _prepare_omni_row(self, messages, process_media):
        parts = [p for msg in messages if isinstance(msg["content"], list) for p in msg["content"]]
        # doc_to_visual may wrap a sliced video as the Chat content URL.
        for part in parts:
            if part["type"] == "video" and isinstance(part["video"], dict):
                clip = part["video"]
                path = clip.get("video") or clip.get("url") or clip.get("path")
                if not path:
                    raise ValueError("Video clip missing path")
                keys = ("video_start", "video_end", "fps", "min_frames", "max_frames", "min_pixels", "max_pixels", "total_pixels")
                part.update({k: clip[k] for k in keys if clip.get(k) is not None})
                part["video"] = path
        clips = [p for p in parts if p["type"] == "audio"]
        for part in clips:
            value = part["audio"]
            if isinstance(value, dict) or type(value).__name__ == "AudioDecoder":
                audio = self._decode_audio(value)
                part["audio"] = self.resample_audio(audio["array"], audio["sampling_rate"])

        video_parts = [p for p in parts if p["type"] == "video"]
        sources = [p["video"] for p in video_parts]
        setting = self.use_audio_in_video
        if setting is None and clips:
            setting = False
        elif setting is True and self._allow_silent_video:
            setting = None
        embedded = resolve_use_audio_in_video(
            setting, sources, has_audio_fn=self._check_if_video_has_audio, logger=eval_logger,
        )
        if self._allow_silent_video and self.use_audio_in_video and sources and not embedded:
            eval_logger.warning("Silent video in request, disabling embedded audio for this request only")
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        patch_size = get_image_patch_size(self.processor, default=16 if self._qwen3_omni else 14)
        for part in video_parts:
            start = float(part.get("video_start") or 0)
            end = part.get("video_end")
            if not np.isfinite(start) or start < 0 or (end is not None and (not np.isfinite(end) or end <= start)):
                raise ValueError(f"Invalid video interval [{start}, {end})")
        custom = self.use_custom_video_loader and not any(
            "video_start" in p or "video_end" in p for p in video_parts
        )
        if video_parts and custom:
            audios, images, videos, rates = self._custom_media(parts, process_media, embedded, patch_size)
        else:
            if any(p.get("video_end") is not None for p in video_parts):
                # qwen-omni-utils 0.0.9 includes end_frame on TorchCodec and decord.
                # Keep the original [start, end) interval for all audio sources.
                from qwen_omni_utils import process_audio_info, process_vision_info

                audios = process_audio_info(messages, use_audio_in_video=embedded)
                vision = [dict(p) for p in parts if p["type"] in ("image", "video")]
                for part in vision:
                    if part.get("video_end") is not None:
                        part["video_end"] = _inclusive_video_end(part["video"], part["video_end"])
                images, videos, *metadata = extract_media(
                    process_vision_info, [{"role": "user", "content": vision}], patch_size=patch_size, return_video_kwargs=True,
                )
            else:
                audios, images, videos, *metadata = extract_media(
                    process_media, messages, patch_size=patch_size, use_audio_in_video=embedded, return_video_kwargs=True,
                )
            rates = normalize_video_fps_list(metadata[0] if metadata else {})
            if len(videos or []) != len(video_parts):
                raise ValueError("Decoded video count differs from the request")
            if video_parts and len(rates) != len(video_parts):
                if embedded or (metadata and metadata[0] and "fps" in metadata[0]):
                    raise ValueError(f"Expected a valid sampled fps per video, got {rates}")
                eval_logger.warning("Missing sampled FPS, using explicit FPS or processor defaults")
                rates = [p.get("fps") for p in video_parts] if all(p.get("fps") for p in video_parts) else []
        audio_sources = [p["type"] for p in parts if p["type"] == "audio" or (embedded and p["type"] == "video")]
        audios = audio_clips(audios) or None
        if len(audios or []) != len(audio_sources):
            raise ValueError(f"Expected {len(audio_sources)} audio clips, got {len(audios or [])}")
        if self._qwen3_omni:
            if len(audio_sources) > 1 and self._audio_backend() != "flash_attention_2":
                eval_logger.warning("Qwen3 non-FA2 may mix audio across clips in one conversation")
            inputs = call_omni_processor(
                self.processor, text=text, audios=audios, images=images, videos=videos,
                use_audio_in_video=embedded, video_fps_list=rates, max_audio_seconds=self.max_audio_seconds,
                is_qwen3=True, logger=eval_logger,
            )
        else:
            inputs = process_qwen25_row(
                self.processor, text, audios, images, videos, embedded, audio_sources, rates,
                config=getattr(getattr(self.model, "thinker", None), "config", None), max_audio_seconds=self.max_audio_seconds,
            )
        return inputs, embedded

    def _audio_backend(self):
        tower = getattr(getattr(self.model, "thinker", self.model), "audio_tower", None)
        return getattr(getattr(tower, "config", None), "_attn_implementation", None)

    def _check_omni_context(self, row, limit):
        thinker = getattr(self.model, "thinker", self.model)
        warn_if_long_context_or_eager(
            row, getattr(thinker, "config", getattr(self, "_config", None)),
            attn_implementation=self._audio_backend(), is_qwen3=self._qwen3_omni,
            max_new_tokens=limit, logger=eval_logger, context_policy=self.context_policy,
        )

    def _generate_omni(self, rows, embedded, gen_kwargs, *, checked=False):
        kwargs = _generation_kwargs(gen_kwargs)
        if self._qwen3_omni:
            kwargs.setdefault("thinker_eos_token_id", self.tokenizer.eos_token_id)
        if not checked:
            for row in rows:
                self._check_omni_context(row, kwargs["thinker_max_new_tokens"])
        try:
            inputs = collate_omni_inputs(rows, self.tokenizer.pad_token_id)
        except torch.OutOfMemoryError:
            raise
        except RuntimeError as exc:
            raise OmniBatchError(f"Incompatible Omni tensor shapes: {exc}") from exc
        device = "cuda" if self.device_map == "auto" else self.model.device
        inputs = move_inputs_to_device(inputs, device, self.model.dtype)
        with qwen25_av_chunks(self.model, embedded and not self._qwen3_omni):
            cont = self.model.generate(
                **inputs, return_audio=False, eos_token_id=self.tokenizer.eos_token_id,
                pad_token_id=self.tokenizer.pad_token_id, use_cache=self.use_cache, use_audio_in_video=embedded, **kwargs,
            )
        return _decode_generated_text(self.processor, cont, inputs["input_ids"])

    def _omni_chunk(self, chunk, build_messages, process_media, gen_kwargs):
        # The Collator has already grouped requests by generation kwargs.
        limit = _generation_kwargs(gen_kwargs)["thinker_max_new_tokens"]
        rows = []
        for request in chunk:
            # Let the task handle configuration and dataset errors from its callback.
            messages = build_messages(request)
            try:
                row = self._prepare_omni_row(messages, process_media)
            except Exception as exc:
                eval_logger.error("Failed to prepare Omni request: {}", exc)
                rows.append(None)
                continue
            self._check_omni_context(row[0], limit)
            rows.append(row)

        answers = generate_omni_rows(
            rows,
            lambda inputs, embedded: self._generate_omni(inputs, embedded, gen_kwargs, checked=True),
            isolate_audio=self._qwen3_omni and self._audio_backend() != "flash_attention_2",
            separate_visuals=self._qwen3_omni,
        )
        # ChatMixin retries None. A failed media decode is already a final failure.
        return ["" if row is None else answer for row, answer in zip(rows, answers, strict=True)]


@register_model("qwen2_5_omni")
class Qwen2_5_Omni(QwenOmniGeneration, lmms):
    """
    Qwen2.5-Omni-7B
    "https://huggingface.co/Qwen/Qwen2.5-Omni-7B"

    For better performance, please visit the Qwen-Omni repo to get the latest system prompt based on your running tasks.
    https://github.com/QwenLM/Qwen2.5-Omni/tree/main/cookbooks
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-Omni-7B",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache=True,
        attn_implementation: Optional[str] = "eager",
        max_num_frames: Optional[int] = None,
        use_custom_video_loader: Optional[bool] = False,
        use_audio_in_video: Optional[bool] = None,
        fps: Optional[float] = None,
        max_image_size: Optional[int] = None,  # Only applicable if use_custom_video_loader is True
        system_prompt: str = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        total_pixels: Optional[int] = None,
        max_audio_seconds: Optional[float] = None,
        context_policy: str = "warn",
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        self.use_custom_video_loader = use_custom_video_loader
        if context_policy not in ("warn", "error"):
            raise ValueError("context_policy must be warn or error")
        self.context_policy = context_policy
        self.attn_implementation = attn_implementation
        self.max_audio_seconds = normalize_optional_float(max_audio_seconds, name="max_audio_seconds")
        fps = normalize_optional_float(fps, name="fps")
        self.use_audio_in_video = normalize_use_audio_in_video(use_audio_in_video)
        self.video_kwargs, self.image_kwargs = _media_kwargs(fps, max_num_frames, max_pixels, min_pixels, total_pixels)
        self.fps = fps
        self.max_image_size = max_image_size
        if self.max_image_size and not self.use_custom_video_loader:
            raise ValueError("max_image_size is only applicable if use_custom_video_loader is True")

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(device)
            self.device_map = device_map

        from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

        Qwen2_5OmniForConditionalGeneration._tp_plan = [] if Qwen2_5OmniForConditionalGeneration._tp_plan is None else Qwen2_5OmniForConditionalGeneration._tp_plan
        self._model = Qwen2_5OmniForConditionalGeneration.from_pretrained(pretrained, torch_dtype="auto", device_map=self.device_map, attn_implementation=attn_implementation).eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(pretrained)
        self.max_num_frames = max_num_frames
        self._tokenizer = self.processor.tokenizer

        self._config = self.model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self._model.disable_talker()
        self.system_prompt = system_prompt

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for Qwen2.5_Omni")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            # the negative sign on len(toks) sorts descending - this has a few advantages:
            # - time estimates will always be over not underestimates, which is more useful for planning
            # - to know the size of a batch when going through the list, you know the first one is always the batch
            #   padded context length. this is useful to simplify the batching logic and more importantly to make
            #   automatic adaptive batches much much easier to implement
            # - any OOMs will happen right away rather than near the end
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        # we group requests by their generation_kwargs,
        # so that we don't try to execute e.g. greedy sampling and temp=0.8 sampling
        # in the same batch.
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        for chunk in chunks:
            answers = self._omni_chunk(chunk, self._simple_messages, process_mm_info, chunk[0][1])
            for request, answer in zip(chunk, answers, strict=True):
                context, gen_kwargs = request[:2]
                if answer is None:
                    answer = ""
                res.append(answer)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), answer)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
