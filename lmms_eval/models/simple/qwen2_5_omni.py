import json
import os
import shutil
import subprocess
from functools import lru_cache
from typing import List, Optional, Tuple, Union
from urllib.parse import unquote, urlparse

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
from lmms_eval.models.model_utils.media_encoder import encode_image_to_base64
from lmms_eval.models.model_utils.omni_batch import collate_omni_inputs, generate_omni_rows
from lmms_eval.models.model_utils.qwen25_audio import check_audio_budget, process_qwen25_row, qwen25_av_chunks

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; Please install it via `pip install qwen-omni-utils[decord]`")


_AUDIO_STREAM_CACHE: dict[tuple[str, Optional[int], Optional[int]], bool] = {}


def _has_audio_stream(video_path: str) -> bool:
    """Probe each file version once without retaining decoder handles."""
    video_path = os.fspath(video_path)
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


@lru_cache(maxsize=1)
def _log_separate_audio_override():
    eval_logger.info("Explicit audio input overrides use_audio_in_video=True to avoid ingesting the audio twice")


@lru_cache(maxsize=256)
def _log_silent_video_fallback(video_path):
    eval_logger.warning(
        "Video {} has no audio stream; falling back to use_audio_in_video=False to avoid qwen_omni_utils AssertionError",
        video_path,
    )


def _resolve_use_audio_in_video(hf_messages, use_audio_in_video: Optional[bool]) -> bool:
    """Prefer separate audio; embedded audio requires every local video to have it."""
    parts = [part for message in hf_messages for part in message.get("content", []) if isinstance(part, dict)]
    if any(part.get("type") == "audio" for part in parts):
        if use_audio_in_video is True:
            _log_separate_audio_override()
        return False
    if use_audio_in_video is False:
        return False
    video_parts = [part for part in parts if part.get("type") == "video"]
    has_probed_audio = False
    has_remote_video = False
    for part in video_parts:
        path = part.get("video", part.get("url"))
        if not isinstance(path, (str, os.PathLike)):
            if use_audio_in_video is True:
                eval_logger.warning("Decoded frame list has no embedded audio stream; falling back to use_audio_in_video=False")
            return False
        path = os.fspath(path)
        parsed = urlparse(path)
        if parsed.scheme == "file" and parsed.netloc in ("", "localhost"):
            path = unquote(parsed.path)
        elif parsed.scheme:
            has_remote_video = True
            continue  # Remote URLs cannot be probed locally.
        if not _has_audio_stream(path):
            _log_silent_video_fallback(path)
            return False
        has_probed_audio = True
    return has_probed_audio or (use_audio_in_video is True and has_remote_video)


def _extract_mm_info(process_mm_info_fn, conversation, use_audio_in_video):
    """Retain sampled video metadata, supporting older utilities."""
    try:
        result = process_mm_info_fn(conversation, use_audio_in_video=use_audio_in_video, return_video_kwargs=True)
    except TypeError:
        result = process_mm_info_fn(conversation, use_audio_in_video=use_audio_in_video)
    if len(result) == 4:
        audios, images, videos, video_kwargs = result
        return audios, images, videos, video_kwargs or {}
    audios, images, videos = result
    return audios, images, videos, {}


def _processor_video_fps(video_kwargs, videos, fallback_fps, *, scalar_only: bool):
    """Adapt sampled FPS to the processor's scalar or per-video contract."""
    if videos is None or len(videos) == 0:
        return None
    raw_fps = video_kwargs.get("fps", fallback_fps)
    if isinstance(raw_fps, (list, tuple)):
        if not raw_fps or not all(isinstance(value, (int, float)) and value > 0 for value in raw_fps):
            return None
        if scalar_only and len(set(raw_fps)) > 1:
            eval_logger.warning("This Omni processor accepts scalar FPS only; using the first of differing video FPS values: {}", raw_fps)
        if not scalar_only and len(raw_fps) == len(videos):
            return [float(value) for value in raw_fps]
        return float(raw_fps[0])
    return float(raw_fps) if isinstance(raw_fps, (int, float)) and raw_fps > 0 else None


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
        raise ValueError(f"Expected {input_ids.shape[0]} generated rows, got {cont.shape[0]}")
    generated_ids = []
    prefix_matches = []
    for in_ids, out_ids in zip(input_ids, cont):
        has_prefix = len(out_ids) >= len(in_ids) and torch.equal(out_ids[: len(in_ids)], in_ids)
        generated_ids.append(out_ids[len(in_ids) :] if has_prefix else out_ids)
        prefix_matches.append(has_prefix)
    decoded = processor.batch_decode(generated_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if len(decoded) != len(generated_ids):
        raise ValueError("Omni decoder returned the wrong number of rows")
    return [text.strip() if has_prefix else text.split("assistant\n")[-1].strip() for text, has_prefix in zip(decoded, prefix_matches)]


def _normalize_use_audio_in_video(value):
    if isinstance(value, bool) or value is None:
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
    raise ValueError(f"Invalid use_audio_in_video value: {value!r}")


def _media_kwargs(fps, max_num_frames, max_pixels, min_pixels, total_pixels=None):
    """Only caller-specified budgets override qwen_omni_utils defaults."""
    image_kwargs = {key: value for key, value in {"max_pixels": max_pixels, "min_pixels": min_pixels}.items() if value is not None}
    video_kwargs = {key: value for key, value in {"fps": fps, "max_frames": max_num_frames, "total_pixels": total_pixels, **image_kwargs}.items() if value is not None}
    return video_kwargs, image_kwargs


def _generation_kwargs(gen_kwargs):
    gen_kwargs = dict(gen_kwargs)
    raw_do_sample = gen_kwargs.get("do_sample")
    if raw_do_sample is not None:
        do_sample = bool(raw_do_sample)
    else:
        temperature = gen_kwargs.get("temperature")
        do_sample = bool(temperature is not None and temperature > 0)
    max_new_tokens = gen_kwargs.get("max_new_tokens", 4096)
    result = {
        "do_sample": do_sample,
        "thinker_do_sample": do_sample,
        "max_new_tokens": max_new_tokens,
        "thinker_max_new_tokens": max_new_tokens,
        "num_beams": gen_kwargs.get("num_beams", 1),
    }
    if do_sample:
        result.update({key: gen_kwargs[key] for key in ("temperature", "top_p", "top_k") if gen_kwargs.get(key) is not None})
    return result


def _prepare_inputs(inputs, device, dtype):
    """Move tensors while preserving integer token IDs, masks and grid metadata."""
    return {
        key: value.to(device=device, dtype=dtype) if key != "video_second_per_grid" and hasattr(value, "is_floating_point") and value.is_floating_point()
        else value.to(device=device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


class QwenOmniGeneration:
    """Shared text generation for both Qwen Omni adapters and both request APIs."""

    _qwen3_omni = False

    def _prepare_omni_row(self, messages, process_media):
        # Each conversation expands its own placeholders at its sampled FPS.
        embedded = _resolve_use_audio_in_video(messages, self.use_audio_in_video)
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        audios, images, videos, metadata = _extract_mm_info(process_media, messages, embedded)
        fps = _processor_video_fps(metadata, videos, self.video_kwargs.get("fps", self.fps), scalar_only=True)
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=embedded,
            **({"fps": fps} if fps is not None else {}),
        )
        return inputs, embedded

    def _generate_omni(self, rows, embedded, gen_kwargs):
        inputs = collate_omni_inputs(rows, self.tokenizer.pad_token_id)
        device = "cuda" if self.device_map == "auto" else self.model.device
        inputs = _prepare_inputs(inputs, device, self.model.dtype)
        kwargs = _generation_kwargs(gen_kwargs)
        if self._qwen3_omni:
            kwargs["thinker_eos_token_id"] = self.tokenizer.eos_token_id
        cont = self.model.generate(
            **inputs,
            return_audio=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=self.use_cache,
            use_audio_in_video=embedded,
            **kwargs,
        )
        return _decode_generated_text(self.processor, cont, inputs["input_ids"])

    def _omni_chunk(self, chunk, build_messages, process_media, gen_kwargs):
        # The Collator has already grouped requests by generation kwargs.
        rows = []
        for request in chunk:
            try:
                rows.append(self._prepare_omni_row(build_messages(request), process_media))
            except Exception as exc:
                eval_logger.error("Failed to prepare Omni request: {}", exc)
                rows.append(None)

        isolate_audio = False
        if self._qwen3_omni and len(rows) > 1:
            tower = getattr(getattr(self.model, "thinker", None), "audio_tower", None)
            backend = getattr(getattr(tower, "config", None), "_attn_implementation", None)
            isolate_audio = backend != "flash_attention_2"

        return generate_omni_rows(
            rows,
            lambda inputs, embedded: self._generate_omni(inputs, embedded, gen_kwargs),
            isolate_audio=isolate_audio,
        )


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
        attn_implementation: Optional[bool] = "eager",
        max_num_frames: Optional[int] = None,
        use_custom_video_loader: Optional[bool] = False,
        use_audio_in_video: Optional[bool] = None,
        fps: Optional[float] = None,
        max_image_size: Optional[int] = None,  # Only applicable if use_custom_video_loader is True
        system_prompt: str = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        total_pixels: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        self.use_custom_video_loader = use_custom_video_loader
        self.use_audio_in_video = _normalize_use_audio_in_video(use_audio_in_video)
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
        self.max_num_frames = max_num_frames if max_num_frames is not None else 768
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

    def resample_audio(self, audio: np.ndarray, current_sample_rate: int):
        """
        Resample the audio to the target sample rate.
        """
        if current_sample_rate != 16000:  # The sample rate for Qwen2.5-Omni is 16kHz
            if isinstance(audio, np.ndarray):
                audio = librosa.resample(audio, orig_sr=current_sample_rate, target_sr=16000).astype(np.float32)
        return audio

    def _check_if_video_has_audio(self, video_path):
        return _has_audio_stream(video_path)

    def _generate_omni(self, rows, embedded, gen_kwargs):
        if any(row.get("input_features") is not None for row in rows):
            # Reserve exactly the budget sent to the Thinker, including the
            # lmms alias and a caller leaving max_new_tokens unset.
            if gen_kwargs.get("max_new_tokens") is None:
                budget = gen_kwargs.get("max_gen_toks")
                gen_kwargs = dict(gen_kwargs, max_new_tokens=4096 if budget is None else budget)
            check_audio_budget(self.model, max(row["input_ids"].shape[-1] for row in rows), gen_kwargs["max_new_tokens"])
        with qwen25_av_chunks(self.model, embedded):
            return super()._generate_omni(rows, embedded, gen_kwargs)

    def _prepare_omni_row(self, messages, process_media):
        parts = [part for msg in messages if isinstance(msg["content"], list) for part in msg["content"]]
        clips = [part for part in parts if part["type"] == "audio"]
        video_parts = [part for part in parts if part["type"] == "video"]
        # In auto mode standalone audio takes priority. True requests both.
        embedded = False
        if video_parts and (self.use_audio_in_video or (self.use_audio_in_video is None and not clips)):
            tracks = [_resolve_use_audio_in_video([{"content": [part]}], self.use_audio_in_video) for part in video_parts]
            if any(tracks) and not all(tracks):
                raise ValueError("Mixed silent and voiced videos: supply separate audio or split this request")
            embedded = all(tracks)
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        if embedded:
            for i, part in enumerate(video_parts):
                start, end = part.get("video_start") or 0, part.get("video_end")
                if start < 0 or (end is not None and end <= start):
                    raise ValueError(f"Video {i}: invalid time interval [{start}, {end})")
        if embedded and any(part.get("video_end") is not None for part in video_parts):
            # The decoder includes the frame at end, whereas audio selects
            # [start, end). Do not shorten the audio by even one sample.
            from qwen_omni_utils import process_audio_info, process_vision_info

            audios = process_audio_info(messages, use_audio_in_video=True)
            vision = [dict(part) for part in parts if part["type"] in ("image", "video")]
            for part in vision:
                if part.get("video_end") is not None:
                    part["video_end"] = np.nextafter(float(part["video_end"]), -np.inf)
            images, videos, metadata = process_vision_info([{"content": vision}], return_video_kwargs=True)
        else:
            audios, images, videos, metadata = _extract_mm_info(process_media, messages, embedded)
        options = {}
        rates = metadata.get("fps")
        if video_parts and (embedded or clips or rates is not None):
            if (len(videos or []) != len(video_parts) or not isinstance(rates, (list, tuple))
                    or len(rates) != len(video_parts) or any(not np.isfinite(f) or f <= 0 for f in rates)):
                raise ValueError(f"Expected a valid sampled fps per video, got {rates}")
            # HF accepts only a scalar. Rebuild the grid intervals independently below.
            if len(set(rates)) == 1:
                options["fps"] = float(rates[0])
        elif videos and self.fps is not None:
            options["fps"] = self.fps
        sources = [part["type"] for part in parts if part["type"] == "audio" or (embedded and part["type"] == "video")]
        inputs = process_qwen25_row(
            self.processor, text, audios, images, videos, embedded, sources, rates,
            config=self.model.thinker.config if embedded else None, **options,
        )
        return inputs, embedded

    def _simple_messages(self, request):
        context, _, doc_to_visual, doc_id, task, split = request
        visuals = doc_to_visual(self.task_dict[task][split][doc_id])
        request_system_prompt = self.system_prompt
        if visuals and isinstance(visuals[0], dict):
            request_system_prompt = visuals[0].get("system_prompt", request_system_prompt)
        message = [{"role": "system", "content": [{"type": "text", "text": request_system_prompt}]}]
        content = []
        for visual in visuals:
            for item in visual if isinstance(visual, (list, tuple)) else [visual]:
                if isinstance(item, str) and item.lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")):
                    # Pre-decoding frames discards the original soundtrack.
                    if self.use_custom_video_loader and self.use_audio_in_video is False:
                        from lmms_eval.models.model_utils.load_video import read_video

                        frames = read_video(item, num_frm=self.max_num_frames, fps=self.fps)
                        encoded = [encode_image_to_base64(Image.fromarray(frame), image_format="JPEG", convert_rgb=True, quality=85) for frame in frames]
                        content.append({"type": "video", "video": [f"data:image/jpeg;base64,{image}" for image in encoded]})
                    else:
                        content.append({"type": "video", "video": item, **self.video_kwargs})
                elif isinstance(item, Image.Image):
                    content.append({"type": "image", "image": item, **self.image_kwargs})
                elif isinstance(item, dict):
                    audio = self.resample_audio(item["array"], item["sampling_rate"])
                    content.append({"type": "audio", "audio": audio})
                else:
                    raise ValueError(f"Unknown visual type: {type(item)}")
        message.append({"role": "user", "content": [*content, {"type": "text", "text": context}]})
        return message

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
