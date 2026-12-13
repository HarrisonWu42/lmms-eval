"""Scoped native audio/video runner for Video-MME without subtitles."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.tasks.omnispeed_videomme import utils

__all__ = ["video_has_audio", "OfficialVideoMME", "wrap_model_class", "main"]

# Qwen2.5-Omni Video-MME defaults from xxayt/SEATS@1e881a9 (full_tokens).
_SEATS_VIDEO_DEFAULTS = {
    "fps": 2.0,
    "max_frames": 768,
    "min_pixels": 128 * 28**2,
    "max_pixels": 144 * 28**2,
    "total_pixels": 24576 * 28**2,
}


@lru_cache(maxsize=4096)
def _probe_audio(path, size, mtime_ns):
    executable = shutil.which("ffprobe")
    if executable:
        try:
            result = subprocess.run(
                [executable, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", path],
                check=True, capture_output=True, text=True, timeout=30,
            )
            return bool(json.loads(result.stdout)["streams"])
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            eval_logger.warning("Video-MME ffprobe failed for {}: {}; trying PyAV", path, exc)
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Video-MME requires ffprobe or PyAV to verify video audio") from exc
    with av.open(path) as container:
        return bool(container.streams.audio)


def video_has_audio(path):
    """Probe once per unchanged file; PyAV fallback closes its container."""
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty Video-MME video: {path}")
    stat = path.stat()
    return _probe_audio(str(path), stat.st_size, stat.st_mtime_ns)


def _bool_arg(value):
    if value is None or str(value).strip().lower() in ("none", "auto"):
        return None
    if str(value).strip().lower() in ("true", "1", "yes"):
        return True
    if str(value).strip().lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean model argument: {value!r}")


class OfficialVideoMME:
    """Enforce native AV preprocessing while preserving failed questions."""

    is_simple = False
    _use_seats_video = False

    def __init__(self, *args, **kwargs):
        if int(kwargs.get("batch_size", 1)) != 1:
            raise ValueError("Omnispeed-VideoMME requires batch_size=1")
        audio_enabled = _bool_arg(kwargs.get("use_audio_in_video"))
        if audio_enabled is not None and not audio_enabled:
            raise ValueError("Omnispeed-VideoMME (w/ Audio, w/o Subtitles) requires use_audio_in_video=True")
        if _bool_arg(kwargs.pop("use_custom_video_loader", False)):
            raise ValueError("Omnispeed-VideoMME rejects use_custom_video_loader=True; use the native Qwen loader")
        if not shutil.which("ffprobe") and importlib.util.find_spec("av") is None:
            raise RuntimeError("Video-MME requires ffprobe or PyAV to verify video audio")
        kwargs["use_audio_in_video"] = True
        # Capture only caller-supplied budgets, never constructor/ChatMixin caps.
        video_kwargs = {key: kwargs[arg] for key, arg in (
            ("fps", "fps"), ("max_frames", "max_num_frames"),
            ("max_pixels", "max_pixels"), ("min_pixels", "min_pixels"),
            ("total_pixels", "total_pixels"),
        ) if kwargs.get(arg) is not None}
        super().__init__(*args, **kwargs)
        self.use_audio_in_video = True
        self.video_kwargs = {**_SEATS_VIDEO_DEFAULTS, **video_kwargs} if self._use_seats_video else video_kwargs
        self.image_kwargs = {key: value for key, value in video_kwargs.items() if key in ("max_pixels", "min_pixels")}

    def generate_until(self, requests):
        from lmms_eval.protocol import ChatMessages

        if any(request.task_name != utils.TASK_NAME for request in requests):
            raise ValueError(f"This runner accepts only {utils.TASK_NAME}")
        responses = []
        for request in tqdm(requests, disable=self.rank != 0, desc=utils.TASK_NAME):
            context, second, third, doc_id, task, split = request.args
            generation = second if isinstance(second, dict) else third
            doc_to_messages = None if isinstance(second, dict) else second
            if generation.get("do_sample", False) is not False or generation.get("temperature", 0) != 0 or generation.get("num_beams", 1) != 1:
                raise ValueError("Video-MME requires greedy generation (do_sample=False, temperature=0, num_beams=1)")
            try:
                doc = self.task_dict[task][split][doc_id]
                # The task builder never reads subtitles or allows prompt overrides.
                raw_messages = utils.doc_to_messages(doc) if doc_to_messages is None else doc_to_messages(doc)
                messages = ChatMessages(messages=raw_messages)
                images, videos, audios = messages.extract_media()
                if images or audios or len(videos) != 1:
                    raise RuntimeError("Video-MME requires exactly one native video with embedded audio")
                if not video_has_audio(videos[0]):
                    raise RuntimeError(f"Video-MME requires an audio track: {videos[0]}")
                self.use_audio_in_video = True
                response = super()._infer_one(messages, dict(generation))
            except Exception as exc:
                # KeyboardInterrupt/SystemExit inherit BaseException and propagate.
                eval_logger.error("Video-MME question {} failed (kept as invalid): {}", doc_id, exc)
                response = ""
            responses.append(response)
            self.cache_hook.add_partial("generate_until", (context, generation), response)
        return responses


def wrap_model_class(model_class, *, use_seats_video=False):
    return type(f"OfficialVideoMME{model_class.__name__}", (OfficialVideoMME, model_class), {"_use_seats_video": use_seats_video})


def main():
    from unittest.mock import patch

    from lmms_eval import models
    from lmms_eval.cli.dispatch import main as cli_main

    original_get_model = models.get_model

    def get_model(name, force_simple=False):
        if name in ("omnispeed", "omnispeed_vlm"):
            return original_get_model(name, force_simple)
        canonical = name.removesuffix("_chat")
        if canonical not in ("qwen2_5_omni", "qwen3_omni"):
            raise ValueError("Video-MME supports qwen2_5_omni / qwen3_omni (including _chat aliases) and omnispeed")
        return wrap_model_class(original_get_model(canonical, force_simple=False), use_seats_video=canonical == "qwen2_5_omni")

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
