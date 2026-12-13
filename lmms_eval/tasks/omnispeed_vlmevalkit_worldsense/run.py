"""Scoped WorldSense AV runner, with optional VLMEvalKit frames/audio mode."""

from __future__ import annotations

import importlib.util
import shutil

from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import utils

__all__ = ["OfficialWorldSense", "wrap_model_class", "main"]


def _bool_arg(value):
    if value is None or str(value).strip().lower() in ("none", "auto"):
        return None
    if str(value).strip().lower() in ("true", "1", "yes"):
        return True
    if str(value).strip().lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid boolean model argument: {value!r}")


class OfficialWorldSense:
    """Preserve native TMRoPE audio/video and explicit frames/audio alternatives."""

    is_simple = False

    def __init__(self, *args, media_mode=None, frame_num=None, **kwargs):
        if int(kwargs.get("batch_size", 1)) != 1:
            raise ValueError("WorldSense requires batch_size=1")
        if media_mode not in (None, "video", "frames_audio"):
            raise ValueError(f"Invalid WorldSense media_mode: {media_mode!r}")
        audio_enabled = _bool_arg(kwargs.get("use_audio_in_video"))
        if audio_enabled is not None and not audio_enabled and media_mode != "frames_audio":
            raise ValueError("WorldSense requires use_audio_in_video=True unless media_mode=frames_audio")
        if _bool_arg(kwargs.pop("use_custom_video_loader", False)):
            raise ValueError("WorldSense rejects use_custom_video_loader=True; use the native Qwen loader")
        if frame_num is not None:
            utils.sample_frame_indices(1, frame_num)
        # Both media modes verify an audio stream before decoding any samples.
        if not shutil.which("ffprobe") and importlib.util.find_spec("av") is None:
            raise RuntimeError("WorldSense requires ffprobe or PyAV to verify video audio")
        self.media_mode = media_mode
        self.frame_num = frame_num
        kwargs["use_audio_in_video"] = media_mode != "frames_audio"
        video_kwargs = {key: kwargs[arg] for key, arg in (
            ("fps", "fps"), ("max_frames", "max_num_frames"),
            ("max_pixels", "max_pixels"), ("min_pixels", "min_pixels"),
        ) if kwargs.get(arg) is not None}
        super().__init__(*args, **kwargs)
        self.use_audio_in_video = media_mode != "frames_audio"
        self.video_kwargs = video_kwargs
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
                raise ValueError("WorldSense requires greedy generation (do_sample=False, temperature=0, num_beams=1)")
            try:
                doc = self.task_dict[task][split][doc_id]
                if doc_to_messages is None or self.media_mode is not None or self.frame_num is not None:
                    raw_messages = utils.worldsense_doc_to_messages(doc, {
                        "media_mode": self.media_mode or "video", "frame_num": self.frame_num or 32,
                    })
                else:
                    raw_messages = doc_to_messages(doc)
                messages = ChatMessages(messages=raw_messages)
                images, videos, audios = messages.extract_media()
                if len(videos) == 1 and not images and not audios:
                    if not utils.video_has_audio(videos[0]):
                        raise RuntimeError(f"WorldSense requires an audio track: {videos[0]}")
                    self.use_audio_in_video = True
                elif images and len(audios) == 1 and not videos:
                    self.use_audio_in_video = False  # Explicit audio is already present.
                else:
                    raise RuntimeError("WorldSense requires a native AV video or frames plus explicit audio")
                response = super()._infer_one(messages, dict(generation))
            except Exception as exc:
                eval_logger.error("WorldSense question {} failed (kept as invalid): {}", doc_id, exc)
                response = ""
            responses.append(response)
            self.cache_hook.add_partial("generate_until", (context, generation), response)
        return responses


def wrap_model_class(model_class):
    return type(f"OfficialWorldSense{model_class.__name__}", (OfficialWorldSense, model_class), {})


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
            raise ValueError("WorldSense supports qwen2_5_omni / qwen3_omni (including _chat aliases) and omnispeed")
        return wrap_model_class(original_get_model(canonical, force_simple=False))

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
