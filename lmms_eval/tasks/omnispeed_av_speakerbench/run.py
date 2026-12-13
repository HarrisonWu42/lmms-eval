"""Task-local sampling and modality guards for AV-SpeakerBench."""

import os
from itertools import groupby

from lmms_eval.tasks.omnispeed_av_speakerbench import utils

__all__ = ["OfficialAVSpeakerBench", "wrap_model_class", "main"]


def _bool_arg(value):
    if value is None or str(value).strip().lower() in ("none", "auto"):
        return None
    if str(value).strip().lower() in ("true", "1", "yes"):
        return True
    if str(value).strip().lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Invalid use_audio_in_video: {value!r}")


def _check_frame_caps(settings):
    for key in ("max_frames", "max_num_frames"):
        value = settings.get(key)
        if value is not None and float(value) <= 16:
            raise ValueError(f"AV-SpeakerBench rejects {key} <= 16; use the paper's 1 fps protocol")


class OfficialAVSpeakerBench:
    """Guard the actual backend while preserving its inference and recipe."""

    def __init__(self, *args, **kwargs):
        audio = _bool_arg(kwargs.get("use_audio_in_video"))
        _check_frame_caps(kwargs)
        if "max_frames" in kwargs:
            max_frames = kwargs.pop("max_frames")
            kwargs.setdefault("max_num_frames", max_frames)
        if kwargs.get("fps") is None:
            kwargs["fps"] = 1.0
        super().__init__(*args, **kwargs)
        self._requested_audio = audio
        backend = getattr(self, "_inner", self)
        video_kwargs = dict(getattr(backend, "video_kwargs", {}) or {})
        _check_frame_caps(video_kwargs)
        _check_frame_caps({key: getattr(backend, key, None) for key in ("max_frames", "max_num_frames")})
        backend.fps = kwargs["fps"]
        video_kwargs["fps"] = kwargs["fps"]
        backend.video_kwargs = video_kwargs

    def generate_until(self, requests):
        requests = list(requests)
        tasks = {utils.TASK_NAME, utils.TASK_NAME + "-Audio", utils.TASK_NAME + "-Visual"}
        if any(request.task_name not in tasks for request in requests):
            raise ValueError("This runner accepts only Omnispeed-AV-SpeakerBench and its Audio/Visual tasks")
        if (self._requested_audio is False and os.environ.get("ALLOW_VISUAL_ONLY") != "1"
                and any(request.task_name == utils.TASK_NAME for request in requests)):
            raise ValueError("Omnispeed-AV-SpeakerBench requires use_audio_in_video=True; set ALLOW_VISUAL_ONLY=1 for an intentional ablation")
        backend = getattr(self, "_inner", self)
        original_audio = getattr(backend, "use_audio_in_video", None)
        responses = []
        try:
            for is_av, group in groupby(requests, key=lambda request: request.task_name == utils.TASK_NAME):
                backend.use_audio_in_video = is_av and self._requested_audio is not False
                responses.extend(super().generate_until(list(group)))
        finally:
            backend.use_audio_in_video = original_audio
        return responses


def wrap_model_class(model_class):
    return type(f"OfficialAVSpeakerBench{model_class.__name__}", (OfficialAVSpeakerBench, model_class), {})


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
            raise ValueError("AV-SpeakerBench supports qwen2_5_omni / qwen3_omni (including _chat aliases), omnispeed and omnispeed_vlm")
        return wrap_model_class(original_get_model(canonical, force_simple=False))

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
