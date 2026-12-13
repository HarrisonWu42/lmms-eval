"""Scoped AVUT runner with SEATS video defaults on Qwen2.5-Omni AV-Human.

Usage: python -m lmms_eval.tasks.omnispeed_avutbench.run --model ...
       --tasks Omnispeed-AVUTBench ...
"""

import os
from collections.abc import Mapping
from itertools import groupby

from loguru import logger as eval_logger

__all__ = ["TASK_NAMES", "OfficialFailurePolicy", "wrap_model_class", "main"]

TASK_NAMES = frozenset({"Omnispeed-AVUTBench", "Omnispeed-AVUTBench-Gemini"})

# Qwen2.5-Omni AV-Human defaults from xxayt/SEATS@1e881a9 (full_tokens).
_SEATS_VIDEO_DEFAULTS = {
    "fps": 2.0,
    "max_frames": 128,
    "min_pixels": 128 * 28**2,
    "max_pixels": 144 * 28**2,
    "total_pixels": 24576 * 28**2,
}


class OfficialFailurePolicy:
    """Keep batched execution and retain every failed question in the denominator."""

    _use_seats_video = False
    # Released Gemini clips may have no track. Probe before enabling AV for each request.
    _allow_silent_video = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        backend = self
        # OmniSpeed uses _inner for actual inference; never shadow its audio flag.
        while vars(backend).get("_inner") is not None:
            backend = vars(backend)["_inner"]
        if hasattr(backend, "use_audio_in_video"):
            if backend.use_audio_in_video is None:
                backend.use_audio_in_video = True
            if not backend.use_audio_in_video:
                if os.environ.get("ALLOW_VISUAL_ONLY") != "1":
                    raise ValueError(
                        "Omnispeed-AVUTBench requires use_audio_in_video=True; "
                        "set ALLOW_VISUAL_ONLY=1 only for a visual-only ablation"
                    )
                eval_logger.warning("AVUTBench visual-only ablation enabled; audio is disabled")
            video_kwargs = getattr(backend, "video_kwargs", {})
            caps = [getattr(backend, "max_num_frames", None)]
            if isinstance(video_kwargs, Mapping):
                caps.append(video_kwargs.get("max_frames"))
            if any(cap is not None and float(cap) <= 16 for cap in caps):
                raise ValueError(
                    "Omnispeed-AVUTBench refuses a 16-frame (or smaller) Omni video cap; "
                    "use the model's native video defaults or max_num_frames > 16"
                )

    def generate_until(self, requests):
        if any(request.task_name not in TASK_NAMES for request in requests):
            raise ValueError("The AVUTBench runner accepts only Omnispeed-AVUTBench / Omnispeed-AVUTBench-Gemini requests")
        if not self._use_seats_video:
            return self._generate_requests(requests)

        # Full can contain both subsets. Apply SEATS only to AV-Human and
        # restore the caller's settings even if a batch is interrupted.
        original = self.video_kwargs
        responses = []
        try:
            for task, group in groupby(requests, key=lambda req: req.task_name):
                self.video_kwargs = {**_SEATS_VIDEO_DEFAULTS, **original} if task == "Omnispeed-AVUTBench" else original
                responses.extend(self._generate_requests(list(group)))
        finally:
            self.video_kwargs = original
        return responses

    def _generate_requests(self, requests):
        bsz = max(1, int(getattr(self, "batch_size_per_gpu", getattr(self, "batch_size", 1)) or 1))
        responses = []
        for i in range(0, len(requests), bsz):
            chunk = requests[i:i + bsz]
            if bsz > 1:
                try:
                    outputs = super().generate_until(chunk)
                    if len(outputs) != len(chunk):
                        raise ValueError(f"Expected {len(chunk)} responses, received {len(outputs)}")
                    responses.extend(outputs)
                    continue
                except Exception as exc:
                    eval_logger.warning("Batch inference failed; retrying this batch only: {}", exc)
            responses.extend(self._generate_individually(chunk))
        return responses

    def _generate_individually(self, requests):
        responses = []
        for request in requests:
            try:
                outputs = super().generate_until([request])
                if len(outputs) != 1:
                    raise ValueError(f"Expected one model response, received {len(outputs)}")
                responses.append(outputs[0])
            except Exception as exc:
                eval_logger.warning("AVUTBench question {} inference failed; recording empty response: {}", getattr(request, "doc_id", "?"), exc)
                responses.append("")
                add_partial = getattr(getattr(self, "cache_hook", None), "add_partial", None)
                args = getattr(request, "args", ())
                if callable(add_partial) and isinstance(args, (tuple, list)) and args:
                    gen_kwargs = args[2] if len(args) > 2 else {}
                    if not isinstance(gen_kwargs, dict):
                        gen_kwargs = args[1] if len(args) > 1 and isinstance(args[1], dict) else {}
                    try:
                        add_partial("generate_until", (args[0], gen_kwargs), "")
                    except Exception as cache_exc:
                        eval_logger.warning("AVUTBench could not cache failed question: {}", cache_exc)
        return responses


def wrap_model_class(model_class, *, use_seats_video=False):
    if issubclass(model_class, OfficialFailurePolicy):
        return model_class
    return type(f"OfficialAVUTBench{model_class.__name__}", (OfficialFailurePolicy, model_class), {"_use_seats_video": use_seats_video})


def main():
    from unittest.mock import patch

    from lmms_eval import models
    from lmms_eval.cli.dispatch import main as cli_main

    original_get_model = models.get_model

    def get_model(name, force_simple=False):
        if name in {"qwen2_5_omni_chat", "qwen3_omni_chat"}:
            name, force_simple = name.removesuffix("_chat"), False
        # Preserve plugin lookup and constructor args for omnispeed/omnispeed_vlm,
        # whose nested base-model lookup also passes through this scoped factory.
        if name in ("omnispeed", "omnispeed_vlm"):
            return original_get_model(name, force_simple)
        return wrap_model_class(original_get_model(name, force_simple), use_seats_video=name == "qwen2_5_omni")

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
