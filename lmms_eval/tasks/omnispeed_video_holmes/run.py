"""Run this task with the author's per-question inference-failure policy.

Usage: python -m lmms_eval.tasks.omnispeed_video_holmes.run --model ...
       --tasks Omnispeed-VideoHolmes --batch_size 1 ...

No shared model or evaluator files are changed. The wrapper only exists for this
CLI process and delegates model construction and successful outputs unchanged.
"""

import os
from collections.abc import Mapping

from loguru import logger as eval_logger

from lmms_eval.tasks.omnispeed_video_holmes.utils import MediaDirectoryNotFoundError

__all__ = ["TASK_NAME", "OfficialFailurePolicy", "wrap_model_class", "main"]

TASK_NAME = "Omnispeed-VideoHolmes"


class OfficialFailurePolicy:
    """Preserve batches; isolate failures only after a batch fails."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # OmniSpeed delegates to _inner; setting an attribute on the outer
        # wrapper would merely shadow it and leave actual inference unchanged.
        backend = self
        while vars(backend).get("_inner") is not None:
            backend = vars(backend)["_inner"]
        if hasattr(backend, "use_audio_in_video"):
            if backend.use_audio_in_video is None:
                backend.use_audio_in_video = True
            if not backend.use_audio_in_video:
                if os.environ.get("ALLOW_VISUAL_ONLY") != "1":
                    raise ValueError(
                        "Omnispeed-VideoHolmes requires use_audio_in_video=True; "
                        "set ALLOW_VISUAL_ONLY=1 only for the Table 2 visual-only ablation"
                    )
                eval_logger.warning("Video-Holmes visual-only ablation enabled; audio is disabled")
            video_kwargs = getattr(backend, "video_kwargs", {})
            caps = [getattr(backend, "max_num_frames", None)]
            if isinstance(video_kwargs, Mapping):
                caps.append(video_kwargs.get("max_frames"))
            if any(cap is not None and float(cap) <= 16 for cap in caps):
                raise ValueError(
                    "Omnispeed-VideoHolmes refuses a 16-frame (or smaller) Omni video cap; "
                    "use the model's native video defaults or max_num_frames > 16"
                )

    def _infer_one(self, messages, gen_kwargs):
        if not hasattr(super(), "_infer_one"):
            raise AttributeError("The base model does not implement _infer_one")
        try:
            return super()._infer_one(messages, gen_kwargs)
        except MediaDirectoryNotFoundError:
            raise
        except Exception as exc:
            eval_logger.warning("Video-Holmes question inference failed; recording Wrong: {}", exc)
            return "Wrong"

    def generate_until(self, requests):
        if any(request.task_name != TASK_NAME for request in requests):
            raise ValueError("The Video-Holmes official runner accepts only Omnispeed-VideoHolmes requests")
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
                except MediaDirectoryNotFoundError:
                    raise
                except Exception as exc:
                    eval_logger.warning("Batch inference failed; retrying this batch only: {}", exc)
            responses.extend(self._generate_individually(chunk))
        return responses

    def _generate_individually(self, requests):
        responses = []
        for request in requests:
            try:
                output = super().generate_until([request])
                if len(output) != 1:
                    raise ValueError(f"Expected one model response, received {len(output)}")
                responses.append(output[0])
            except MediaDirectoryNotFoundError:
                raise
            except Exception as exc:
                # Equivalent to the official predict_* try/except for ordinary
                # inference errors. Deliberately allow Ctrl-C/SystemExit to exit.
                eval_logger.warning("Video-Holmes question {} inference failed; recording Wrong: {}", getattr(request, "doc_id", "?"), exc)
                responses.append("Wrong")
                cache_hook = getattr(self, "cache_hook", None)
                add_partial = getattr(cache_hook, "add_partial", None)
                args = getattr(request, "args", ())
                if callable(add_partial) and isinstance(args, (tuple, list)) and args:
                    # Chat requests carry generation kwargs at index 2;
                    # simple requests carry them at index 1.
                    gen_kwargs = args[2] if len(args) > 2 else {}
                    if not isinstance(gen_kwargs, dict):
                        gen_kwargs = args[1] if len(args) > 1 and isinstance(args[1], dict) else {}
                    try:
                        add_partial("generate_until", (args[0], gen_kwargs), "Wrong")
                    except Exception as cache_exc:
                        eval_logger.warning("Video-Holmes could not cache failed question: {}", cache_exc)
        return responses


def wrap_model_class(model_class):
    if issubclass(model_class, OfficialFailurePolicy):
        return model_class
    return type(f"OfficialVideoHolmes{model_class.__name__}", (OfficialFailurePolicy, model_class), {})


def main():
    from unittest.mock import patch

    from lmms_eval import models
    from lmms_eval.cli.dispatch import main as cli_main

    original_get_model = models.get_model

    def get_model(name, force_simple=False):
        if name in {"qwen2_5_omni_chat", "qwen3_omni_chat"}:
            name, force_simple = name.removesuffix("_chat"), False
        if name in {"qwen2_5_omni", "qwen3_omni"}:
            force_simple = False
        # Keep the registry/plugin factory, including omnispeed/omnispeed_vlm.
        if name in ("omnispeed", "omnispeed_vlm"):
            return original_get_model(name, force_simple)
        return wrap_model_class(original_get_model(name, force_simple))

    # Scoped factory substitution: existing model classes are never monkeypatched.
    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
