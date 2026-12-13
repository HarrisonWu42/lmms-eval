"""Failure-aware Qwen-Omni inference with standard OmniSpeed passthrough."""

from pathlib import Path

from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.models.model_utils.qwen25_audio import check_audio_budget, process_task_inputs
from lmms_eval.tasks.omnispeed_daily_omni import utils


def generate_answer(model, processor, conversation, max_new_tokens, qwen3=False):
    """Mirror generate_answer_transformers(), returning the unparsed output."""
    import torch
    from qwen_omni_utils import process_mm_info

    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    try:
        media = process_mm_info(conversation, use_audio_in_video=False, return_video_kwargs=True)
    except TypeError:
        media = process_mm_info(conversation, use_audio_in_video=False)
    audios, images, videos = media[:3]
    video_kwargs = media[3] if len(media) == 4 else {}
    processor_kwargs = {}
    raw_fps = video_kwargs.get("fps")
    if videos is not None and len(videos) and raw_fps is not None:
        # Both installed Omni processors expect a scalar and broadcast it per video.
        fps_values = raw_fps if isinstance(raw_fps, (list, tuple)) else [raw_fps]
        if fps_values:
            processor_kwargs["fps"] = float(fps_values[0])
    inputs = process_task_inputs(
        processor, not qwen3,
        text=text, audio=audios, images=images, videos=videos,
        use_audio_in_video=False, **processor_kwargs,
    )
    if not qwen3 and "input_features" in inputs:
        check_audio_budget(model, inputs["input_ids"].shape[-1], max_new_tokens)
    for key, value in list(inputs.items()):
        if isinstance(value, torch.Tensor):
            if value.is_floating_point() and (qwen3 or key != "video_second_per_grid"):
                inputs[key] = value.to(device=model.device, dtype=model.dtype)
            else:
                inputs[key] = value.to(device=model.device)
    generation = (
        {"thinker_max_new_tokens": max_new_tokens, "thinker_do_sample": False,
         "thinker_num_beams": 1, "thinker_return_dict_in_generate": True,
         "thinker_eos_token_id": processor.tokenizer.eos_token_id}
        if qwen3 else {"max_new_tokens": max_new_tokens, "thinker_max_new_tokens": max_new_tokens,
                       "num_beams": 1, "do_sample": False, "thinker_do_sample": False}
    )
    output = model.generate(
        **inputs, use_audio_in_video=False, return_audio=False,
        **generation,
        eos_token_id=processor.tokenizer.eos_token_id,
    )
    if isinstance(output, tuple):
        output = output[0]
    if hasattr(output, "sequences"):
        output = output.sequences
    text_ids = output[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


class OfficialDailyOmni:
    """Keep inference exceptions distinct from valid but unparseable responses."""

    is_simple = False
    qwen3 = False

    def __init__(self, *args, **kwargs):
        if int(kwargs.get("batch_size", 1)) != 1:
            raise ValueError("The official Daily-Omni runner requires batch_size=1")
        for name in ("use_audio_in_video", "use_custom_video_loader"):
            if str(kwargs.get(name, False)).lower() not in ("false", "none", "0"):
                raise ValueError(f"Official Daily-Omni all mode requires {name}=False")
            kwargs[name] = False
        if self.qwen3:
            # Qwen3's constructor has no custom-loader parameter.
            kwargs.pop("use_custom_video_loader")
        if not self.qwen3 and kwargs.get("system_prompt", utils.SYSTEM_PROMPT) != utils.SYSTEM_PROMPT:
            raise ValueError("Official Daily-Omni requires the author's system prompt")
        if any(kwargs.get(key) is not None for key in ("fps", "max_image_size", "max_num_frames", "max_pixels", "min_pixels")):
            raise ValueError("Official Daily-Omni uses qwen_omni_utils default media preprocessing")
        kwargs.setdefault("attn_implementation", "flash_attention_2")
        super().__init__(*args, **kwargs)

    def generate_until(self, requests):
        if any(request.task_name != utils.TASK_NAME for request in requests):
            raise ValueError(f"This runner accepts only {utils.TASK_NAME}")
        responses = []
        for request in tqdm(requests, disable=self.rank != 0, desc=utils.TASK_NAME):
            context, second, third, doc_id, task, split = request.args
            # lmms-eval places generation kwargs second for simple requests and
            # third for chat requests. Both use the same official inference here.
            generation = second if isinstance(second, dict) else third
            if generation.get("do_sample", False) or generation.get("temperature", 0) != 0 or generation.get("num_beams", 1) != 1:
                raise ValueError("Official Daily-Omni requires greedy generation (temperature=0, num_beams=1)")
            max_new_tokens = generation.get("max_new_tokens", 10)
            if not isinstance(max_new_tokens, int) or max_new_tokens < 1:
                raise ValueError("max_new_tokens must be a positive integer")
            doc = self.task_dict[task][split][doc_id]
            if not all(doc.get(key) for key in utils.REQUIRED_FIELDS):
                response = utils.encode_result(failed=True, skipped=True, reason="missing_fields")
            else:
                try:
                    paths = utils.media_paths(doc)
                    missing = [f"{key}={path}" for key, path in paths.items() if not Path(path).exists()]
                    if missing:
                        response = utils.encode_result(failed=True, skipped=True, reason="missing_media:" + ", ".join(missing))
                    else:
                        args = (self.model, self.processor, utils.build_conversation(doc, qwen3=self.qwen3), max_new_tokens)
                        raw = generate_answer(*args, True) if self.qwen3 else generate_answer(*args)
                        response = utils.encode_result(raw)
                except Exception as exc:
                    # Ordinary per-question failures only; Ctrl-C/SystemExit propagate.
                    eval_logger.warning("Daily-Omni question {} failed: {}", doc_id, exc)
                    response = utils.encode_result(failed=True, reason=f"inference_error:{type(exc).__name__}:{exc}")
            responses.append(response)
            self.cache_hook.add_partial("generate_until", (context, generation), response)
        return responses


def wrap_model_class(model_class, *, qwen3=False):
    return type(f"OfficialDailyOmni{model_class.__name__}", (OfficialDailyOmni, model_class), {"qwen3": qwen3})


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
            raise ValueError("This Daily-Omni runner supports qwen2_5_omni, qwen3_omni (including _chat), omnispeed and omnispeed_vlm")
        # This branch's model registry only exposes the canonical model name.
        return wrap_model_class(original_get_model(canonical, force_simple), qwen3=canonical == "qwen3_omni")

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
