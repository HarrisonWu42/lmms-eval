"""Task-local Qwen2.5-Omni loader and official inference path."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.api.model import lmms
from lmms_eval.models.model_utils.qwen25_audio import move_task_inputs, process_task_inputs, qwen25_av_chunks
from lmms_eval.tasks.omnispeed_omnivideobench import utils

__all__ = ["OfficialOmniVideoBench", "OfficialOmniVideoBenchQwen3", "set_seed", "process_mm_info", "process_multimedia_input", "generate_model_response"]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def process_mm_info(conversations, use_audio_in_video, return_video_kwargs=False):
    from .official.audio_process import process_audio_info
    from .official.vision_process import process_vision_info

    audios = process_audio_info(conversations, use_audio_in_video)
    vision = process_vision_info(conversations, return_video_kwargs=return_video_kwargs)
    return (audios,) + vision


def process_multimedia_input(conversation, processor, use_audio_in_video=True, forward_video_fps=True, model_family="qwen2_5_omni"):
    text = processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
    if forward_video_fps:
        audios, images, videos, video_kwargs = process_mm_info(conversation, use_audio_in_video=use_audio_in_video, return_video_kwargs=True)
    else:
        audios, images, videos = process_mm_info(conversation, use_audio_in_video=use_audio_in_video)
        video_kwargs = {}
    processor_kwargs = {}
    raw_fps = video_kwargs.get("fps")
    if videos and raw_fps is not None:
        raw_fps = raw_fps if isinstance(raw_fps, (list, tuple)) else [raw_fps]
        # Both Omni processors in Transformers 4.57.3 divide by scalar FPS.
        processor_kwargs["fps"] = float(raw_fps[0])
    # Retain the author's list-length guard literally. videos is a list of clips,
    # not the frame tensor; the effective frame limit lives in official/vision_process.py.
    if len(videos) > 256:
        step = len(videos) / 256
        videos = [videos[int(i * step)] for i in range(256)]
    inputs = process_task_inputs(
        processor, model_family == "qwen2_5_omni", forward_video_fps=forward_video_fps,
        text=text, audio=audios, images=images, videos=videos,
        use_audio_in_video=use_audio_in_video, **processor_kwargs,
    )
    return inputs, use_audio_in_video


def generate_model_response(model, inputs, use_audio_in_video, disable_talker=False, model_family="qwen2_5_omni", eos_token_id=None):
    qwen25 = model_family == "qwen2_5_omni"
    inputs = move_task_inputs(inputs, model, qwen25, 1024)
    generation = {"max_new_tokens": 1024, "temperature": 0.7, "do_sample": True}
    if model_family == "qwen3_omni":
        generation = {"thinker_max_new_tokens": 1024, "thinker_temperature": 0.7, "thinker_do_sample": True,
                      "thinker_return_dict_in_generate": True}
        if eos_token_id is not None:
            generation["thinker_eos_token_id"] = eos_token_id
    with torch.no_grad(), qwen25_av_chunks(model, qwen25 and use_audio_in_video and "input_features" in inputs):
        output = model.generate(
            **inputs, use_audio_in_video=use_audio_in_video,
            **generation,
            **({"return_audio": False} if disable_talker else {}),
        )
    if model_family == "qwen3_omni":
        text, audio = output if isinstance(output, tuple) else (output, None)
        return getattr(text, "sequences", text), audio
    if disable_talker:
        return output if isinstance(output, tuple) else (output, None)
    text_ids, audio = output  # Preserve the official talker-enabled contract.
    return text_ids, audio


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    if str(value).strip().lower() in ("true", "1", "yes"):
        return True
    if str(value).strip().lower() in ("false", "0", "no"):
        return False
    raise ValueError(f"Expected a boolean, got {value!r}")


class OfficialOmniVideoBench(lmms):
    is_simple = False

    def __init__(self, pretrained=None, batch_size=1, device=None,
                 device_map="auto", attn_implementation="flash_attention_2",
                 disable_talker: bool | str = False, strict_rng: bool | str = True,
                 use_audio_in_video: bool | str | None = True, forward_video_fps: bool | str = True,
                 model_family="qwen2_5_omni"):
        super().__init__()
        if model_family not in ("qwen2_5_omni", "qwen3_omni"):
            raise ValueError(f"Unsupported OmniVideoBench model family: {model_family}")
        self.model_family = model_family
        self.forward_video_fps = _parse_bool(forward_video_fps)
        self.use_audio_in_video = True if use_audio_in_video is None else _parse_bool(use_audio_in_video)
        if not self.use_audio_in_video and os.environ.get("ALLOW_VISUAL_ONLY") != "1":
            raise ValueError("OmniVideoBench requires use_audio_in_video=True; set ALLOW_VISUAL_ONLY=1 for visual-only ablation")
        self.disable_talker = _parse_bool(disable_talker)
        self.strict_rng = _parse_bool(strict_rng)
        if int(batch_size) != 1 or (self.strict_rng and int(os.environ.get("WORLD_SIZE", "1")) != 1):
            raise ValueError("Official OmniVideoBench requires one process and batch_size=1; opt into strict_rng=False for data parallelism")
        self.batch_size_per_gpu = 1
        placement = device or device_map
        if not self.strict_rng:
            from accelerate import Accelerator

            self.accelerator = Accelerator()
            self._rank = self.accelerator.process_index
            self._world_size = self.accelerator.num_processes
            if self.world_size > 1:
                placement = str(self.accelerator.device)
            eval_logger.warning("OmniVideoBench strict_rng=False: official sequential sampling RNG parity is disabled")
        if model_family == "qwen2_5_omni":
            from transformers import Qwen2_5OmniForConditionalGeneration as Model, Qwen2_5OmniProcessor as Processor
            pretrained = pretrained or "Qwen/Qwen2.5-Omni-7B"
        else:
            from transformers import Qwen3OmniMoeForConditionalGeneration as Model, Qwen3OmniMoeProcessor as Processor
            pretrained = pretrained or "Qwen/Qwen3-Omni-30B-A3B-Instruct"

        set_seed(42)  # Before loading the model, exactly as in the official entrypoint.
        self.model = Model.from_pretrained(
            pretrained, torch_dtype=torch.bfloat16 if model_family == "qwen2_5_omni" else "auto", device_map=placement,
            attn_implementation=attn_implementation,
        )
        self.processor = Processor.from_pretrained(pretrained)
        self._model = self.model
        self._tokenizer = self.processor.tokenizer
        if self.disable_talker and hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
            eval_logger.warning("OmniVideoBench disable_talker=True: official talker RNG parity is disabled")

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def device(self):
        return self.model.device

    def loglikelihood(self, requests):
        raise NotImplementedError("OmniVideoBench is a generation task")

    def generate_until_multi_round(self, requests):
        raise NotImplementedError("The official OmniVideoBench protocol is single-round")

    def _process_one(self, doc, doc_id):
        # Keep tensors local to one question, as in the author's
        # process_single_qa_pair(). An exception must not retain a failed input
        # allocation while the next question is being preprocessed.
        path = utils.video_path(doc)
        raw = ""
        if not Path(path).exists():
            answer = "Video file not found."
        else:
            try:
                conversation = utils.build_conversation(doc)
                family = getattr(self, "model_family", "qwen2_5_omni")
                inputs, use_audio = process_multimedia_input(
                    conversation, self.processor, getattr(self, "use_audio_in_video", True),
                    getattr(self, "forward_video_fps", True), family,
                )
                text_ids, audio = generate_model_response(
                    self.model, inputs, use_audio, getattr(self, "disable_talker", False), family,
                    getattr(self.processor.tokenizer, "eos_token_id", None),
                )
                raw = self.processor.batch_decode(text_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
                answer = utils.extract_model_answer(raw, utils.doc_to_text(doc))
            except Exception as exc:
                eval_logger.warning("OmniVideoBench question {} failed: {}", doc_id, exc)
                answer = f"Error: {type(exc).__name__} - {exc}"
        return utils.encode_result(answer, raw)

    def generate_until(self, requests):
        if any(req.task_name != utils.TASK_NAME for req in requests):
            raise ValueError(f"This runner accepts only {utils.TASK_NAME}")
        responses = []
        for req in tqdm(requests, desc=utils.TASK_NAME, disable=self.rank != 0):
            context, second, third, doc_id, task, split = req.args
            generation = second if isinstance(second, dict) else third
            if any(generation.get(key, value) != value for key, value in utils.GENERATION.items()):
                raise ValueError(f"Official OmniVideoBench generation must be {utils.GENERATION}")
            if getattr(req, "repeats", 1) != 1:
                raise ValueError("Official OmniVideoBench uses one sampled response per question")
            doc = self.task_dict[task][split][doc_id]
            result = self._process_one(doc, doc_id)
            responses.append(result)
            self.cache_hook.add_partial("generate_until", (context, generation), result)
        return responses


class OfficialOmniVideoBenchQwen3(OfficialOmniVideoBench):
    def __init__(self, *args, **kwargs):
        kwargs["model_family"] = "qwen3_omni"
        super().__init__(*args, **kwargs)
