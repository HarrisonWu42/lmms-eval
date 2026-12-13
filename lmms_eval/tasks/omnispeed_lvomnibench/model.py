"""Task-local Qwen Omni inference using the official long-video protocol."""

import os
from pathlib import Path

import torch
from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval.api.model import lmms
from lmms_eval.models.model_utils.qwen25_audio import move_task_inputs, process_task_inputs, qwen25_av_chunks
from lmms_eval.tasks.omnispeed_lvomnibench import utils

__all__ = ["OfficialLVOmniBench", "OfficialLVOmniBenchQwen3"]


def process_mm_info(conversation, use_audio_in_video, return_video_kwargs=False):
    from qwen_omni_utils import process_mm_info as process

    kwargs = {"return_video_kwargs": True} if return_video_kwargs else {}
    return process(conversation, use_audio_in_video=use_audio_in_video, **kwargs)


class OfficialLVOmniBench(lmms):
    is_simple = False

    def __init__(self, pretrained=None, batch_size=1, device=None, device_map="auto",
                 attn_implementation="flash_attention_2", model_family="qwen2_5_omni",
                 max_num_frames=None, fps=None, use_audio_in_video: bool | str | None = True):
        super().__init__()
        if int(batch_size) != 1:
            raise ValueError("LVOmniBench requires batch_size=1")
        if model_family not in ("qwen2_5_omni", "qwen3_omni"):
            raise ValueError(f"Unsupported LVOmniBench model family: {model_family}")
        self.use_audio_in_video = True if use_audio_in_video is None else str(use_audio_in_video).strip().lower() not in ("false", "0", "no")
        if not self.use_audio_in_video and os.environ.get("ALLOW_VISUAL_ONLY") != "1":
            raise ValueError("LVOmniBench requires use_audio_in_video=True; set ALLOW_VISUAL_ONLY=1 for visual-only ablation")
        self.model_family = model_family
        self.batch_size_per_gpu = 1
        self.max_num_frames = int(max_num_frames) if max_num_frames is not None else None
        self.fps = float(fps) if fps is not None else None
        if (self.max_num_frames is not None and self.max_num_frames < 2) or (self.fps is not None and self.fps <= 0):
            raise ValueError("max_num_frames must be >= 2 and fps must be positive")
        self._audio_cache = {}
        from accelerate import Accelerator

        self.accelerator = Accelerator()
        self._rank = self.accelerator.process_index
        self._world_size = self.accelerator.num_processes
        placement = str(self.accelerator.device) if self.world_size > 1 else (device or device_map)
        if model_family == "qwen2_5_omni":
            from transformers import Qwen2_5OmniForConditionalGeneration as Model, Qwen2_5OmniProcessor as Processor

            pretrained = pretrained or "Qwen/Qwen2.5-Omni-7B"
            dtype = torch.bfloat16
        else:
            from transformers import Qwen3OmniMoeForConditionalGeneration as Model, Qwen3OmniMoeProcessor as Processor

            pretrained = pretrained or "Qwen/Qwen3-Omni-30B-A3B-Instruct"
            dtype = "auto"
        self.model = Model.from_pretrained(
            pretrained, torch_dtype=dtype, device_map=placement,
            attn_implementation=attn_implementation,
        )
        if hasattr(self.model, "disable_talker"):
            self.model.disable_talker()
        self.processor = Processor.from_pretrained(pretrained)
        self._model = self.model
        self._tokenizer = self.processor.tokenizer

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def device(self):
        return self.model.device

    def _has_audio(self, path):
        if path not in self._audio_cache:
            import av

            container = av.open(path)
            try:
                has_audio = bool(container.streams.audio)
            finally:
                container.close()
            self._audio_cache[path] = has_audio
        return self._audio_cache[path]

    def _generate_response(self, doc, path, generation):
        has_audio = getattr(self, "use_audio_in_video", True) and self._has_audio(path)
        conversation = utils.build_conversation(doc)
        video = conversation[1]["content"][0]
        # The official qwen_omni_utils default is 2 FPS / 768 frames. Only
        # explicit ablations add overrides; never inherit ChatMixin's 16 cap.
        if self.max_num_frames is not None:
            video["max_frames"] = self.max_num_frames
        if self.fps is not None:
            video["fps"] = self.fps
        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        try:
            media = process_mm_info(conversation, use_audio_in_video=has_audio, return_video_kwargs=True)
        except TypeError:
            media = process_mm_info(conversation, use_audio_in_video=has_audio)
        audios, images, videos = media[:3]
        video_kwargs = media[3] if len(media) == 4 else {}
        processor_kwargs = {}
        raw_fps = video_kwargs.get("fps", self.fps)
        if videos and raw_fps is not None:
            raw_fps = raw_fps if isinstance(raw_fps, (list, tuple)) else [raw_fps]
            # Both Omni processors in Transformers 4.57.3 divide by scalar FPS.
            processor_kwargs["fps"] = float(raw_fps[0])
        if self.model_family == "qwen3_omni" and videos and hasattr(self.model, "thinker"):
            self.model.thinker.nframes = videos[0].shape[0]
        qwen25 = self.model_family == "qwen2_5_omni"
        inputs = process_task_inputs(
            self.processor, qwen25,
            text=text, audio=audios, images=images, videos=videos,
            use_audio_in_video=has_audio, **processor_kwargs,
        )
        extra = {"speaker": "Ethan", "thinker_return_dict_in_generate": True} if self.model_family == "qwen3_omni" else {}
        eos_token_id = getattr(getattr(self.processor, "tokenizer", None), "eos_token_id", None)
        if self.model_family == "qwen3_omni" and eos_token_id is not None:
            extra["thinker_eos_token_id"] = eos_token_id
        max_new_tokens = int(generation.get("max_new_tokens", 100))
        inputs = move_task_inputs(inputs, self.model, qwen25, max_new_tokens)
        with torch.no_grad(), qwen25_av_chunks(self.model, qwen25 and has_audio and "input_features" in inputs):
            output = self.model.generate(
                **inputs, **extra, use_audio_in_video=has_audio, return_audio=False,
                thinker_do_sample=False, thinker_max_new_tokens=max_new_tokens,
            )
        text_ids = output[0] if isinstance(output, tuple) else output
        if self.model_family == "qwen3_omni":
            text_ids = text_ids.sequences
        decoded = self.processor.batch_decode(
            text_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        return decoded[0].strip() if decoded else ""

    def _process_one(self, doc, doc_id, generation):
        try:
            path = utils.video_path(doc)
            if not Path(path).is_file():
                return utils.encode_result(failed=True, reason="missing_video")
            return utils.encode_result(self._generate_response(doc, path, generation))
        except Exception as exc:
            reason = f"inference_error:{type(exc).__name__}:{exc}"
            eval_logger.warning("LVOmniBench question {} failed: {}", doc_id, reason)
        # The exception and its traceback (including failed GPU inputs) have
        # left scope before clearing cached allocations and moving to the next QA.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return utils.encode_result(failed=True, reason=reason)

    def generate_until(self, requests):
        if any(req.task_name != utils.TASK_NAME for req in requests):
            raise ValueError(f"This runner accepts only {utils.TASK_NAME}")
        responses = []
        for req in tqdm(requests, desc=utils.TASK_NAME, disable=self.rank != 0):
            context, second, third, doc_id, task, split = req.args
            generation = second if isinstance(second, dict) else third
            if generation.get("do_sample", False) is not False or float(generation.get("temperature", 0)) != 0:
                raise ValueError("LVOmniBench requires greedy decoding (do_sample=False, temperature=0)")
            if getattr(req, "repeats", 1) != 1 or int(generation.get("max_new_tokens", 100)) <= 0:
                raise ValueError("LVOmniBench requires one response and positive max_new_tokens")
            doc = self.task_dict[task][split][doc_id]
            result = self._process_one(doc, doc_id, generation)
            responses.append(result)
            self.cache_hook.add_partial("generate_until", (context, generation), result)
        return responses

    def loglikelihood(self, requests):
        raise NotImplementedError("LVOmniBench is a generation task")

    def generate_until_multi_round(self, requests):
        raise NotImplementedError("LVOmniBench uses single-round inference")


class OfficialLVOmniBenchQwen3(OfficialLVOmniBench):
    def __init__(self, *args, **kwargs):
        kwargs["model_family"] = "qwen3_omni"
        super().__init__(*args, **kwargs)
