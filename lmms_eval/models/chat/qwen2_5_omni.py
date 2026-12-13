"""qwen2_5_omni — Qwen2.5-Omni chat-style wrapper.

See `_chat_base.ChatMixin` for the shared rationale and request loop.
This file only implements the Qwen-Omni-specific
chat_messages -> output step.
"""

from loguru import logger as eval_logger

from lmms_eval.api.registry import register_model
from lmms_eval.models.chat._chat_base import ChatMixin
from lmms_eval.models.model_utils.qwen_omni_preprocess import (
    call_omni_processor,
    extract_video_sources,
    get_image_patch_size,
    move_inputs_to_device,
    normalize_audio_waveform,
    normalize_video_fps_list,
    resolve_use_audio_in_video,
    warn_if_long_context_or_eager,
)
from lmms_eval.models.simple.qwen2_5_omni import Qwen2_5_Omni as Qwen2_5_OmniSimple
from lmms_eval.protocol import ChatMessage, ChatMessages, ChatTextContent

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; install via `pip install qwen-omni-utils[decord]`")


@register_model("qwen2_5_omni_chat")
class Qwen2_5_Omni(ChatMixin, Qwen2_5_OmniSimple):
    """Qwen2.5-Omni that consumes chat-style doc_to_messages prompts."""

    def __init__(self, *args, **kwargs) -> None:
        self._explicit_max_num_frames = "max_num_frames" in kwargs
        if kwargs.get("use_custom_video_loader"):
            raise NotImplementedError("qwen2_5_omni_chat does not support use_custom_video_loader=True")
        super().__init__(*args, **kwargs)

    def _resolve_video_kwargs(self) -> dict:
        vkw = dict(self.video_kwargs)
        if getattr(self, "_explicit_max_num_frames", False) and getattr(self, "max_num_frames", None) is not None:
            vkw["max_frames"] = int(self.max_num_frames)
        if getattr(self, "fps", None) is not None:
            vkw["fps"] = float(self.fps)
        return vkw

    def _with_system(self, chat_messages: ChatMessages) -> ChatMessages:
        if chat_messages.messages and chat_messages.messages[0].role == "system":
            return chat_messages
        system = ChatMessage(role="system", content=[ChatTextContent(text=self.system_prompt)])
        return ChatMessages(messages=[system, *chat_messages.messages])

    def _normalize_inline_audios(self, hf_messages: list[dict]) -> None:
        max_aud_sec = getattr(self, "max_audio_seconds", None)
        for msg in hf_messages:
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for ele in content:
                if isinstance(ele, dict) and ele.get("type") == "audio":
                    aud_val = ele.get("audio")
                    if isinstance(aud_val, dict) and "array" in aud_val and "sampling_rate" in aud_val:
                        ele["audio"] = normalize_audio_waveform(
                            aud_val["array"],
                            int(aud_val["sampling_rate"]),
                            max_audio_seconds=max_aud_sec,
                            logger=eval_logger,
                        )

    def _infer_one(self, chat_messages: ChatMessages, gen_kwargs: dict) -> str:
        chat_messages = self._with_system(chat_messages)
        hf_messages = chat_messages.to_hf_messages(
            image_kwargs=self.image_kwargs,
            video_kwargs=self._resolve_video_kwargs(),
        )
        self._normalize_inline_audios(hf_messages)

        video_sources = extract_video_sources(hf_messages)
        use_audio_in_video = resolve_use_audio_in_video(
            getattr(self, "use_audio_in_video", None),
            video_sources,
            has_audio_fn=self._check_if_video_has_audio,
            logger=eval_logger,
        )

        patch_size = get_image_patch_size(self.processor, default=14)
        text = self.processor.apply_chat_template(hf_messages, add_generation_prompt=True, tokenize=False)
        audios, images, videos, video_kwargs = process_mm_info(
            hf_messages,
            use_audio_in_video=use_audio_in_video,
            return_video_kwargs=True,
            image_patch_size=patch_size,
        )
        inputs = call_omni_processor(
            self.processor,
            text=text,
            audios=audios,
            images=images,
            videos=videos,
            use_audio_in_video=use_audio_in_video,
            video_fps_list=normalize_video_fps_list(video_kwargs),
            do_resize=False,
            max_audio_seconds=getattr(self, "max_audio_seconds", None),
            is_qwen3=False,
            logger=eval_logger,
        )
        warn_if_long_context_or_eager(
            inputs,
            getattr(self, "config", None),
            attn_implementation=getattr(self, "attn_implementation", None),
            is_qwen3=False,
            max_new_tokens=gen_kwargs.get("max_new_tokens", 4096),
            logger=eval_logger,
        )
        target_device = "cuda" if self.device_map == "auto" else self.model.device
        inputs = move_inputs_to_device(inputs, target_device, self.model.dtype)

        gen_kwargs.setdefault("max_new_tokens", 4096)
        gen_kwargs.setdefault("temperature", 0)
        gen_kwargs.setdefault("top_p", None)
        gen_kwargs.setdefault("num_beams", 1)

        cont = self.model.generate(
            **inputs,
            return_audio=False,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id,
            do_sample=gen_kwargs["temperature"] > 0,
            temperature=gen_kwargs["temperature"],
            top_p=gen_kwargs["top_p"],
            num_beams=gen_kwargs["num_beams"],
            max_new_tokens=gen_kwargs["max_new_tokens"],
            use_cache=self.use_cache,
            use_audio_in_video=use_audio_in_video,
            thinker_do_sample=False,
        )
        if isinstance(cont, tuple):
            cont = cont[0]
        # Decode the full sequence (NOT out_ids[len(in_ids):]) and take the
        # text after the final assistant turn. For multimodal inputs the
        # processor expands media placeholders, so input_ids length does NOT
        # align with the generated sequence prefix — trimming by it yields
        # empty strings on video inputs. This mirrors the upstream
        # XModBench/AudioBench Qwen2.5-Omni runner.
        full = self.processor.batch_decode(cont, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        return full.split("assistant\n")[-1].strip()
