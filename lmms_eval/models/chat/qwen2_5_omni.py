"""qwen2_5_omni — Qwen2.5-Omni chat-style wrapper.

See `_chat_base.ChatMixin` for the shared rationale and request loop.
This file only implements the Qwen-Omni-specific
chat_messages -> output step.
"""

from loguru import logger as eval_logger

from lmms_eval.api.registry import register_model
from lmms_eval.models.chat._chat_base import ChatMixin
from lmms_eval.models.simple.qwen2_5_omni import Qwen2_5_Omni as Qwen2_5_OmniSimple
from lmms_eval.protocol import ChatMessage, ChatMessages, ChatTextContent

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; install via `pip install qwen-omni-utils[decord]`")


@register_model("qwen2_5_omni_chat")
class Qwen2_5_Omni(ChatMixin, Qwen2_5_OmniSimple):
    """Qwen2.5-Omni that consumes chat-style doc_to_messages prompts."""

    # The simple constructor fills these with explicitly supplied model args.
    video_kwargs = {}
    image_kwargs = {}

    def __init__(self, *args, **kwargs):
        if kwargs.get("use_custom_video_loader"):
            raise NotImplementedError("Qwen2.5-Omni Chat requires the native video loader")
        super().__init__(*args, **kwargs)

    def _with_system(self, chat_messages: ChatMessages) -> ChatMessages:
        if chat_messages.messages and chat_messages.messages[0].role == "system":
            return chat_messages
        system = ChatMessage(role="system", content=[ChatTextContent(text=self.system_prompt)])
        return ChatMessages(messages=[system, *chat_messages.messages])

    def _hf_messages(self, chat_messages):
        return self._with_system(chat_messages).to_hf_messages(
            image_kwargs=self.image_kwargs,
            video_kwargs=self.video_kwargs,
        )

    def _infer_one(self, chat_messages: ChatMessages, gen_kwargs: dict) -> str:
        inputs, embedded = self._prepare_omni_row(self._hf_messages(chat_messages), process_mm_info)
        return self._generate_omni([inputs], embedded, gen_kwargs)[0]

    def _infer_batch(self, conversations, gen_kwargs):
        return self._omni_chunk(conversations, self._hf_messages, process_mm_info, gen_kwargs)
