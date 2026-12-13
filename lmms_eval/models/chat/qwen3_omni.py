"""qwen3_omni — Qwen3-Omni chat-style wrapper.

See `_chat_base.ChatMixin` for the shared rationale and request loop.
Only the Qwen3-Omni-specific inference step lives here.
"""

from loguru import logger as eval_logger

from lmms_eval.api.registry import register_model
from lmms_eval.models.chat._chat_base import ChatMixin
from lmms_eval.models.simple.qwen3_omni import Qwen3_Omni as Qwen3_OmniSimple
from lmms_eval.protocol import ChatMessage, ChatMessages, ChatTextContent

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; install via `pip install qwen-omni-utils[decord]`")


@register_model("qwen3_omni_chat")
class Qwen3_Omni(ChatMixin, Qwen3_OmniSimple):
    """Qwen3-Omni that consumes chat-style doc_to_messages prompts."""

    # The simple constructor fills these with explicitly supplied model args.
    video_kwargs = {}
    image_kwargs = {}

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
