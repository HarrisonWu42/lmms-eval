"""Scoped official LVOmniBench model selection, including OmniSpeed wrappers."""

__all__ = ["main"]


def main():
    from unittest.mock import patch

    from lmms_eval import models
    from lmms_eval.cli.dispatch import main as cli_main
    from lmms_eval.tasks.omnispeed_lvomnibench.model import OfficialLVOmniBench, OfficialLVOmniBenchQwen3

    original_get_model = models.get_model

    def get_model(name, force_simple=False):
        if name in ("omnispeed", "omnispeed_vlm"):
            return original_get_model(name, force_simple)
        if name in ("qwen2_5_omni", "qwen2_5_omni_chat"):
            return OfficialLVOmniBench
        if name in ("qwen3_omni", "qwen3_omni_chat"):
            return OfficialLVOmniBenchQwen3
        raise ValueError("The LVOmniBench runner supports qwen2_5_omni / qwen3_omni (or omnispeed wrapping them)")

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
