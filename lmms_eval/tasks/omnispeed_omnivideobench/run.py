"""Use the official OmniVideoBench model path without modifying shared adapters."""

__all__ = ["main"]


def main():
    from unittest.mock import patch

    from lmms_eval import models
    from lmms_eval.cli.dispatch import main as cli_main
    from lmms_eval.tasks.omnispeed_omnivideobench.model import OfficialOmniVideoBench, OfficialOmniVideoBenchQwen3

    original_get_model = models.get_model

    def get_model(name, force_simple=False):
        if name in ("omnispeed", "omnispeed_vlm"):
            return original_get_model(name, force_simple)
        if name in ("qwen3_omni", "qwen3_omni_chat"):
            return OfficialOmniVideoBenchQwen3
        if name not in ("qwen2_5_omni", "qwen2_5_omni_chat"):
            raise ValueError("The official OmniVideoBench reference runner supports Qwen2.5-Omni and Qwen3-Omni (qwen2_5_omni / qwen2_5_omni_chat or omnispeed wrapping them)")
        return OfficialOmniVideoBench

    with patch.object(models, "get_model", get_model):
        cli_main()


if __name__ == "__main__":
    main()
