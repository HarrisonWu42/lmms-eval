"""Offline cached generation with tiny random HF models and synthetic processor outputs."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
if transformers.__version__ != "4.57.3":
    pytest.skip("Fixture targets the 4.57.3 Omni model contracts", allow_module_level=True)

from transformers import (
    Qwen2_5OmniConfig,
    Qwen2_5OmniForConditionalGeneration,
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeForConditionalGeneration,
)

from lmms_eval.models.model_utils import omni_batch


def model_for(q3):
    text = dict(
        vocab_size=128,
        hidden_size=32,
        num_key_value_heads=2,
        num_attention_heads=2,
        intermediate_size=64,
        num_hidden_layers=2,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=512,
        rope_scaling={"rope_type": "default", "mrope_section": [4, 2, 2]},
    )
    audio = dict(d_model=32, encoder_layers=1, encoder_attention_heads=2, encoder_ffn_dim=64, output_dim=32)
    vision = dict(
        depth=1,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        patch_size=2,
        spatial_merge_size=2,
        temporal_patch_size=2,
        out_hidden_size=32,
    )
    if q3:
        conf, cls = Qwen3OmniMoeConfig, Qwen3OmniMoeForConditionalGeneration
        vision.update(num_position_embeddings=16, deepstack_visual_indexes=[0])
        audio.update(downsample_hidden_size=8)
        text.update(num_experts=2, num_experts_per_tok=1, moe_intermediate_size=32)
        ids = dict(audio_token_id=3, image_token_id=4, video_token_id=5)
    else:
        conf, cls = Qwen2_5OmniConfig, Qwen2_5OmniForConditionalGeneration
        vision.update(window_size=8, fullatt_block_indexes=[0])
        ids = dict(audio_token_index=3, image_token_index=4, video_token_index=5)
    cfg = dict(
        text_config=text,
        vision_config=vision,
        audio_config=audio,
        **ids,
        vision_start_token_id=6,
        vision_end_token_id=7,
        audio_start_token_id=8,
        audio_end_token_id=9,
        user_token_id=10,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(123)
    model = cls(conf(thinker_config=cfg, enable_audio_output=False)).eval()
    if not q3:
        model.speaker_map = {"Chelsie": {}}  # Requires this key even with audio output disabled.
    return model


def row(q3, idx, audio):
    torch.manual_seed(idx)
    t = 2 + idx
    ids = [1, 10] + [22] * idx + [6]
    sample = dict(
        video_grid_thw=torch.tensor([[t, 2, 2]]),
        video_second_per_grid=torch.tensor([2.0 + 2 * idx]),
        pixel_values_videos=torch.randn(t * 4, 24),
    )
    if audio:
        frames = 16 + 8 * idx
        ids += [8, 5] + [3] * (frames // (8 if q3 else 4)) + [5] * (t - 1) + [9]
        sample.update(
            input_features=torch.randn(1, 128, frames), feature_attention_mask=torch.ones(1, frames, dtype=torch.long)
        )
    else:
        ids += [5] * t
    sample["input_ids"] = torch.tensor([ids + [7, 20 + idx, 40 + idx, 15 + idx]])
    sample["attention_mask"] = torch.ones_like(sample["input_ids"])
    return sample


def check(module, model, q3, audio):
    calls = []

    def generate(rows, embedded):
        data = module.collate_omni_inputs(rows, 0)
        calls.append(data["input_ids"].size(0))
        out = model.generate(
            **data,
            use_audio_in_video=embedded,
            return_audio=False,
            thinker_max_new_tokens=4,
            min_new_tokens=4,
            use_cache=True,
            thinker_eos_token_id=2,
            do_sample=False,
            pad_token_id=0,
            output_logits=True,
            return_dict_in_generate=True,
        )
        if isinstance(out, tuple):
            out = out[0]
        return list(zip(out.sequences[:, -4:], torch.stack(out.logits, dim=1), strict=True))

    rows = [row(q3, i, audio) for i in (0, 1)]
    refs = [generate([r], audio)[0] for r in rows]
    isolate = q3 and model.thinker.audio_tower.config._attn_implementation != "flash_attention_2"
    for order in [(0, 1), (1, 0)]:
        calls.clear()
        test = [(rows[i], audio) for i in order]
        outputs = module.generate_omni_rows(test, generate, isolate_audio=isolate)
        assert calls == ([1, 1] if audio and isolate else [2]), calls
        for i, (tokens, logits) in zip(order, outputs, strict=True):
            expected, target = refs[i]
            assert torch.equal(tokens, expected)
            torch.testing.assert_close(logits, target, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("q3", [False, True], ids=["qwen2_5_omni", "qwen3_omni"])
@pytest.mark.parametrize("audio", [False, True], ids=["video", "av"])
def test_cached_omni_generation_matches_single_rows(q3, audio):
    with torch.random.fork_rng(devices=[]):
        check(omni_batch, model_for(q3), q3, audio)


@pytest.mark.parametrize("q3", [False, True], ids=["qwen2_5_omni", "qwen3_omni"])
@pytest.mark.parametrize("embedded", [False, True], ids=["standalone", "av"])
def test_omni_thinker_backward_with_frozen_encoders(q3, embedded):
    """Check training with tiny real HF Thinkers and the same masks as evaluation."""
    with torch.random.fork_rng(devices=[]):
        thinker = model_for(q3).thinker.train()
        for encoder in (thinker.audio_tower, thinker.visual):
            encoder.requires_grad_(False)
        inputs = row(q3, 0, True)
        if not embedded:
            for key in ("video_grid_thw", "video_second_per_grid", "pixel_values_videos"):
                inputs.pop(key)
            ids = inputs["input_ids"]
            inputs["input_ids"] = ids[(ids != 5) & (ids != 6) & (ids != 7)].unsqueeze(0)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
        batch = omni_batch.collate_omni_inputs([inputs], 0)
        labels = batch["input_ids"].clone()
        labels[:, :-3] = -100
        out = thinker(**batch, use_audio_in_video=embedded, labels=labels, use_cache=False)
        assert torch.isfinite(out.loss)
        out.loss.backward()
        assert all(p.grad is None for enc in (thinker.audio_tower, thinker.visual) for p in enc.parameters())
        grads = [p.grad for p in thinker.model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().sum() > 0 for g in grads)
