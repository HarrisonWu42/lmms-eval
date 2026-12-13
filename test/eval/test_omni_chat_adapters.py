"""CPU contracts for Omni adapter dispatch. No model weights or downloads required."""

from types import SimpleNamespace

import pytest
import torch

from lmms_eval.models.chat._chat_base import ChatMixin
from lmms_eval.models.model_utils.omni_batch import generate_omni_rows
from lmms_eval.models.model_utils.qwen_omni_preprocess import (
    extract_media,
    move_inputs_to_device,
    warn_if_long_context_or_eager,
)
from lmms_eval.models.simple.qwen2_5_omni import _generation_kwargs, _media_kwargs


@pytest.mark.parametrize("batch", [False, True])
def test_chat_uses_own_task_callback_and_writes_one_final_answer(batch):
    cached, batches, singles = [], [], []

    class Backend(ChatMixin):
        batch_size, rank = 4, 1
        task_dict = {name: {"val": [name]} for name in "abcdef"}
        cache_hook = SimpleNamespace(add_partial=lambda op, key, value: cached.append((key, value)))

        def _infer_one(self, conversation, generation):
            text = conversation.messages[0].content[0].text
            singles.append(text)
            return text

    def infer_many(conversations, generation):
        batches.append(len(conversations))
        generation.clear()
        return [None if (text := c.messages[0].content[0].text) == "bB" else text for c in conversations]

    model = Backend()
    if batch:
        model._infer_batch = infer_many
    generation = {"max_new_tokens": 7}
    requests = []
    for task in "dbfeca":
        def callback(doc, suffix=task.upper()):
            return [{"role": "user", "content": [{"type": "text", "text": doc + suffix}]}]

        requests.append(SimpleNamespace(args=(task, callback, generation, 0, task, "val")))
    assert model.generate_until(requests) == [key + key.upper() for key in "dbfeca"]
    assert generation == {"max_new_tokens": 7}
    assert len(cached) == len(requests)
    assert all(key[0] + key[0].upper() == value and key[1] == generation for key, value in cached)
    assert batches == ([4, 2] if batch else [])
    assert singles == ["bB"] if batch else len(singles) == 6


def test_batch_bisection_never_retries_a_successful_sibling():
    calls = []

    def generate(rows, embedded):
        keys = [r["id"] for r in rows]
        calls.append(keys)
        if 3 in keys:
            raise torch.OutOfMemoryError("synthetic failed row")
        return keys

    rows = [({"id": i}, False) for i in range(4)]
    assert generate_omni_rows(rows, generate) == [0, 1, 2, None]
    assert calls.count([0, 1]) == 1 and [0] not in calls and [1] not in calls


def test_batch_retries_only_recoverable_errors():
    from lmms_eval.models.model_utils.omni_batch import collate_omni_inputs

    rows = [({"input_ids": torch.tensor([[i]]), "custom_clock": i}, False) for i in range(2)]
    calls = []

    def generate(inputs, embedded):
        calls.append(len(inputs))
        return [collate_omni_inputs(inputs, 0)["custom_clock"]]

    assert generate_omni_rows(rows, generate) == [0, 1]
    assert calls == [2, 1, 1]
    calls.clear()

    def fails_on_one(inputs, embedded):
        calls.append(len(inputs))
        if any(x["custom_clock"] == 1 for x in inputs):
            raise ValueError("one invalid row inside the model")
        return ["ok"]

    assert generate_omni_rows(rows, fails_on_one) == ["ok", ""]
    assert calls == [2, 1, 1]
    with pytest.raises(ValueError, match="positive"):
        _generation_kwargs({"thinker_num_beams": 0})
    with pytest.raises(ValueError, match="one answer"):
        _generation_kwargs({"thinker_num_return_sequences": 2})
    assert generate_omni_rows(rows, lambda inputs, flag: [inputs[0]["custom_clock"]]) == [0, 1]


def test_bad_rows_do_not_decode_twice_or_discard_valid_neighbors():
    from lmms_eval.models.simple.qwen2_5_omni import QwenOmniGeneration

    class Backend(QwenOmniGeneration):
        model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=4))
        context_policy = "error"

        def _prepare_omni_row(self, length, loader):
            visits.append(length)
            if not length:
                raise ValueError("unreadable")
            return {"input_ids": torch.ones((1, length))}, False

        def _generate_omni(self, inputs, embedded, gen_kwargs, *, checked=False):
            assert checked and len(inputs) == 2
            return [str(x["input_ids"].size(1)) for x in inputs]

    visits = []
    result = Backend()._omni_chunk([2, 0, 3], int, None, {"max_new_tokens": 1})
    assert visits == [2, 0, 3]
    assert result == ["2", "", "3"]
    with pytest.raises(ValueError, match="exceeds context"):
        Backend()._omni_chunk([2, 4], int, None, {"max_new_tokens": 1})


def test_qwen3_separates_visual_kinds_and_non_fa2_audio():
    calls = []

    def generate(rows, embedded):
        keys = [r["id"] for r in rows]
        calls.append(keys)
        return keys

    rows = [({"id": i, field: torch.ones(1)}, False)
            for i, field in enumerate(["video_grid_thw", "input_features", "image_grid_thw", "input_features", "video_grid_thw"])]
    assert generate_omni_rows(rows, generate, separate_visuals=True, isolate_audio=True) == list(range(5))
    assert calls == [[0, 4], [1], [2], [3]]


def test_media_typeerror_is_not_retried():
    calls = []

    def loader(messages, **kwargs):
        calls.append(kwargs)
        raise TypeError("internal decode error")

    with pytest.raises(TypeError, match="internal decode"):
        extract_media(loader, [], patch_size=16, return_video_kwargs=True)
    assert len(calls) == 1


def test_context_budget_is_effective_generation_plus_valid_tokens():
    args = _generation_kwargs({"max_gen_toks": 7, "max_new_tokens": 9, "thinker_max_new_tokens": 2})
    assert args["max_new_tokens"] == args["thinker_max_new_tokens"] == 2
    assert _generation_kwargs({"max_gen_toks": 7, "max_new_tokens": None})["thinker_max_new_tokens"] == 7
    warnings = []
    row = {"input_ids": torch.ones((1, 10)), "attention_mask": torch.tensor([[0] * 6 + [1] * 4])}
    cfg = SimpleNamespace(max_position_embeddings=6)
    logger = SimpleNamespace(warning=warnings.append)
    assert warn_if_long_context_or_eager(row, cfg, max_new_tokens=2, logger=logger) == 4
    assert not warnings
    warn_if_long_context_or_eager(row, cfg, max_new_tokens=3, logger=logger)
    assert len(warnings) == 1
    with pytest.raises(ValueError, match="exceeds context"):
        warn_if_long_context_or_eager(row, cfg, max_new_tokens=3, context_policy="error")


def test_media_limits_and_fp32_clocks():
    video, image = _media_kwargs(2., 128, 112896, 100352, 19267584)
    assert video == dict(fps=2., max_frames=128, min_pixels=100352, max_pixels=112896, total_pixels=19267584)
    assert image == dict(min_pixels=100352, max_pixels=112896)
    assert _media_kwargs(None, None, None, None) == ({}, {})
    row = {k: torch.tensor([2. / 3.]) for k in ("video_second_per_grid", "second_per_grid_ts", "input_features")}
    out = move_inputs_to_device(row, "cpu", torch.bfloat16)
    assert out["input_features"].dtype == torch.bfloat16
    for name in ("video_second_per_grid", "second_per_grid_ts"):
        assert out[name].dtype == torch.float32 and out[name].item() == pytest.approx(2. / 3.)


@pytest.mark.parametrize("task", ["daily", "lv", "omnivideo"])
def test_qwen3_task_grid_alignment_preserves_frame_count_and_fps(monkeypatch, task):
    """Use real Transformers vision and placeholder processors, with no checkpoint or GPU."""
    import qwen_omni_utils
    from transformers import Qwen2VLVideoProcessor, Qwen3OmniMoeProcessor

    from lmms_eval.tasks.omnispeed_daily_omni import run as daily
    from lmms_eval.tasks.omnispeed_lvomnibench import model as lv
    from lmms_eval.tasks.omnispeed_omnivideobench import model as ov

    class Tokenizer:
        init_kwargs = {}
        eos_token_id = 2

        def __call__(self, text, **kwargs):
            return {"input_ids": torch.ones(1, text[0].count("<video>"), dtype=torch.long)}

    processor = Qwen3OmniMoeProcessor.__new__(Qwen3OmniMoeProcessor)
    processor.video_processor = Qwen2VLVideoProcessor(patch_size=16, merge_size=2)
    processor.image_processor = SimpleNamespace(patch_size=16, merge_size=2)
    processor.feature_extractor = None
    processor.tokenizer = Tokenizer()
    processor.audio_token, processor.image_token, processor.video_token = "<audio>", "<image>", "<video>"
    processor.apply_chat_template = lambda *args, **kwargs: "<video>"
    processor.batch_decode = lambda *args, **kwargs: ["B"]

    def media(*args, **kwargs):
        if task != "omnivideo":
            assert kwargs["image_patch_size"] == 16
        # A legacy loader can still return 13 * 28, not a multiple of 16 * 2.
        return None, None, [torch.zeros(4, 3, 364, 364, dtype=torch.uint8)], {"fps": [4.0]}

    calls = []

    def generate(**inputs):
        calls.append(inputs)
        return SimpleNamespace(sequences=inputs["input_ids"])

    core = SimpleNamespace(generate=generate, dtype=torch.float32, device="cpu")
    monkeypatch.setattr(qwen_omni_utils, "process_mm_info", media)
    if task == "daily":
        assert daily.generate_answer(core, processor, [], 10, qwen3=True) == "B"
    elif task == "lv":
        runner = SimpleNamespace(processor=processor, model=core, use_audio_in_video=False,
                                 max_num_frames=None, fps=None, model_family="qwen3_omni")
        monkeypatch.setattr(lv.utils, "build_conversation", lambda doc: [{}, {"content": [{}]}])
        assert lv.OfficialLVOmniBench._generate_response(runner, {}, "test.mp4", {}) == "B"
    else:
        monkeypatch.setattr(ov, "process_mm_info", media)
        inputs, embedded = ov.process_multimedia_input([], processor, False, model_family="qwen3_omni")
        ov.generate_model_response(core, inputs, embedded, model_family="qwen3_omni")

    assert len(calls) == 1
    inputs = calls[0]
    frames, height, width = inputs["video_grid_thw"][0].tolist()
    assert frames == 2 and height % 2 == width % 2 == 0
    assert inputs["input_ids"].shape[1] == frames * height * width // 4
    assert inputs["video_second_per_grid"].tolist() == [0.5]


@pytest.mark.parametrize("chat", [False, True])
@pytest.mark.parametrize("batch_size", [1, 2])
def test_strict_context_and_dataset_errors_stop_before_caching(chat, batch_size):
    from lmms_eval.models.chat import qwen2_5_omni as chat_adapter
    from lmms_eval.models.simple import qwen2_5_omni as simple
    from lmms_eval.tasks.omnispeed_video_holmes.utils import MediaDirectoryNotFoundError

    backend = object.__new__((chat_adapter if chat else simple).Qwen2_5_Omni)
    backend._model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=2))
    backend._tokenizer = SimpleNamespace(encode=lambda _: [1, 2])
    backend._rank = 1
    backend.batch_size_per_gpu = batch_size
    backend.context_policy = "error"
    backend.task_dict = {"t": {"val": [1, 2]}}
    backend.system_prompt = "sys"
    backend._prepare_omni_row = lambda *_: ({"input_ids": torch.tensor([[1, 2]])}, False)
    cached = []
    backend.cache_hook = SimpleNamespace(add_partial=lambda *args: cached.append(args))

    def requests(fn):
        generation = {"max_new_tokens": 1}
        pair = (fn, generation) if chat else (generation, fn)
        return [SimpleNamespace(args=(str(i), *pair, i, "t", "val")) for i in range(batch_size)]

    with pytest.raises(ValueError, match="exceeds context"):
        backend.generate_until(requests(lambda _: []))

    def missing(doc):
        raise MediaDirectoryNotFoundError("missing videos")

    with pytest.raises(MediaDirectoryNotFoundError):
        backend.generate_until(requests(missing))
    assert cached == []


def test_sampling_falls_back_on_none_and_drops_disabled_controls():
    args = _generation_kwargs({"temperature": 0.3, "thinker_temperature": None, "thinker_do_sample": None})
    assert args["thinker_do_sample"] and args["temperature"] == 0.3
    args = _generation_kwargs({"do_sample": True, "thinker_do_sample": False, "thinker_temperature": 0.7})
    assert not args["do_sample"] and "thinker_temperature" not in args
    assert _generation_kwargs({"thinker_num_beams": 3, "num_beams": 2})["num_beams"] == 3


@pytest.mark.parametrize("qwen3", [False, True])
def test_custom_loader_decodes_audio_paths_and_audio_decoders_once(monkeypatch, tmp_path, qwen3):
    import numpy as np
    import soundfile as sf
    from lmms_eval.models.simple import qwen2_5_omni as simple

    class AudioDecoder:
        count = 0

        def get_all_samples(self):
            self.count += 1
            return SimpleNamespace(data=torch.ones(2, 16000), sample_rate=16000)

    loader_calls = []
    monkeypatch.setattr(simple, "probe_video_duration", lambda _: 2.0)

    def video(path, num_frm, fps):
        loader_calls.append((path, num_frm, fps))
        return np.zeros((4, 112, 112, 3), dtype=np.uint8)

    monkeypatch.setattr(simple, "read_video", video)
    path = tmp_path / "tone.wav"
    sf.write(path, np.zeros(8000), 8000)
    decoder = AudioDecoder()
    backend = simple.QwenOmniGeneration()
    backend.processor = SimpleNamespace(apply_chat_template=lambda *a, **k: "template")
    backend.model = SimpleNamespace()
    backend._qwen3_omni = qwen3
    backend.use_audio_in_video = False
    backend.max_num_frames = None
    backend.use_custom_video_loader = True
    captured = []

    def capture(processor, text, audios, images, videos, *args, **kwargs):
        captured.extend(audios)
        return {}

    monkeypatch.setattr(simple, "call_omni_processor", capture)
    monkeypatch.setattr(simple, "process_qwen25_row", capture)
    parts = [dict(type="video", video={"video": "v.mp4", "fps": 2}),
             dict(type="audio", audio=path.as_uri()), dict(type="audio", audio=decoder)]
    backend._prepare_omni_row([dict(role="user", content=parts)], None)
    assert decoder.count == 1 and loader_calls == [("v.mp4", 128 if qwen3 else 768, 2)]
    assert [a.shape for a in captured] == [(16000,), (16000,)]
    assert np.all(captured[0] == 0) and np.all(captured[1] == 1)
