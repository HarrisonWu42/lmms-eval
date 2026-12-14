"""Official-protocol regressions; optional upstream source enables oracle checks."""

import ast
import hashlib
import json
import math
import os
import random
import re
import string
import subprocess
import sys
import traceback
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.tasks.omnispeed_omnivideobench import model, run, utils

TASK_DIR = Path(__file__).parent


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNIVIDEOBENCH_VIDEO_DIR", raising=False)
    monkeypatch.delenv("OMNIVIDEOBENCH_MAX_DURATION", raising=False)
    return {
        "video": "videos/video_1.mp4", "question": "Which sound?", "options": ["A.Dog", "B.Bird", "C.Cat", "D.Car"],
        "correct_option": "C", "answer": "Cat", "duration": "00:10", "video_type": "Vlog",
        "question_type": "perception", "audio_type": "Speech", "media_root": str(tmp_path),
    }


def prepare_video(doc):
    path = Path(utils.video_path(doc))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def request(index, *, repeats=1, simple=False, **generation):
    middle = (generation, utils.doc_to_visual) if simple else (utils.doc_to_messages, generation)
    return Instance(
        request_type="generate_until", idx=0,
        arguments=(f"context-{index}", *middle, index, utils.TASK_NAME, "test"),
        metadata={"task": utils.TASK_NAME, "doc_id": index, "repeats": repeats},
    )


def engine(rows):
    obj = model.OfficialOmniVideoBench.__new__(model.OfficialOmniVideoBench)
    lmms.__init__(obj)
    obj._rank = 1
    obj.model = SimpleNamespace(device="cpu", dtype=torch.bfloat16)
    obj.processor = SimpleNamespace(tokenizer=SimpleNamespace(eos_token_id=9), batch_decode=lambda outputs, **kwargs: outputs)
    obj.task_dict = {utils.TASK_NAME: {"test": rows}}
    return obj


@pytest.mark.parametrize("raw,normalized", [
    ("C", "c"), ("c", "c"), ("C.", "c"), ("C. explanation", "c"), ("(C)", "c"),
    (r"\boxed{C}", "c"), ("/box{C}", "c"), ("Answer: C", "answer c"),
    ("Final answer: C", "final answer c"), ("<answer>C</answer>", "answercanswer"),
    ("assistant\nC", "c"), ("assistant A assistant C", "c"), ("", ""), ("  ", ""),
])
def test_official_answer_formats(raw, normalized):
    assert utils.clean_text(utils.extract_model_answer(raw, "PROMPT")) == normalized


def test_failure_prefix_denominator_and_unmarked_outputs(doc):
    answers = ["C", "", "Answer: C", "Video file not found.", "Error: RuntimeError - fail", "Error: a model refusal"]
    records = [utils.process_results(doc, [utils.encode_result(answer)]) for answer in answers]
    assert utils.aggregate_accuracy([r["omnivideobench_perception_score"] for r in records]) == pytest.approx(100 / 3)
    assert sum(r["evaluated_count"] for r in records) == sum(r["excluded_count"] for r in records) == 3
    assert math.isnan(utils.aggregate_accuracy([records[-1]["omnivideobench_perception_score"]]))
    assert math.isnan(utils.aggregate_accuracy([]))
    assert utils.process_results(doc, [utils.encode_result("error: lowercase")])["evaluated_count"] == 1
    for outputs in ([], [None], ["C"]):
        with pytest.raises(ValueError, match="failure-aware"):
            utils.process_results(doc, outputs)


@pytest.mark.parametrize("include_excluded", [False, True])
def test_task_output_stderr_uses_only_valid_video_clusters(doc, monkeypatch, include_excluded):
    from lmms_eval import utils as framework_utils
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(TASK_DIR / "omnispeed_omnivideobench.yaml"))
    aggregation = {entry["metric"]: entry["aggregation"] for entry in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    expected_blocks = {}
    audio_types = (("Speech", "audio_speech"), ("Sound", "audio_sound"), ("Music", "audio_music"))
    durations = ((60, "dur_0_1m"), (300, "dur_1_5m"), (600, "dur_5_10m"), (601, "dur_10_30m"))
    for block in range(12):
        audio_type, audio_metric = audio_types[block % 3]
        seconds, duration_metric = durations[block % 4]
        for metric in ("omnivideobench_perception_score", audio_metric, duration_metric):
            expected_blocks[metric] = expected_blocks.get(metric, 0) + 1
        # Two questions on one video, one on another: scores [1, 0, 1].
        answers = ["C", "A", "C"]
        if include_excluded:
            answers += ["Error: OOM", "Video file not found."]
        for index, answer in enumerate(answers):
            # Exclusions exercise both a valid cluster and a failed-only cluster.
            video = f"block-{block}-video-{index // 2 if index < 3 else (0 if index == 3 else 'failed')}"
            row = {**doc, "video": video, "audio_type": audio_type, "duration_seconds": seconds}
            metrics = utils.process_results(row, [utils.encode_result(answer)])
            for metric, value in metrics.items():
                output.sample_metrics[(metric, "none")].append(value)
                if isinstance(value, dict):
                    assert value["video"] == video
                    assert ("score" not in value) is (index >= 3 and metric != "accuracy_all")
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    assert output.agg_metrics["accuracy_all,none"] == pytest.approx(40 if include_excluded else 200 / 3)
    assert math.isfinite(output.agg_metrics["accuracy_all_stderr_clustered,none"])
    assert output.agg_metrics["evaluated_count,none"] == 36
    assert output.agg_metrics["excluded_count,none"] == (24 if include_excluded else 0)
    assert set(expected_blocks) == set(utils.SLICE_METRICS) | {"omnivideobench_perception_score"}
    for metric, blocks in expected_blocks.items():
        n = 3 * blocks
        # Each paired cluster contributes 2 * (1/3) * (-2/3) = -4/9;
        # singleton clusters add no cross term to the CLT variance.
        clt_variance = 2 / (9 * (n - 1))
        clustered_variance = clt_variance - 4 / (27 * n)
        assert output.agg_metrics[f"{metric},none"] == pytest.approx(200 / 3)
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == pytest.approx(math.sqrt(clt_variance))
        assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == pytest.approx(math.sqrt(clustered_variance))


def test_task_output_all_excluded_has_nan_metrics_and_no_stderr(doc, monkeypatch):
    from lmms_eval import utils as framework_utils
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(TASK_DIR / "omnispeed_omnivideobench.yaml"))
    aggregation = {entry["metric"]: entry["aggregation"] for entry in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    for index, answer in enumerate(("Error: OOM", "Video file not found.")):
        metrics = utils.process_results({**doc, "video": f"failed-{index}"}, [utils.encode_result(answer)])
        for metric, value in metrics.items():
            if isinstance(value, dict):
                assert ("score" not in value) is (metric != "accuracy_all")
                output.sample_metrics[(metric, "none")].append(value)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    for metric, _ in output.sample_metrics:
        if metric == "accuracy_all":
            assert output.agg_metrics[f"{metric},none"] == 0
            assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == 0
            continue
        assert math.isnan(output.agg_metrics[f"{metric},none"])
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == "N/A"
        assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == "N/A"


def test_flat_nested_order_duration_and_paths(doc, tmp_path, monkeypatch):
    from datasets import Dataset

    nested = {key: doc[key] for key in ("video", "duration", "video_type")}
    nested["questions"] = [{key: doc[key] for key in ("question", "options", "correct_option", "question_type", "audio_type")},
                           {"question": "Second?", "options": ["A.One", "B.Two"], "correct_option": "B"}]
    result = utils.process_docs(Dataset.from_list([nested]), {"data_dir": str(tmp_path)})
    assert result["question"] == ["Which sound?", "Second?"]
    assert result["correct_option"] == ["C", "B"]
    rows = [{**doc, "duration": time} for time in ("99:59", "100:00", "100:01")]
    filtered = utils.process_docs(Dataset.from_list(rows), {"data_dir": str(tmp_path)})
    assert len(filtered) == 1 and filtered[0]["duration_seconds"] == 5999
    monkeypatch.setenv("OMNIVIDEOBENCH_MAX_DURATION", "10")
    with pytest.raises(ValueError, match="No OmniVideoBench"):
        utils.process_docs(Dataset.from_list([doc]), {"data_dir": str(tmp_path)})
    for name in ("video_1", "video_1.mp4", "videos/video_1.mp4"):
        assert utils.video_path({**doc, "video": name}) == str(tmp_path / "videos/video_1.mp4")
    monkeypatch.setenv("OMNIVIDEOBENCH_VIDEO_DIR", str(tmp_path / "override"))
    assert utils.video_path(doc) == str(tmp_path / "override/video_1.mp4")
    with pytest.raises(ValueError):
        utils.convert_duration_to_seconds("01:20:30")  # Preserve the official loader's restriction.


def test_pinned_preprocessing_hashes():
    metadata = json.loads((TASK_DIR / "official/UPSTREAM.json").read_text())
    assert metadata["revision"] == "fb7a5603bad0c08e28754a670001f04b45983ce3"
    for name, info in metadata["files"].items():
        assert hashlib.sha256((TASK_DIR / "official" / name).read_bytes()).hexdigest() == info["sha256"]


class Inputs(dict):
    def __init__(self):
        super().__init__(input_ids=torch.tensor([[1, 2, 3]]))
        self.moves = []

    def to(self, arg):
        self.moves.append(arg)
        return self


def test_generation_call_preserves_sampling_and_talker():
    calls = []
    speech = object()
    tensor = torch.tensor([[1, 2, 3, 4]])

    def generate(**kwargs):
        assert not torch.is_grad_enabled()
        calls.append(kwargs)
        return tensor, speech

    core = SimpleNamespace(device="cpu", dtype=torch.bfloat16, generate=generate)
    inputs = Inputs()
    output, audio = model.generate_model_response(core, inputs, True)
    assert output is tensor and audio is speech
    # Never cast the entire BatchFeature, which also contains FP32 timing.
    assert not inputs.moves
    assert calls[0]["input_ids"].device.type == "cpu" and calls[0]["input_ids"].dtype == torch.long
    assert set(calls[0]) == {"input_ids", "use_audio_in_video", "max_new_tokens", "temperature", "do_sample"}
    assert {key: calls[0][key] for key in utils.GENERATION} == utils.GENERATION
    assert calls[0]["use_audio_in_video"] is True


def test_multimedia_inputs_and_official_list_length_guard(doc, monkeypatch):
    conversation = utils.build_conversation(doc)
    clips = list(range(300))
    seen = {}

    def mm(messages, **kwargs):
        assert messages == conversation and kwargs == {"use_audio_in_video": True}
        return "AUDIO", None, clips

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"add_generation_prompt": True, "tokenize": False}
            return "PROMPT"

        def __call__(self, **kwargs):
            seen.update(kwargs)
            return Inputs()

    monkeypatch.setattr(model, "process_mm_info", mm)
    inputs, use_audio = model.process_multimedia_input(conversation, Processor(), forward_video_fps=False)
    assert use_audio is True and isinstance(inputs, Inputs)
    assert seen["videos"] == [clips[int(i * 300 / 256)] for i in range(256)]
    assert "fps" not in seen
    assert seen["audio"] == "AUDIO" and seen["use_audio_in_video"] is True


def test_loader_seed_precision_and_no_talker_disable(monkeypatch):
    events = []
    core = SimpleNamespace(device="cpu")
    processor = SimpleNamespace(tokenizer=object())

    def load_model(name, **kwargs):
        events.append(("model", name, kwargs))
        return core

    fake = SimpleNamespace(
        Qwen2_5OmniForConditionalGeneration=SimpleNamespace(from_pretrained=load_model),
        Qwen2_5OmniProcessor=SimpleNamespace(from_pretrained=lambda name: processor),
    )
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setattr(model, "set_seed", lambda seed: events.append(("seed", seed)))
    monkeypatch.setitem(sys.modules, "transformers", fake)
    obj = model.OfficialOmniVideoBench(pretrained="weights")
    assert obj.model is core and obj.processor is processor
    assert events == [("seed", 42), ("model", "weights", {
        "torch_dtype": torch.bfloat16, "device_map": "auto", "attn_implementation": "flash_attention_2",
    })]
    assert obj.is_simple is False and obj.world_size == 1
    assert obj._model is core and obj.tokenizer is processor.tokenizer and obj.batch_size_per_gpu == 1


def test_scoped_runner_allows_omnispeed_passthrough(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []
    wrapper = object()

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        # The wrapper resolves its base model while the scoped patch is active.
        assert models.get_model("qwen2_5_omni", force_simple=True) is model.OfficialOmniVideoBench
        return wrapper

    def cli():
        assert models.get_model("omnispeed", True) is wrapper
        assert models.get_model("omnispeed_vlm") is wrapper
        assert models.get_model("qwen2_5_omni_chat") is model.OfficialOmniVideoBench
        assert models.get_model("qwen3_omni") is model.OfficialOmniVideoBenchQwen3
        assert models.get_model("qwen3_omni_chat") is model.OfficialOmniVideoBenchQwen3

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original
    assert calls == [("omnispeed", True), ("omnispeed_vlm", False)]


def test_doc_to_text_normalizes_stringified_options(doc, tmp_path):
    from datasets import Dataset

    stringified = {**doc, "options": repr(doc["options"])}
    assert utils.doc_to_text(stringified) == utils.doc_to_text(doc)
    normalized = utils.process_docs(Dataset.from_list([stringified]), {"data_dir": str(tmp_path)})
    assert normalized[0]["options"] == doc["options"]
    assert utils._normalize_options("A.Dog\nB.Bird") == ["A.Dog", "B.Bird"]


def test_breakdown_metrics_audio_duration_task_and_video_type(doc):
    messages = []
    sink = utils.eval_logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        records = []
        for index in range(13):
            row = {**doc, "audio_type": ("Speech", "Sound", "Music")[index % 3],
                   "duration_seconds": (60, 300, 600, 601)[index % 4],
                   "question_type": f"task-{index}", "video_type": f"video-{index % 8}"}
            for answer in ("C", "A", "Error: OOM", "Video file not found."):
                result = utils.process_results(row, [utils.encode_result(answer)])
                record = result["omnivideobench_perception_score"]
                expected = {metric for metric, (field, value) in utils.SLICE_METRICS.items() if record[field] == value}
                assert set(result) == expected | {"accuracy_all", "omnivideobench_perception_score", "evaluated_count", "excluded_count"}
                assert len(expected) == 2
                records.append(record)
        assert utils.aggregate_accuracy(records) == 50
        for metric in utils.SLICE_METRICS:
            aggregate = getattr(utils, "aggregate_" + metric)
            assert aggregate(records) == 50
            assert math.isnan(aggregate([r for r in records if r["excluded"]]))
        assert [utils.duration_bucket(value) for value in (60, 61, 300, 301, 600, 601)] == [
            "(0,1]min", "(1,5]min", "(1,5]min", "(5,10]min", "(5,10]min", "(10,30]min"]
        logs = "\n".join(messages)
        for field in ("audio_type", "duration_bucket", "question_type", "video_type"):
            for value in {record[field] for record in records}:
                assert f"{field}={value}:" in logs
    finally:
        utils.eval_logger.remove(sink)


@pytest.mark.parametrize("tensor_only", [False, True])
def test_disable_talker_opt_in_passes_return_audio_false(monkeypatch, tensor_only):
    calls, disabled = [], []
    tensor = torch.tensor([[1, 2, 3, 4]])
    core = SimpleNamespace(device="cpu", dtype=torch.bfloat16,
                           disable_talker=lambda: disabled.append(True),
                           generate=lambda **kw: calls.append(kw) or (tensor if tensor_only else (tensor, None)))
    processor = SimpleNamespace(tokenizer=object())
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen2_5OmniForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **kw: core),
        Qwen2_5OmniProcessor=SimpleNamespace(from_pretrained=lambda *a: processor)))
    obj = model.OfficialOmniVideoBench(disable_talker="yes")
    assert disabled == [True] and obj.disable_talker is True
    text, audio = model.generate_model_response(obj.model, Inputs(), True, disable_talker=obj.disable_talker)
    assert text is tensor and audio is None and calls[0]["return_audio"] is False
    assert model._parse_bool("false") is False


def test_strict_rng_opt_out_uses_rank_local_device(monkeypatch):
    placements = []
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setitem(sys.modules, "accelerate", SimpleNamespace(
        Accelerator=lambda: SimpleNamespace(process_index=1, num_processes=2, device="cuda:1")))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen2_5OmniForConditionalGeneration=SimpleNamespace(from_pretrained=lambda *a, **kw: placements.append(kw["device_map"]) or object()),
        Qwen2_5OmniProcessor=SimpleNamespace(from_pretrained=lambda *a: SimpleNamespace(tokenizer=object()))))
    obj = model.OfficialOmniVideoBench(strict_rng="false", disable_talker="no")
    assert obj.rank == 1 and obj.world_size == 2 and placements == ["cuda:1"]


@pytest.mark.parametrize("kwargs,world", [({"batch_size": 2}, "1"), ({}, "2")])
def test_parallel_settings_rejected(kwargs, world, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", world)
    with pytest.raises(ValueError, match="one process"):
        model.OfficialOmniVideoBench(**kwargs)


def test_order_failures_and_failed_input_lifetime(doc, monkeypatch):
    prepare_video(doc)
    rows = [{**doc, "video": "missing"}, doc, doc, doc]
    inputs_refs = []
    calls = []

    def preprocess(*args):
        assert all(ref() is None for ref in inputs_refs)
        inputs = Inputs()
        inputs_refs.append(weakref.ref(inputs))
        return inputs, True

    def generate(*args):
        calls.append(len(calls))
        if len(calls) == 1:
            raise RuntimeError("decode/generate failure")
        return (["" if len(calls) == 2 else "assistant\nC"], object())

    monkeypatch.setattr(model, "process_multimedia_input", preprocess)
    monkeypatch.setattr(model, "generate_model_response", generate)
    obj = engine(rows)
    outputs = obj.generate_until([request(i, simple=bool(i % 2)) for i in range(4)])
    records = [utils.process_results(row, [out])["omnivideobench_perception_score"] for row, out in zip(rows, outputs)]
    assert [row["excluded"] for row in records] == [True, True, False, False]
    assert utils.aggregate_accuracy(records) == 50
    assert len(calls) == 3 and obj.generate_until([]) == []
    assert all(ref() is None for ref in inputs_refs)
    with pytest.raises(ValueError, match="generation"):
        obj.generate_until([request(0, do_sample=False)])
    with pytest.raises(ValueError, match="one sampled"):
        obj.generate_until([request(0, repeats=2)])
    with pytest.raises(ValueError, match="only"):
        obj.generate_until([SimpleNamespace(task_name="other")])


def test_user_interrupts_propagate(doc, monkeypatch):
    prepare_video(doc)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "process_multimedia_input", interrupt)
    with pytest.raises(KeyboardInterrupt):
        engine([doc]).generate_until([request(0)])


def test_active_frame_sampler_and_resize(monkeypatch):
    from lmms_eval.tasks.omnispeed_omnivideobench.official import vision_process as vision

    assert vision.fetch_video.__code__.co_firstlineno > 400  # The second definition is active.
    assert vision.VIDEO_READER_BACKENDS["torchvision"] is vision._read_video_torchcodec
    assert vision.smart_nframes({}, 300, 30) == 20  # Not the overwritten hard-coded 120 path.
    assert vision.smart_nframes({}, 9000, 30) == 120
    assert vision.smart_nframes({}, 30, 30) == 4
    seen = []

    class Reader:
        def __init__(self, path):
            pass

        def __len__(self):
            return 300

        def get_avg_fps(self):
            return 30

        def get_batch(self, indices):
            seen.append(indices)
            pixels = np.broadcast_to(np.array(indices, dtype=np.uint16)[:, None, None, None] % 256, (len(indices), 28, 28, 3)).astype(np.uint8)
            return SimpleNamespace(asnumpy=lambda: pixels)

    monkeypatch.setitem(sys.modules, "decord", SimpleNamespace(VideoReader=Reader))
    monkeypatch.setattr(vision, "get_video_reader_backend", lambda: "decord")
    frames, fps = vision.fetch_video({"video": "synthetic", "min_pixels": 784, "max_pixels": 784}, return_video_sample_fps=True)
    assert seen == [torch.linspace(0, 299, 20).round().long().tolist()]
    assert frames.shape == (20, 3, 28, 28) and frames.dtype == torch.float32 and fps == 2


def test_actual_audio_track_and_silent_video(tmp_path):
    from lmms_eval.tasks.omnispeed_omnivideobench.official import audio_process

    sound = tmp_path / "audio.mp4"
    silent = tmp_path / "silent.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=size=32x32:rate=10",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000", "-t", "1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(sound),
    ], check=True, capture_output=True)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(sound), "-c:v", "copy", "-an", str(silent)], check=True, capture_output=True)
    messages = [{"role": "user", "content": [{"type": "video", "video": str(sound)}]}]
    waveform = audio_process.process_audio_info(messages, True)[0]
    assert waveform.ndim == 1 and 16000 <= len(waveform) <= 17000 and waveform.std() > 0.01
    assert audio_process.process_audio_info(messages, False) is None
    messages[0]["content"][0]["video"] = str(silent)
    with pytest.raises(AssertionError, match="audio track"):
        audio_process.process_audio_info(messages, True)


def test_scoped_runner(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    original = models.get_model

    def cli():
        assert models.get_model("qwen2_5_omni") is model.OfficialOmniVideoBench
        assert models.get_model("qwen2_5_omni_chat") is model.OfficialOmniVideoBench
        assert models.get_model("qwen3_omni") is model.OfficialOmniVideoBenchQwen3
        assert models.get_model("qwen3_omni_chat") is model.OfficialOmniVideoBenchQwen3
        with pytest.raises(ValueError, match="Qwen2.5"):
            models.get_model("other")

    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original


def test_real_framework_evaluation(doc, tmp_path, monkeypatch):
    from datasets import Dataset
    from lmms_eval import evaluator, utils as framework_utils
    from lmms_eval.api.task import ConfigurableMessagesTask
    from lmms_eval.tasks import TaskManager

    root = tmp_path / "OmniVideoBench"; root.mkdir()
    rows = [{**doc, "video": name} for name in ["video_1", "missing", "video_2", "video_3"]]
    Dataset.from_list(rows).to_parquet(root / "data.parquet")
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    config = framework_utils.load_yaml_config(str(TASK_DIR / "omnispeed_omnivideobench.yaml"))
    config["dataset_kwargs"]["cache_dir"] = str(tmp_path / "cache")
    manager = TaskManager(include_defaults=False, include_path=str(TASK_DIR))
    assert utils.TASK_NAME in manager.all_tasks and "omnivideobench" not in manager.all_tasks
    task = ConfigurableMessagesTask(config=config)
    rows = list(task.test_docs())
    for row in [rows[0], rows[2], rows[3]]:
        prepare_video(row)
    outputs = iter(["assistant\nC", "assistant\n", "assistant\nError: model refusal"])
    monkeypatch.setattr(model, "process_multimedia_input", lambda *args: (Inputs(), True))
    monkeypatch.setattr(model, "generate_model_response", lambda *args: ([next(outputs)], object()))
    obj = engine(rows)
    obj.clean = lambda: None
    task.set_fewshot_seed(0)
    result = evaluator.evaluate(lm=obj, task_dict={utils.TASK_NAME: task}, bootstrap_iters=0, log_samples=True)
    score = result["results"][utils.TASK_NAME]
    assert score["omnivideobench_perception_score,none"] == 50
    assert score["evaluated_count,none"] == score["excluded_count,none"] == 2
    assert len(result["samples"][utils.TASK_NAME]) == 4


@pytest.fixture
def official():
    directory = os.environ.get("OMNIVIDEOBENCH_OFFICIAL_DIR")
    if not directory:
        pytest.skip("Set OMNIVIDEOBENCH_OFFICIAL_DIR for differential checks")
    ns = dict(torch=torch, json=json, os=os, string=string, re=re, random=random, np=np, traceback=traceback, sys=sys)
    for relative in ["utils/utils.py", "eval/qwenomni_eval.py"]:
        path = Path(directory) / relative
        tree = ast.parse(path.read_text())
        functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), ns)
    return ns


def test_official_prompt_and_answer_oracle(official, doc):
    conversation, prompt = official["build_conversation"](utils.video_path(doc), doc["question"], doc["options"])
    assert utils.build_conversation(doc) == conversation and utils.doc_to_text(doc) == prompt
    rng = random.Random(2026)
    corpus = [prefix + letter + suffix for prefix in ["", "assistant\n", "Answer: ", r"\boxed{", "/box{"] for letter in "ABCDabcd" for suffix in ["", ". explanation", "}"]]
    corpus += ["".join(rng.choices(string.ascii_letters + " {}<>.:\n", k=rng.randrange(100))) for _ in range(5000)]
    for response in corpus:
        ours = utils.extract_model_answer(response, prompt)
        expected = official["extract_model_answer"](response, prompt)
        assert ours == expected and utils.clean_text(ours) == official["clean_text"](expected)


def test_official_generation_and_seed_oracle(official):
    calls = []
    core = SimpleNamespace(device="cpu", dtype=torch.bfloat16, generate=lambda **kwargs: calls.append(kwargs) or ("text", "audio"))
    local_inputs, official_inputs = Inputs(), Inputs()
    assert model.generate_model_response(core, local_inputs, True) == ("text", "audio")
    assert official["generate_model_response"](core, official_inputs, True) == ("text", "audio")
    # The local adapter moves tensors individually to preserve FP32 timing.
    assert not local_inputs.moves
    assert official_inputs.moves == [core.device, core.dtype]
    assert calls[0]["input_ids"].device.type == "cpu" and calls[0]["input_ids"].dtype == torch.long
    assert calls[0].keys() == calls[1].keys()
    for key in calls[0]:
        assert torch.equal(calls[0][key], calls[1][key]) if key == "input_ids" else calls[0][key] == calls[1][key]
    snapshots = []
    for seed in [model.set_seed, official["set_seed"]]:
        seed(42)
        snapshots.append((random.random(), np.random.random(), torch.rand(1).item()))
    assert snapshots[0] == snapshots[1]


def test_official_per_question_and_denominator_oracle(official, doc, monkeypatch):
    prepare_video(doc)
    cases = ["assistant\nC", "assistant\n", "assistant\nAnswer: C", "assistant\nError: model refusal", RuntimeError("failure")]
    actual, expected = [], []
    for case in cases:
        def generate(*args):
            if isinstance(case, Exception):
                raise case
            return [case], object()

        monkeypatch.setattr(model, "process_multimedia_input", lambda *args: (Inputs(), True))
        monkeypatch.setattr(model, "generate_model_response", generate)
        official["process_multimedia_input"] = model.process_multimedia_input
        official["generate_model_response"] = generate
        obj = engine([doc])
        response = obj.generate_until([request(0)])[0]
        actual.append(utils.process_results(doc, [response])["omnivideobench_perception_score"])
        qa = {"video_path": utils.video_path(doc), "question": doc["question"], "options": doc["options"], "answer": doc["correct_option"], "duration": 10}
        result, skipped = official["process_single_qa_pair"](qa, obj.model, obj.processor, set())
        assert not skipped
        expected.append(result)
        assert actual[-1]["model_answer"] == result["model_answer"]
        assert bool(actual[-1].get("score", 0)) == result["is_correct"]
    valid = [r for r in expected if not r["model_answer"].startswith(("Video file not found", "Error:"))]
    assert utils.aggregate_accuracy(actual) == 100 * sum(r["is_correct"] for r in valid) / len(valid)


@pytest.mark.parametrize("value", [False, 0, "false", "0"])
def test_visual_only_requires_explicit_opt_in(monkeypatch, value):
    monkeypatch.delenv("ALLOW_VISUAL_ONLY", raising=False)
    with pytest.raises(ValueError, match="ALLOW_VISUAL_ONLY"):
        model.OfficialOmniVideoBench(use_audio_in_video=value)


def test_accuracy_all_includes_failures(doc):
    good = utils.process_results(doc, [utils.encode_result("C")])
    failed = utils.process_results(doc, [utils.encode_result("Error: OOM")])
    assert utils.aggregate_accuracy([good['omnivideobench_perception_score'], failed['omnivideobench_perception_score']]) == 100
    assert utils.aggregate_accuracy_all([good["accuracy_all"], failed["accuracy_all"]]) == 50
    assert failed["accuracy_all"]["score"] == 0


@pytest.mark.parametrize("disable_talker", [False, True])
def test_qwen3_generation_and_eos(disable_talker):
    calls = []
    ids = torch.tensor([[1, 2]])
    core = SimpleNamespace(device="cpu", dtype=torch.float32,
                           generate=lambda **kwargs: calls.append(kwargs) or (SimpleNamespace(sequences=ids), None))
    text, audio = model.generate_model_response(core, Inputs(), True, disable_talker, "qwen3_omni", 9)
    assert text is ids and audio is None
    assert calls[0]["thinker_max_new_tokens"] == 1024
    assert calls[0]["thinker_do_sample"] is True
    assert calls[0]["thinker_temperature"] == 0.7
    assert calls[0]["thinker_eos_token_id"] == 9
    assert ("return_audio" in calls[0]) is disable_talker


@pytest.mark.parametrize("audio", [None, True, "true", False, 0, "false"])
@pytest.mark.parametrize("disable", [False, True])
def test_qwen3_loader_and_audio_ablation(monkeypatch, audio, disable):
    calls, disabled = [], []
    core = SimpleNamespace(disable_talker=lambda: disabled.append(True))
    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: calls.append((args, kwargs)) or core)
    processor = SimpleNamespace(tokenizer=object())
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen3OmniMoeForConditionalGeneration=loader,
        Qwen3OmniMoeProcessor=SimpleNamespace(from_pretrained=lambda *args: processor)))
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("ALLOW_VISUAL_ONLY", "1")
    obj = model.OfficialOmniVideoBenchQwen3(use_audio_in_video=audio, disable_talker=disable, forward_video_fps="false")
    assert obj.use_audio_in_video is (audio in (None, True, "true"))
    assert obj.forward_video_fps is False
    assert calls[0][0] == ("Qwen/Qwen3-Omni-30B-A3B-Instruct",)
    assert calls[0][1]["torch_dtype"] == "auto"
    assert disabled == ([True] if disable else [])
