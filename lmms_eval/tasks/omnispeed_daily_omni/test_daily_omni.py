"""Official-protocol regression tests, including optional upstream differential checks."""

import ast
import json
import math
import os
import random
import re
import string
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmms_eval.tasks.omnispeed_daily_omni import run, utils


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.delenv("DAILYOMNI_VIDEO_DIR", raising=False)
    monkeypatch.delenv("DAILYOMNI_REQUIRE_ENVELOPE", raising=False)
    return {
        "video_id": "clip", "Question": "What happened?", "Choice": ["A. One", "B. Two", "C. Three", "D. Four"],
        "Answer": "C", "Type": "Event Sequence", "video_category": "Music", "video_duration": "30s",
        "media_root": str(tmp_path),
    }


def prepare_media(doc):
    for path in utils.media_paths(doc).values():
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def backend(rows, *, qwen3=False, **init_kwargs):
    class Backend:
        rank = 1
        model = object()
        processor = object()

        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.task_dict = {utils.TASK_NAME: {"test": rows}}
            self.cached = []
            self.cache_hook = SimpleNamespace(add_partial=lambda *args: self.cached.append(args))

        def generate_until(self, requests):
            raise AssertionError("Must bypass the shared adapter's swallowed exceptions")

    return run.wrap_model_class(Backend, qwen3=qwen3)(**init_kwargs)


def request(index, **generation):
    from lmms_eval.api.instance import Instance

    return Instance(
        request_type="generate_until", idx=0,
        arguments=(f"context-{index}", utils.doc_to_messages, generation, index, utils.TASK_NAME, "test"),
        metadata={"task": utils.TASK_NAME, "doc_id": index, "repeats": 1},
    )


@pytest.mark.parametrize("text,expected", [
    ("A", "A"), (" C. ", "C"), ("(D)", "D"), ("Answer: C", "A"), ("Because", "B"),
    ("Final answer: C", "C"), ("<answer>C</answer>", "C"), (r"\boxed{C}", "C"),
    ("A curve", "A"), ("B or C", "B"), ("The answer is a dog", None),
    ("c", None), ("", None), ("  \n", None), (None, None), ("USA", None),
])
def test_official_parser_quirks(text, expected):
    assert utils.extract_choice_letter(text) == expected


def test_prompt_media_and_no_answer_leak(doc, monkeypatch, tmp_path):
    from lmms_eval.protocol import ChatMessages

    conversation = utils.build_conversation(doc)
    assert conversation[0]["content"][0]["text"] == utils.SYSTEM_PROMPT
    assert [x["type"] for x in conversation[1]["content"]] == ["video", "audio", "text"]
    prompt = utils.doc_to_text(doc)
    assert prompt.startswith("\nYour task") and prompt.endswith("\n")
    assert f"Choices: {doc['Choice']}\n" in prompt
    assert utils.doc_to_text({**doc, "Answer": "D", "Explaination": "SECRET"}) == prompt
    hf = ChatMessages(messages=utils.doc_to_messages(doc)).to_hf_messages()
    assert hf == [conversation[1]]
    assert not (tmp_path / "Videos").exists()  # Constructing messages has no I/O side effects.
    monkeypatch.setenv("DAILYOMNI_VIDEO_DIR", str(tmp_path / "alternate"))
    assert utils.media_paths(doc)["audio_path"] == str(tmp_path / "alternate/clip/clip_audio.wav")


def test_qwen3_single_user_prompt_and_runner(doc, monkeypatch):
    expected = [{"role": "user", "content": [
        {"type": "video", "video": utils.media_paths(doc)["video_path"]},
        {"type": "audio", "audio": utils.media_paths(doc)["audio_path"]},
        {"type": "text", "text": (
            "Your task is to accurately answer multiple-choice questions based on the given video and audio together.\n"
            "Select the single most accurate answer from the given choices.\n"
            "Question: What happened?\n"
            "Choices: ['A. One', 'B. Two', 'C. Three', 'D. Four']\n"
            "Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.\n"
        )},
    ]}]
    assert utils.build_conversation(doc, qwen3=True) == expected
    prepare_media(doc)
    calls = []
    monkeypatch.setattr(run, "generate_answer", lambda *args: calls.append(args) or "C")
    model = backend([doc], qwen3=True, system_prompt="not used by the official Qwen3 protocol")
    model.generate_until([request(0)])
    assert calls[0][2] == expected and calls[0][-1] is True


def test_denominator_empty_outputs_and_serialization(doc, monkeypatch):
    records = [utils.process_results(doc, [value]) for value in [
        utils.encode_result("C"), utils.encode_result(""), utils.encode_result("c"),
        utils.encode_result(failed=True, skipped=True, reason="missing_media"),
        utils.encode_result(failed=True, reason="inference_error"),
    ]]
    # One correct, two successful wrong answers, two failures: 1/3, not 1/5 or 1/1.
    assert utils.aggregate_accuracy([r["dailyomni_score"] for r in records]) == pytest.approx(100 / 3)
    assert utils.aggregate_count([r["evaluated_count"] for r in records]) == 3
    assert utils.aggregate_count([r["failed_count"] for r in records]) == 2
    assert math.isnan(utils.aggregate_accuracy([records[-1]["dailyomni_score"]]))
    assert math.isnan(utils.aggregate_accuracy([]))
    assert utils.aggregate_invalid_rate([r["invalid_response_rate"] for r in records]) == pytest.approx(200 / 3)
    assert math.isnan(utils.aggregate_invalid_rate([records[-1]["invalid_response_rate"]]))
    assert math.isnan(utils.aggregate_invalid_rate([]))
    encoded = json.loads(json.dumps(utils.encode_result("")))
    assert utils.process_results(doc, [encoded])["evaluated_count"] == 1
    for response in ([], [""], [None], [123]):
        record = utils.process_results(doc, response)
        assert record["evaluated_count"] == record["invalid_response_rate"]["invalid"] == 1
        assert record["failed_count"] == record["dailyomni_score"]["score"] == 0
    assert utils.process_results(doc, ["C"]) == utils.process_results(doc, [utils.encode_result("C")])
    monkeypatch.setenv("DAILYOMNI_REQUIRE_ENVELOPE", "1")
    for response in ([], ["C"], [None]):
        with pytest.raises(ValueError, match="failure-aware runner"):
            utils.process_results(doc, response)
    assert utils.process_results(doc, [utils.encode_result("C")])["dailyomni_score"]["score"] == 1


@pytest.mark.parametrize("duration", ["30s", "60s"])
@pytest.mark.parametrize("question_type", [
    "AV Event Alignment", "Comparative", "Context understanding", "Event Sequence", "Inference", "Reasoning",
])
def test_breakdown_emits_only_matching_rows(doc, duration, question_type):
    row = {**doc, "Type": question_type, "video_duration": duration}
    result = utils.process_results(row, ["C"])
    type_key = question_type.replace(" ", "_")
    duration_key = "dur_" + duration
    assert set(result) == {"dailyomni_score", "evaluated_count", "failed_count", "invalid_response_rate", type_key, duration_key}
    for key, aggregate in ((type_key, getattr(utils, "aggregate_type_" + type_key.lower())),
                           (duration_key, getattr(utils, "aggregate_" + duration_key))):
        failed = utils.process_results(row, [utils.encode_result(failed=True)])[key]
        wrong = utils.process_results(row, [""])[key]
        unrelated = utils.process_results({**doc, "Type": "unknown", "video_duration": "unknown"}, ["C"])["dailyomni_score"]
        assert aggregate([result[key], wrong, failed, unrelated]) == 50
        assert math.isnan(aggregate([failed]))
    unknown = utils.process_results({**doc, "Type": None, "video_duration": None}, ["C"])
    assert set(unknown) == {"dailyomni_score", "evaluated_count", "failed_count", "invalid_response_rate"}


@pytest.mark.parametrize("include_failures", [False, True])
@pytest.mark.parametrize("second_response", ["B", ""])
def test_actual_stderr_excludes_failures_and_scores_invalid_flags(doc, monkeypatch, include_failures, second_response):
    from statistics import stdev

    from lmms_eval import utils as framework_utils
    from lmms_eval.api.metrics import clustered_stderr
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(Path(__file__).with_name("omnispeed_daily_omni.yaml")))
    aggregation = {metric["metric"]: metric["aggregation"] for metric in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    expected = {}
    question_types = ["AV Event Alignment", "Comparative", "Context understanding", "Event Sequence", "Inference", "Reasoning"]
    for index, question_type in enumerate(question_types):
        duration = "30s" if index % 2 == 0 else "60s"
        responses = ["C", second_response, "C", "B"]
        if include_failures:
            responses += [utils.encode_result(failed=True, skipped=True, reason="missing_media")] * 2
        for row_index, response in enumerate(responses):
            video_id = f"{index}-video-{row_index // 2}"
            row = {**doc, "Type": question_type, "video_duration": duration, "video_id": video_id}
            metrics = utils.process_results(row, [response])
            for metric, value in metrics.items():
                output.sample_metrics[(metric, "none")].append(value)
                if isinstance(value, dict):
                    assert ("score" not in value) is (row_index >= 4)
            assert metrics["dailyomni_score"] is not metrics["invalid_response_rate"]
            if row_index < 4:
                correct = int(row_index in (0, 2))
                invalid = int(row_index == 1 and second_response == "")
                for metric in ("dailyomni_score", "dur_" + duration, question_type.replace(" ", "_"), "invalid_response_rate"):
                    expected.setdefault(metric, []).append((invalid if metric == "invalid_response_rate" else correct, video_id))
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    assert output.agg_metrics["evaluated_count,none"] == 24
    assert output.agg_metrics["failed_count,none"] == (12 if include_failures else 0)
    for metric, pairs in expected.items():
        scores, clusters = zip(*pairs)
        assert output.agg_metrics[f"{metric},none"] == pytest.approx(100 * sum(scores) / len(scores))
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == pytest.approx(stdev(scores) / math.sqrt(len(scores)))
        assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == pytest.approx(clustered_stderr(scores, clusters))


def test_all_failed_metrics_have_no_stderr(doc, monkeypatch):
    from lmms_eval import utils as framework_utils
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(Path(__file__).with_name("omnispeed_daily_omni.yaml")))
    aggregation = {metric["metric"]: metric["aggregation"] for metric in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    for video_id in ("missing-1", "missing-2"):
        metrics = utils.process_results({**doc, "video_id": video_id}, [utils.encode_result(failed=True)])
        for metric, value in metrics.items():
            if isinstance(value, dict):
                assert "score" not in value
                output.sample_metrics[(metric, "none")].append(value)
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    for metric, _ in output.sample_metrics:
        assert math.isnan(output.agg_metrics[f"{metric},none"])
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == "N/A"
        assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == "N/A"


def test_runner_skips_missing_fields_and_each_media_without_generation(doc, monkeypatch):
    prepare_media(doc)
    rows = [{**doc, "Question": ""}, {**doc, "video_id": "no-video"}, {**doc, "video_id": "no-wav"}, doc]
    for index, key in [(1, "audio_path"), (2, "video_path")]:
        path = Path(utils.media_paths(rows[index])[key]); path.parent.mkdir(); path.touch()
    calls = []
    monkeypatch.setattr(run, "generate_answer", lambda *args: calls.append(args) or "C")
    model = backend(rows)
    output = model.generate_until([request(i) for i in range(4)])
    records = [utils.process_results(row, [answer]) for row, answer in zip(rows, output)]
    assert [r["failed_count"] for r in records] == [1, 1, 1, 0]
    assert len(calls) == 1 and calls[0][-1] == 10
    assert utils.aggregate_accuracy([r["dailyomni_score"] for r in records]) == 100
    assert len(model.cached) == 4


def test_runner_inference_failure_is_distinct_from_empty_output(doc, monkeypatch):
    prepare_media(doc)
    outputs = iter([RuntimeError("decode/generate failed"), "", "C"])

    def generate(*args):
        output = next(outputs)
        if isinstance(output, Exception):
            raise output
        return output

    monkeypatch.setattr(run, "generate_answer", generate)
    model = backend([doc] * 3)
    responses = model.generate_until([request(i) for i in range(3)])
    records = [utils.process_results(doc, [answer])["dailyomni_score"] for answer in responses]
    assert [r["failed"] for r in records] == [True, False, False]
    assert utils.aggregate_accuracy(records) == 50
    assert model.generate_until([]) == []


def test_runner_does_not_swallow_interrupts_or_bad_configuration(doc, monkeypatch):
    prepare_media(doc)

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "generate_answer", interrupt)
    model = backend([doc])
    with pytest.raises(KeyboardInterrupt):
        model.generate_until([request(0)])
    with pytest.raises(ValueError, match="greedy"):
        model.generate_until([request(0, temperature=0.7)])
    with pytest.raises(ValueError, match="positive"):
        model.generate_until([request(0, max_new_tokens=0)])
    with pytest.raises(ValueError, match="only"):
        model.generate_until([SimpleNamespace(task_name="other")])


@pytest.mark.parametrize("kwargs", [
    {"batch_size": 2}, {"use_audio_in_video": "True"}, {"use_custom_video_loader": True},
    {"system_prompt": "other"}, {"fps": 1}, {"max_image_size": 512},
    {"max_num_frames": 32}, {"max_pixels": 100000}, {"min_pixels": 1000},
])
def test_incompatible_model_settings_rejected(kwargs):
    with pytest.raises(ValueError):
        run.wrap_model_class(object)(**kwargs)


def tensor_backend(monkeypatch, output_text="C"):
    import torch

    calls = {}

    def mm(conversation, **kwargs):
        calls["mm"] = (conversation, kwargs)
        return "AUDIO", None, "VIDEO"

    monkeypatch.setitem(sys.modules, "qwen_omni_utils", SimpleNamespace(process_mm_info=mm))

    class Processor:
        tokenizer = SimpleNamespace(eos_token_id=99)

        def apply_chat_template(self, conversation, **kwargs):
            calls["template"] = (conversation, kwargs)
            return "PROMPT"

        def __call__(self, **kwargs):
            calls["processor"] = kwargs
            return {"input_ids": torch.tensor([[1, 2, 3]]), "audio_features": torch.ones(1, dtype=torch.float32)}

        def batch_decode(self, tokens, **kwargs):
            calls["decode"] = (tokens.tolist(), kwargs)
            return [output_text]

    class Model:
        device = "cpu"
        dtype = torch.bfloat16

        def generate(self, **kwargs):
            calls["generate"] = kwargs
            return torch.tensor([[1, 2, 3, 4]])

    return Model(), Processor(), calls


def test_transformers_arguments_preprocessing_and_decode(doc, monkeypatch):
    import torch

    model, processor, calls = tensor_backend(monkeypatch)
    conversation = utils.build_conversation(doc)
    assert run.generate_answer(model, processor, conversation, 10) == "C"
    assert calls["mm"] == (conversation, {"use_audio_in_video": False, "return_video_kwargs": True})
    assert set(conversation[1]["content"][0]) == {"type", "video"}  # No hidden frame cap.
    gen = calls["generate"]
    assert gen["max_new_tokens"] == gen["thinker_max_new_tokens"] == 10 and gen["num_beams"] == 1
    assert gen["do_sample"] is gen["use_audio_in_video"] is gen["return_audio"] is False
    assert gen["eos_token_id"] == 99 and gen["thinker_do_sample"] is False
    assert "temperature" not in gen  # The author does not pass it in the Transformers call.
    assert gen["input_ids"].dtype == torch.int64 and gen["audio_features"].dtype == torch.bfloat16
    assert calls["decode"] == ([[4]], {"skip_special_tokens": True, "clean_up_tokenization_spaces": False})


def test_transformers_4573_thinker_kwargs_precedence(doc, monkeypatch):
    """Execute the installed HF dispatcher without importing/loading its model."""
    from importlib.metadata import distribution
    from types import MethodType
    from typing import Optional

    import torch

    installed = distribution("transformers")
    source = installed.locate_file("transformers/models/qwen2_5_omni/modeling_qwen2_5_omni.py")
    tree = ast.parse(source.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Qwen2_5OmniForConditionalGeneration")
    generate = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "generate")
    generate.decorator_list = []
    namespace = {"torch": torch, "Optional": Optional}
    exec(compile(ast.Module(body=[generate], type_ignores=[]), str(source), "exec"), namespace)
    model, processor, calls = tensor_backend(monkeypatch)
    model.thinker = SimpleNamespace(generate=model.generate)
    model.speaker_map = {"Chelsie": {}}
    model.has_talker = False
    model.generate = MethodType(namespace["generate"], model)
    model.generate(input_ids=torch.tensor([[1, 2, 3]]), max_new_tokens=10, return_audio=False)
    if installed.version == "4.57.3":
        assert calls["generate"]["max_new_tokens"] == 1024  # Reproduce the upstream precedence trap.
    assert run.generate_answer(model, processor, utils.build_conversation(doc), 10) == "C"
    assert calls["generate"]["max_new_tokens"] == 10
    assert calls["generate"]["do_sample"] is False


def test_scoped_model_factory(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        return object
    observed = []

    def cli():
        observed.append(issubclass(models.get_model("qwen2_5_omni"), run.OfficialDailyOmni))
        observed.append(issubclass(models.get_model("qwen2_5_omni_chat"), run.OfficialDailyOmni))
        for name in ("qwen3_omni", "qwen3_omni_chat"):
            model = models.get_model(name)
            assert issubclass(model, run.OfficialDailyOmni) and model.qwen3
        for name in ("omnispeed", "omnispeed_vlm"):
            assert models.get_model(name, True) is object
        with pytest.raises(ValueError, match="supports"):
            models.get_model("other")

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert observed == [True, True] and models.get_model is original
    assert calls == [("qwen2_5_omni", False)] * 2 + [("qwen3_omni", False)] * 2 + [("omnispeed", True), ("omnispeed_vlm", True)]


@pytest.mark.parametrize("name", ["omnispeed", "omnispeed_vlm"])
@pytest.mark.parametrize("base_model", ["qwen2_5_omni", "qwen3_omni", "qwen2_5_omni_chat", "qwen3_omni_chat"])
def test_real_omnispeed_constructor_uses_official_factory(doc, monkeypatch, name, base_model):
    import torch
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[6]))
    import omnispeed
    from omnispeed.integrations.lmms_eval import OmniSpeedChatLM, OmniSpeedSimpleLM

    monkeypatch.setitem(omnispeed.__dict__, "apply", lambda *args, **kwargs: SimpleNamespace(set_next_sample_key=lambda key: None))

    class Backend:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.task_dict = {}
            self.model = torch.nn.Linear(1, 1)
            self.processor = object()
            self.rank = 1
            self.cache_hook = SimpleNamespace(add_partial=lambda *args: None)

    calls = []

    def original(model_name, force_simple=False):
        calls.append((model_name, force_simple))
        return {"omnispeed": OmniSpeedChatLM, "omnispeed_vlm": OmniSpeedSimpleLM}.get(model_name, Backend)

    def cli():
        wrapped = models.get_model(name)(base_model=base_model, pretrained="test", attn_implementation="eager", use_audio_in_video=False, device="cpu", device_map="cpu", batch_size=1, use_cache=True)
        assert isinstance(wrapped, OmniSpeedSimpleLM if name == "omnispeed_vlm" else OmniSpeedChatLM)
        assert isinstance(wrapped._inner, run.OfficialDailyOmni)
        prepare_media(doc)
        wrapped._inner.task_dict = {utils.TASK_NAME: {"test": [doc]}}
        baseline = run.wrap_model_class(Backend, qwen3="qwen3" in base_model)()
        baseline.task_dict = wrapped._inner.task_dict
        conversations = []
        def infer(model, processor, conversation, *args):
            conversations.append(conversation)
            if len(conversations) > 2:
                raise RuntimeError("synthetic failure")
            return "C"
        monkeypatch.setattr(run, "generate_answer", infer)
        direct = baseline.generate_until([request(0)])[0]
        accelerated = wrapped.generate_until([request(0)])[0]
        assert direct == accelerated and conversations[0] == conversations[1] == utils.build_conversation(doc, qwen3="qwen3" in base_model)
        direct_failure = baseline.generate_until([request(0)])[0]
        accelerated_failure = wrapped.generate_until([request(0)])[0]
        assert direct_failure == accelerated_failure
        assert accelerated_failure.startswith(utils.RESULT_PREFIX)
        records = [utils.process_results(doc, [response])["dailyomni_score"] for response in (accelerated, accelerated_failure)]
        assert records[1]["failed"] and "score" not in records[1]
        assert utils.aggregate_accuracy(records) == 100
        assert issubclass(models.get_model("qwen2_5_omni"), run.OfficialDailyOmni)

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original
    assert calls == [(name, False), (base_model.removesuffix("_chat"), name == "omnispeed_vlm"), ("qwen2_5_omni", False)]


@pytest.mark.parametrize("output_kind", ["tensor", "tuple", "sequences"])
def test_qwen3_generation_and_constructor(doc, monkeypatch, output_kind):
    model, processor, calls = tensor_backend(monkeypatch)
    generate = model.generate

    def qwen3_generate(**kwargs):
        output = generate(**kwargs)
        if output_kind == "tuple":
            return output, None
        if output_kind == "sequences":
            return SimpleNamespace(sequences=output)
        return output

    model.generate = qwen3_generate
    assert run.generate_answer(model, processor, utils.build_conversation(doc, qwen3=True), 10, True) == "C"
    gen = calls["generate"]
    assert gen["thinker_max_new_tokens"] == 10 and gen["thinker_num_beams"] == 1
    assert gen["thinker_do_sample"] is gen["use_audio_in_video"] is gen["return_audio"] is False
    assert gen["thinker_return_dict_in_generate"] is True
    assert gen["thinker_eos_token_id"] == gen["eos_token_id"] == 99
    assert "max_new_tokens" not in gen and "do_sample" not in gen
    assert calls["processor"]["use_audio_in_video"] is False
    assert calls["mm"][1] == {"use_audio_in_video": False, "return_video_kwargs": True}

    class Qwen3Backend:
        def __init__(self, *, use_audio_in_video, attn_implementation):
            assert use_audio_in_video is False

    run.wrap_model_class(Qwen3Backend, qwen3=True)()


@pytest.mark.parametrize("task_type", ["simple", "chat"])
@pytest.mark.parametrize("plain_response", [False, True])
def test_registration_and_real_task_pipeline(doc, tmp_path, monkeypatch, task_type, plain_response):
    from lmms_eval import utils as framework_utils
    from lmms_eval.tasks import TaskManager, get_task_dict

    root = tmp_path / "Daily-Omni"; root.mkdir()
    raw = {key: value for key, value in doc.items() if key != "media_root"}
    (root / "qa.json").write_text(json.dumps([raw, {**raw, "Question": ""}]))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    manager = TaskManager(include_defaults=False, include_path=str(Path(__file__).parent))
    assert utils.TASK_NAME in manager.all_tasks and "dailyomni" not in manager.all_tasks
    config = framework_utils.load_yaml_config(str(Path(__file__).with_name("omnispeed_daily_omni.yaml")))
    config["dataset_kwargs"]["cache_dir"] = str(tmp_path / "cache")
    from lmms_eval.api.task import ConfigurableMessagesTask

    # Dict configs use ConfigurableTask in this branch; explicit chat construction
    # also exercises the request shape used by the name-based CLI path.
    task = (get_task_dict([config], task_manager=manager)[utils.TASK_NAME]
            if task_type == "simple" else ConfigurableMessagesTask(config=config))
    rows = list(task.test_docs())
    assert len(rows) == 2 and rows[0]["media_root"] == str(root)
    assert config["generation_kwargs"]["max_new_tokens"] == 10
    assert config["cluster_key"] == "video_id"
    assert config["metadata"]["requires_audio"] is True
    assert config["metadata"]["use_audio_in_video"] is False
    assert config["reasoning_tags"] == "none" and config["num_fewshot"] == 0
    assert {metric["metric"] for metric in config["metric_list"]} == {
        "dailyomni_score", "evaluated_count", "failed_count", "invalid_response_rate",
        "dur_30s", "dur_60s", "AV_Event_Alignment", "Comparative", "Context_understanding",
        "Event_Sequence", "Inference", "Reasoning",
    }
    assert task.doc_to_text(rows[0]) == utils.doc_to_text(rows[0])
    instance = task.construct_requests(0, "ctx", metadata={"task": utils.TASK_NAME, "doc_id": 0, "repeats": 1, "split": "test"})
    prepare_media(rows[0])
    monkeypatch.setattr(run, "generate_answer", lambda *args: "C")
    model = backend(rows)
    if plain_response:
        model.generate_until = lambda requests: ["C" if request.args[3] == 0 else "" for request in requests]
    # Exercise the framework's real request, output unwrapping, filter and task scorer.
    from lmms_eval.api.instance import unwrap_generation_output
    instance.resps = [unwrap_generation_output(model.generate_until([instance])[0])[0]]
    task._instances = [instance]
    task.apply_filters()
    response = next(iter(instance.filtered_resps.values()))
    assert task.process_results(rows[0], [response])["dailyomni_score"]["score"] == 1
    from lmms_eval import evaluator

    model.clean = lambda: None
    task.set_fewshot_seed(0)
    result = evaluator.evaluate(
        lm=model, task_dict={utils.TASK_NAME: task}, bootstrap_iters=0,
        log_samples=True, cli_args=SimpleNamespace(process_with_media=True, reasoning_tags='[["<think>", "</think>"]]'),
    )
    metrics = result["results"][utils.TASK_NAME]
    assert metrics["dailyomni_score,none"] == (50 if plain_response else 100)
    assert metrics["evaluated_count,none"] == (2 if plain_response else 1)
    assert metrics["failed_count,none"] == (0 if plain_response else 1)
    assert metrics["invalid_response_rate,none"] == (50 if plain_response else 0)
    assert metrics["dur_30s,none"] == metrics["Event_Sequence,none"] == metrics["dailyomni_score,none"]
    assert "dur_60s,none" not in metrics and "Comparative,none" not in metrics
    assert len(result["samples"][utils.TASK_NAME]) == 2


@pytest.fixture
def official():
    path = os.environ.get("DAILY_OMNI_OFFICIAL_SCRIPT")
    if not path:
        pytest.skip("Set DAILY_OMNI_OFFICIAL_SCRIPT for differential tests against the pinned author code")
    import time
    import torch
    import tqdm

    ns = {"re": re, "os": os, "json": json, "time": time, "torch": torch, "tqdm": tqdm}
    tree = ast.parse(Path(path).read_text())
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    exec(compile(ast.Module(body=functions, type_ignores=[]), path, "exec"), ns)
    return ns


def test_official_prompt_and_parser_oracle(official, doc):
    expected = official["build_conversation"](utils.media_paths(doc), doc["Question"], doc["Choice"], "all")
    assert utils.build_conversation(doc) == expected
    rng = random.Random(2026)
    corpus = [None, "", *string.ascii_letters]
    corpus += [prefix + letter + suffix for prefix in ["", "Answer: ", "Final answer: ", "<answer>", r"\boxed{"] for letter in "ABCDabcd" for suffix in ["", ".", "</answer>", "}"]]
    corpus += ["".join(rng.choices(string.ascii_letters + " <>.:\n", k=rng.randrange(80))) for _ in range(5000)]
    for response in corpus:
        assert utils.extract_choice_letter(response) == official["extract_choice_letter"](response)


def test_official_transformers_call_oracle(official, doc, monkeypatch):
    model, processor, calls = tensor_backend(monkeypatch)
    conversation = utils.build_conversation(doc)
    assert run.generate_answer(model, processor, conversation, 10) == "C"
    ours = dict(calls)
    official["process_mm_info"] = sys.modules["qwen_omni_utils"].process_mm_info
    assert official["generate_answer_transformers"](model, processor, conversation, SimpleNamespace(max_new_tokens=10)) == ("C", "C")
    assert calls.keys() == ours.keys()
    for key in calls:
        if key == "mm":
            # Collect the actual sampled FPS while preserving all original loader arguments.
            assert ours[key] == (calls[key][0], {**calls[key][1], "return_video_kwargs": True})
        elif key == "generate":
            # Extra thinker keys prevent HF 4.57.3 from shadowing the official
            # unprefixed settings; all of the author's original args still match.
            assert ours[key]["thinker_max_new_tokens"] == calls[key]["max_new_tokens"] == 10
            assert ours[key]["thinker_do_sample"] is calls[key]["do_sample"] is False
            assert set(ours[key]) == set(calls[key]) | {"thinker_max_new_tokens", "thinker_do_sample"}
            for arg in calls[key]:
                assert (calls[key][arg] == ours[key][arg]).all() if hasattr(calls[key][arg], "shape") else calls[key][arg] == ours[key][arg]
        else:
            assert calls[key] == ours[key]


def test_official_evaluation_loop_oracle(official, doc, tmp_path, monkeypatch, capsys):
    rows = [{**doc, "video_id": str(i)} for i in range(7)]
    for row in rows:
        prepare_media(row)
    Path(utils.media_paths(rows[0])["video_path"]).unlink()
    Path(utils.media_paths(rows[1])["audio_path"]).unlink()
    rows[2]["Question"] = ""
    # Remaining: inference error, successful empty response, C, and Answer:C -> A.
    outputs = {"3": RuntimeError("decode failure"), "4": "", "5": "C", "6": "Answer: C"}

    def infer(model, processor, conversation, *args, **kwargs):
        clip = Path(conversation[1]["content"][0]["video"]).parent.name
        value = outputs[clip]
        if isinstance(value, Exception):
            raise value
        return value

    monkeypatch.setattr(run, "generate_answer", infer)
    actual = backend(rows).generate_until([request(i) for i in range(len(rows))])
    records = [utils.process_results(row, [out])["dailyomni_score"] for row, out in zip(rows, actual)]
    annotations = tmp_path / "oracle_qa.json"; annotations.write_text(json.dumps(rows))
    result_path = tmp_path / "oracle_results.jsonl"
    official["generate_answer_transformers"] = lambda **kw: (official["extract_choice_letter"](raw := infer(**kw)), raw)
    args = SimpleNamespace(json_file_path=str(annotations), video_base_dir=str(tmp_path / "Videos"), input_mode="all", use_vllm=False, save_raw_output=True, item_results_path=str(result_path))
    official["test_all_questions"](None, None, args)
    expected = [json.loads(line) for line in result_path.read_text().splitlines()]
    assert [r["failed"] for r in records] == [r["api_call_failed"] for r in expected]
    assert [r["skipped"] for r in records] == [r["skipped"] for r in expected]
    assert [r["prediction"] for r in records] == [r["predicted_answer"] for r in expected]
    assert all(("score" not in r) is r["failed"] for r in records)
    assert [r.get("score", 0) for r in records] == [int(r["is_correct"]) for r in expected]
    assert utils.aggregate_accuracy(records) == pytest.approx(100 / 3)
    assert "Overall Accuracy: 1/3" in capsys.readouterr().out

def test_visual_guard_preserves_audio(doc):
    with pytest.raises(RuntimeError, match="chat/messages"):
        utils.doc_to_visual(doc)


@pytest.mark.parametrize("raw_fps", [[1.75], (1.75,), 1.75])
@pytest.mark.parametrize("qwen3,expected", [(False, 1.75), (True, 1.75)])
def test_sampled_fps_forwarding(doc, monkeypatch, qwen3, expected, raw_fps):
    model, processor, calls = tensor_backend(monkeypatch)
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", SimpleNamespace(
        process_mm_info=lambda *args, **kwargs: ("AUDIO", None, ["VIDEO"], {"fps": raw_fps})))
    assert run.generate_answer(model, processor, utils.build_conversation(doc, qwen3=qwen3), 10, qwen3) == "C"
    assert calls["processor"]["fps"] == expected
    assert type(calls["processor"]["fps"]) is type(expected)


def test_legacy_media_helper(doc, monkeypatch):
    model, processor, calls = tensor_backend(monkeypatch)
    def legacy(conversation, use_audio_in_video):
        return "AUDIO", None, ["VIDEO"]
    monkeypatch.setitem(sys.modules, "qwen_omni_utils", SimpleNamespace(process_mm_info=legacy))
    assert run.generate_answer(model, processor, utils.build_conversation(doc), 10) == "C"
    assert "fps" not in calls["processor"]
