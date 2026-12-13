"""CPU contracts for the official long-video runner and conservative scoring."""

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.tasks.omnispeed_lvomnibench import model, run, utils

TASK_DIR = Path(__file__).parent


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.delenv("LVOMNIBENCH_VIDEO_DIR", raising=False)
    return {
        "video_id": "video_0", "question_id": 0, "question": "Who is speaking?",
        "options": ["A. Wife", "B. Friend", "C. Mother", "D. Colleague"],
        "correct_option": "C", "duration": "34:29", "difficulty": "Low",
        "question_type": "Attribute Perception", "audio_type": "Speech",
        "video_category": "Lifestyle", "sub_category": "Family", "media_root": str(tmp_path),
    }


def prepare_video(doc):
    path = Path(utils.video_path(doc))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def request(index, simple=False, **generation):
    middle = (generation, utils.doc_to_visual) if simple else (utils.doc_to_messages, generation)
    return Instance(request_type="generate_until", idx=0,
                    arguments=(f"context-{index}", *middle, index, utils.TASK_NAME, "test"),
                    metadata={"task": utils.TASK_NAME, "doc_id": index, "repeats": 1})


def engine(rows, family="qwen2_5_omni"):
    obj = model.OfficialLVOmniBench.__new__(model.OfficialLVOmniBench)
    lmms.__init__(obj)
    obj._rank = 1
    obj.model_family = family
    obj.max_num_frames = obj.fps = None
    obj._audio_cache = {}
    obj.task_dict = {utils.TASK_NAME: {"test": rows}}
    return obj


class Inputs(dict):
    def __init__(self):
        super().__init__(input_ids=torch.tensor([[1, 2, 3]]))

    def to(self, value):
        return self


def test_local_schema_duration_categories_and_missing_environment(doc, tmp_path, monkeypatch):
    from datasets import load_dataset

    root = tmp_path / "LVOmniBench"
    root.mkdir()
    rows = [{**doc, "question_type": question_type, "duration": "01:31:22" if i % 2 else "34:29"}
            for i, question_type in enumerate(utils.SUPER_CATEGORY_MAP)]
    (root / "data.json").write_text(json.dumps(rows))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    dataset = load_dataset("json", data_files={"test": str(root / "data.json")}, split="test")
    normalized = utils.process_docs(dataset)
    assert len(normalized) == 9
    assert normalized["super_category"] == ["Perception"] * 3 + ["Understanding"] * 2 + ["Inference"] * 3 + ["Logical"]
    assert normalized[0]["duration_seconds"] == 2069
    assert normalized[1]["duration_seconds"] == 5482
    mirror = {**doc, "correct_option": None, "answer": " c ", "options": repr(doc["options"])}
    assert utils.process_docs([mirror])[0]["options"] == doc["options"]
    assert utils.process_docs([mirror])[0]["correct_option"] == "C"
    assert normalized[0]["media_root"] == str(root)
    assert [utils.duration_bucket(s) for s in (613, 1500, 1501, 2400, 2401, 5482)] == [
        "10-25min", "10-25min", "25-40min", "25-40min", ">40min", ">40min"]
    assert utils.parse_duration_seconds(613) == 613
    for invalid in ("", "x", "1:2:3:4", "nan", "-1"):
        with pytest.raises(ValueError, match="duration"):
            utils.parse_duration_seconds(invalid)
    for patch in ({"video_id": ""}, {"correct_option": "E"}, {"options": "nonsense"}):
        with pytest.raises(ValueError):
            utils.process_docs([{**doc, **patch}])
    monkeypatch.delenv("OMNISPEED_DATA_ROOT")
    with pytest.raises(ValueError, match="OMNISPEED_DATA_ROOT"):
        utils.process_docs([doc])


def test_official_prompt_and_media_resolution(doc, tmp_path, monkeypatch):
    expected = (
        "Question: Who is speaking?\nOptions:\nA. Wife\nB. Friend\nC. Mother\nD. Colleague\n\n"
        "Select the best answer from the options above. Directly provide the letter representing your choice and nothing else. "
        "Do not include the full text of the option, do not provide any explanation."
    )
    system = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech. Please analyze the video carefully and select the most appropriate answer from the given options."
    assert utils.doc_to_text(doc) == expected
    assert utils.doc_to_text({**doc, "options": repr(doc["options"])}) == expected
    conversation = utils.build_conversation(doc)
    assert conversation == [
        {"role": "system", "content": [{"type": "text", "text": system}]},
        {"role": "user", "content": [{"type": "video", "video": str(tmp_path / "videos/video_0.mp4")},
                                     {"type": "text", "text": expected}]},
    ]
    for video_id in ("video_0", "video_0.mp4", "videos/video_0.mp4"):
        assert utils.video_path({**doc, "video_id": video_id}) == str(tmp_path / "videos/video_0.mp4")
    (tmp_path / "video_0.mp4").touch()
    assert utils.doc_to_visual(doc) == [str(tmp_path / "video_0.mp4")]
    override = tmp_path / "alternate"
    (override / "videos").mkdir(parents=True)
    (override / "videos/video_0.mp4").touch()
    monkeypatch.setenv("LVOMNIBENCH_VIDEO_DIR", str(override))
    assert utils.video_path(doc) == str(override / "videos/video_0.mp4")
    (override / "video_0.mp4").touch()
    assert utils.video_path(doc) == str(override / "video_0.mp4")
    assert utils.doc_to_messages(doc)[1]["content"][0]["url"] == utils.video_path(doc)


@pytest.mark.parametrize("response,expected", [
    ("A", "A"), ("B.", "B"), ("(C)", "C"), ("[D]", "D"),
    (r"\boxed{D}", "D"), (r"\boxed{\text{C}}", "C"), ("**B**", "B"),
    ("<answer>A</answer>", "A"), ("Based on the video, the answer is C.", "C"),
    ("The correct option is (D).", "D"), ("The answer is **C**.", "C"),
    ("<think>A or B</think> C", "C"), ("<think>x</think><think>y</think>D", "D"),
    ("Mother!", "C"), ("C. Mother", "C"), ("D. Explanation", "D"),
    ("", None), ("  ", None), ("Because...", None), ("First...", None),
    ("A man walked...", None), ("A or B", None), ("The answer is A or B", None),
    ("E", None), ("The answer is E", None), ("<think>unfinished C", None),
    ("**A** or **B**", None), (r"\boxed{A} \boxed{B}", None),
])
def test_strict_choice_extraction(doc, response, expected):
    assert utils.extract_choice_answer(response, doc["options"]) == expected


@pytest.mark.parametrize("response,expected", [
    ("The answer is a dog.", None),
    ("The answer is a bit unclear.", None),
    ("Answer: a cat", None),
    ("The best option is a red car.", None),
    ("The answer is A man walked", None),
    ("Option: a red car", None),
    ("Choice: a dog", None),
    ("The answer is C.", "C"),
    ("The answer is a.", "A"),
    ("The answer is (D).", "D"),
    ("The answer is C because...", "C"),
    ("The answer is A because...", "A"),
    ("The answer is A", "A"),
    ("Answer: B", "B"),
    ("The answer is (a).", "A"),
    ("Option: [b]", "B"),
    ("B is wrong.", None),
    ("C sharp is played in the video.", None),
    ("D minor chord.", None),
    ("b is not shown", None),
])
def test_declarations_distinguish_choices_from_articles_and_prose(doc, response, expected):
    assert utils.extract_choice_answer(response, doc["options"]) == expected


@pytest.mark.parametrize("option_body", ["Vitamins B and C", "Vitamins A/B", "Vitamins C or D"])
def test_exact_option_match_precedes_ambiguity_guard(option_body):
    options = [f"A. {option_body}", "B. Vitamin D", "C. Vitamin E", "D. Iron"]
    assert utils.extract_choice_answer(options[0], options) == "A"
    assert utils.extract_choice_answer(option_body, options) == "A"
    assert utils.extract_choice_answer("A or B", options) is None


def test_unique_option_body_and_article_guard():
    options = ["A. A man walked", "B. Two dogs", "C. Same", "D. Same"]
    assert utils.extract_choice_answer("A man walked", options) == "A"
    assert utils.extract_choice_answer("Same", options) is None
    assert utils.extract_choice_answer("A man walked") is None


def test_metrics_failure_policy_and_clean_slices(doc):
    rows = [
        {**doc, "duration": "25:00"},
        {**doc, "duration": "25:01", "difficulty": "Medium", "question_type": "Event Understanding"},
        {**doc, "duration": "40:01", "difficulty": "High", "question_type": "Spatial Inference"},
        {**doc, "duration": "01:31:22", "difficulty": "High", "question_type": "Logical Reasoning"},
    ]
    responses = [utils.encode_result("C"), utils.encode_result("Because..."), utils.encode_result("A"), utils.encode_result("C")]
    results = [utils.process_results(row, [response]) for row, response in zip(rows, responses)]
    results += [utils.process_results(doc, [utils.encode_result(failed=True, reason=reason)]) for reason in ("missing_video", "inference_error:OutOfMemoryError:OOM")]
    records = [result["lvomnibench_accuracy"] for result in results]
    for result, record in zip(results, records):
        matching = {metric for metric, (field, value) in utils.SLICE_METRICS.items() if record[field] == value}
        assert set(result) == matching | {"accuracy_all", "lvomnibench_accuracy", "invalid_response_rate", "evaluated_count", "excluded_count"}
        assert len(matching) == 3
    messages = []
    sink = utils.eval_logger.add(lambda message: messages.append(str(message)), format="{message}")
    try:
        assert utils.aggregate_accuracy(records) == 50
    finally:
        utils.eval_logger.remove(sink)
    for field in utils.BREAKDOWN_FIELDS:
        assert field + "=" in "\n".join(messages)
    assert utils.aggregate_invalid_rate(records) == 25
    assert utils.aggregate_count([result["evaluated_count"] for result in results]) == 4
    assert utils.aggregate_count([result["excluded_count"] for result in results]) == 2
    expected = dict(difficulty_low=100, difficulty_medium=0, difficulty_high=50,
                    cat_perception=100, cat_understanding=0, cat_inference=0, cat_logical=100,
                    dur_10_25m=100, dur_25_40m=0, dur_gt_40m=50)
    for metric, percentage in expected.items():
        aggregate = getattr(utils, "aggregate_" + metric)
        assert aggregate(records) == percentage
        assert aggregate([result[metric] for result in results if metric in result]) == percentage
        assert math.isnan(aggregate([record for record in records if record["excluded"]]))
    assert math.isnan(utils.aggregate_accuracy([]))
    assert math.isnan(utils.aggregate_invalid_rate(records[-2:]))
    assert records[1]["invalid"] == 1 and not records[1]["excluded"]
    for unmarked in ([], ["C"], [None]):
        with pytest.raises(ValueError, match="omnispeed_lvomnibench.run"):
            utils.process_results(doc, unmarked)


@pytest.mark.parametrize("include_failures", [False, True])
def test_task_output_stderr_uses_valid_video_clusters_and_invalid_scores(doc, monkeypatch, include_failures):
    from lmms_eval import utils as framework_utils
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(TASK_DIR / "omnispeed_lvomnibench.yaml"))
    aggregation = {entry["metric"]: entry["aggregation"] for entry in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    expected_blocks = {}
    difficulties = (("Low", "difficulty_low"), ("Medium", "difficulty_medium"), ("High", "difficulty_high"))
    categories = (("Attribute Perception", "cat_perception"), ("Event Understanding", "cat_understanding"),
                  ("Spatial Inference", "cat_inference"), ("Logical Reasoning", "cat_logical"))
    durations = ((1500, "dur_10_25m"), (2400, "dur_25_40m"), (2401, "dur_gt_40m"))
    for block in range(12):
        difficulty, difficulty_metric = difficulties[block % 3]
        question_type, category_metric = categories[block % 4]
        seconds, duration_metric = durations[block % 3]
        expected_metrics = ("lvomnibench_accuracy", "invalid_response_rate", difficulty_metric, category_metric, duration_metric)
        for metric in expected_metrics:
            expected_blocks[metric] = expected_blocks.get(metric, 0) + 1
        # Four pairs of questions from four videos: accuracy 5/8, invalid rate 1/8.
        responses = [utils.encode_result(answer) for answer in ("C", "C", "C", "C", "C", "A", "A", "")]
        if include_failures:
            responses += [utils.encode_result(failed=True, reason=reason) for reason in ("missing_video", "inference_error:OOM")]
        for index, response in enumerate(responses):
            # One failure shares a valid cluster; the other belongs to a failed-only video.
            video_id = f"block-{block}-video-{index // 2 if index < 8 else (0 if index == 8 else 'failed')}"
            row = {**doc, "video_id": video_id, "difficulty": difficulty,
                   "question_type": question_type, "duration_seconds": seconds}
            metrics = utils.process_results(row, [response])
            assert metrics["lvomnibench_accuracy"] is not metrics["invalid_response_rate"]
            for metric, value in metrics.items():
                output.sample_metrics[(metric, "none")].append(value)
                if isinstance(value, dict):
                    assert value["video_id"] == video_id
                    assert ("score" not in value) is (index >= 8 and metric != "accuracy_all")
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    assert output.agg_metrics["accuracy_all,none"] == pytest.approx(50 if include_failures else 62.5)
    assert math.isfinite(output.agg_metrics["accuracy_all_stderr_clustered,none"])
    assert output.agg_metrics["evaluated_count,none"] == 96
    assert output.agg_metrics["excluded_count,none"] == (24 if include_failures else 0)
    assert set(expected_blocks) == set(utils.SLICE_METRICS) | {"lvomnibench_accuracy", "invalid_response_rate"}
    for metric, blocks in expected_blocks.items():
        n = 8 * blocks
        is_invalid_rate = metric == "invalid_response_rate"
        # Bernoulli sample variance / n; paired-cluster cross terms are -1/8
        # for invalid flags and 7/8 for accuracy in each eight-question block.
        clt_variance = (7 if is_invalid_rate else 15) / (64 * (n - 1))
        clustered_variance = clt_variance + (-1 if is_invalid_rate else 7) / (64 * n)
        assert output.agg_metrics[f"{metric},none"] == (12.5 if is_invalid_rate else 62.5)
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == pytest.approx(math.sqrt(clt_variance))
        assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == pytest.approx(math.sqrt(clustered_variance))


def test_task_output_all_excluded_has_nan_metrics_and_no_stderr(doc, monkeypatch):
    from lmms_eval import utils as framework_utils
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(TASK_DIR / "omnispeed_lvomnibench.yaml"))
    aggregation = {entry["metric"]: entry["aggregation"] for entry in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    for index, reason in enumerate(("missing_video", "inference_error:OOM")):
        metrics = utils.process_results({**doc, "video_id": f"failed-{index}"}, [utils.encode_result(failed=True, reason=reason)])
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


def test_audio_probe_caching_and_close_on_error(monkeypatch):
    events = []

    class Container:
        def __init__(self, path):
            self.path = path

        @property
        def streams(self):
            if self.path == "broken":
                raise RuntimeError("bad streams")
            return SimpleNamespace(audio=[object()] if self.path == "audio" else [])

        def close(self):
            events.append(("close", self.path))

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda path: events.append(("open", path)) or Container(path)))
    obj = engine([])
    assert obj._has_audio("audio") is True and obj._has_audio("audio") is True
    assert obj._has_audio("silent") is False and obj._has_audio("silent") is False
    with pytest.raises(RuntimeError):
        obj._has_audio("broken")
    assert events == [(action, path) for path in ("audio", "silent", "broken") for action in ("open", "close")]
    assert "broken" not in obj._audio_cache


@pytest.mark.parametrize("family", ["qwen2_5_omni", "qwen3_omni"])
@pytest.mark.parametrize("has_audio", [False, True])
@pytest.mark.parametrize("tuple_output", [False, True])
def test_generation_protocol_and_explicit_frame_overrides(doc, monkeypatch, family, has_audio, tuple_output):
    prepare_video(doc)
    seen = {}
    obj = engine([doc], family)
    obj._has_audio = lambda path: has_audio

    def multimedia(conversation, **kwargs):
        seen["video"] = dict(conversation[1]["content"][0])
        assert kwargs == {"use_audio_in_video": has_audio, "return_video_kwargs": True}
        return "audio" if has_audio else None, None, [torch.empty((768, 0))]

    class Processor:
        def apply_chat_template(self, conversation, **kwargs):
            assert kwargs == {"add_generation_prompt": True, "tokenize": False}
            return "prompt"

        def __call__(self, **kwargs):
            assert kwargs["use_audio_in_video"] is has_audio
            return Inputs()

        def batch_decode(self, ids, **kwargs):
            assert ids.tolist() == [[4, 5]]
            assert kwargs == {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
            return [" C "]

    def generate(**kwargs):
        assert not torch.is_grad_enabled()
        seen["generation"] = kwargs
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        output = SimpleNamespace(sequences=ids) if family == "qwen3_omni" else ids
        return (output, None) if tuple_output else output

    obj.model = SimpleNamespace(device="cpu", dtype=torch.bfloat16, thinker=SimpleNamespace(), generate=generate)
    obj.processor = Processor()
    monkeypatch.setattr(model, "process_mm_info", multimedia)
    result = obj.generate_until([request(0, simple=tuple_output)])[0]
    assert utils.process_results(doc, [result])["lvomnibench_accuracy"]["score"] == 1
    assert seen["video"] == {"type": "video", "video": utils.video_path(doc)}
    generation = seen["generation"]
    assert generation["return_audio"] is False and generation["thinker_do_sample"] is False
    assert generation["use_audio_in_video"] is has_audio and generation["thinker_max_new_tokens"] == 100
    assert "temperature" not in generation and "max_new_tokens" not in generation and "do_sample" not in generation
    if family == "qwen3_omni":
        assert obj.model.thinker.nframes == 768
        assert generation["speaker"] == "Ethan" and generation["thinker_return_dict_in_generate"] is True
    obj.max_num_frames, obj.fps = 64, 1.0
    obj.generate_until([request(0, max_new_tokens=80)])
    assert seen["video"]["max_frames"] == 64 and seen["video"]["fps"] == 1.0
    generation = seen["generation"]
    assert generation["return_audio"] is False and generation["thinker_do_sample"] is False
    assert generation["thinker_max_new_tokens"] == 80
    assert "temperature" not in generation and "max_new_tokens" not in generation and "do_sample" not in generation


@pytest.mark.parametrize("family", ["qwen2_5_omni", "qwen3_omni"])
@pytest.mark.parametrize("generation,expected_max_new_tokens", [({}, 100), ({"max_new_tokens": 80}, 80)])
def test_transformers_4573_thinker_generation_precedence(doc, monkeypatch, family, generation, expected_max_new_tokens):
    seen = {}

    def thinker_generate(**kwargs):
        seen.update(kwargs)
        ids = torch.tensor([[1, 2, 3, 4, 5]])
        return SimpleNamespace(sequences=ids) if family == "qwen3_omni" else ids

    class Omni:
        device, dtype = "cpu", torch.bfloat16

        def __init__(self):
            self.thinker = SimpleNamespace(generate=thinker_generate)

        def generate(self, input_ids=None, speaker=None, use_audio_in_video=False,
                     return_audio=False, thinker_max_new_tokens=1024, **kwargs):
            # Both Transformers 4.57.3 wrappers give explicit thinker defaults
            # precedence over unprefixed shared kwargs, including token limits.
            thinker_kwargs = {"max_new_tokens": thinker_max_new_tokens}
            shared_kwargs = {"use_audio_in_video": use_audio_in_video}
            for key, value in kwargs.items():
                if key.startswith("thinker_"):
                    thinker_kwargs[key[len("thinker_"):]] = value
                else:
                    shared_kwargs[key] = value
            for key, value in shared_kwargs.items():
                if key not in thinker_kwargs:
                    thinker_kwargs[key] = value
            result = self.thinker.generate(input_ids=input_ids, **thinker_kwargs)
            return (result, None) if family == "qwen3_omni" else result

    class Processor:
        def apply_chat_template(self, *args, **kwargs):
            return "prompt"

        def __call__(self, **kwargs):
            return Inputs()

        def batch_decode(self, *args, **kwargs):
            return ["C"]

    obj = engine([doc], family)
    obj._has_audio = lambda path: True
    obj.model = Omni()
    obj.processor = Processor()
    monkeypatch.setattr(model, "process_mm_info", lambda *args, **kwargs: (None, None, None))
    assert obj._generate_response(doc, utils.video_path(doc), generation) == "C"
    assert seen["max_new_tokens"] == expected_max_new_tokens
    assert seen["do_sample"] is False


@pytest.mark.parametrize("family", ["qwen2_5_omni", "qwen3_omni"])
@pytest.mark.parametrize("audio", [None, True, "true", False, 0, "false"])
def test_loader_wrapper_compatibility_and_data_parallelism(monkeypatch, family, audio):
    calls, disabled = [], []
    core = SimpleNamespace(disable_talker=lambda: disabled.append(True))
    processor = SimpleNamespace(tokenizer=object())
    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: calls.append(kwargs) or core)
    proc_loader = SimpleNamespace(from_pretrained=lambda *args: processor)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        Qwen2_5OmniForConditionalGeneration=loader, Qwen2_5OmniProcessor=proc_loader,
        Qwen3OmniMoeForConditionalGeneration=loader, Qwen3OmniMoeProcessor=proc_loader))
    monkeypatch.setitem(sys.modules, "accelerate", SimpleNamespace(
        Accelerator=lambda: SimpleNamespace(process_index=1, num_processes=2, device="cuda:1")))
    cls = model.OfficialLVOmniBenchQwen3 if family == "qwen3_omni" else model.OfficialLVOmniBench
    monkeypatch.setenv("ALLOW_VISUAL_ONLY", "1")
    obj = cls(pretrained="weights", use_audio_in_video=audio)
    assert obj.use_audio_in_video is (audio in (None, True, "true"))
    assert obj._model is core and obj.tokenizer is processor.tokenizer and obj.batch_size_per_gpu == 1
    assert obj.rank == 1 and obj.world_size == 2 and obj.is_simple is False
    assert calls == [{"torch_dtype": "auto" if family == "qwen3_omni" else torch.bfloat16,
                      "device_map": "cuda:1", "attn_implementation": "flash_attention_2"}]
    assert disabled == [True]


def test_failures_are_excluded_and_interrupts_propagate(doc, monkeypatch):
    prepare_video(doc)
    rows = [{**doc, "video_id": "missing"}, doc, doc]
    obj = engine(rows)
    calls, emptied = [], []

    def generate(*args):
        calls.append(1)
        if len(calls) == 1:
            raise torch.OutOfMemoryError("OOM")
        return ""

    monkeypatch.setattr(obj, "_generate_response", generate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(True))
    outputs = obj.generate_until([request(i) for i in range(3)])
    records = [utils.process_results(row, [out])["lvomnibench_accuracy"] for row, out in zip(rows, outputs)]
    assert [r["excluded"] for r in records] == [True, True, False]
    assert records[1]["reason"].startswith("inference_error:OutOfMemoryError:")
    assert records[2]["invalid"] == 1 and emptied == [True]
    with pytest.raises(ValueError, match="greedy"):
        obj.generate_until([request(0, do_sample=True)])

    def interrupt(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(obj, "_generate_response", interrupt)
    with pytest.raises(KeyboardInterrupt):
        obj.generate_until([request(1)])


def test_scoped_runner_passthrough_and_restoration(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        assert models.get_model("qwen3_omni", True) is model.OfficialLVOmniBenchQwen3
        return "wrapper"

    def cli():
        for name in ("qwen2_5_omni", "qwen2_5_omni_chat"):
            assert models.get_model(name) is model.OfficialLVOmniBench
        for name in ("qwen3_omni", "qwen3_omni_chat"):
            assert models.get_model(name) is model.OfficialLVOmniBenchQwen3
        assert models.get_model("omnispeed", True) == "wrapper"
        assert models.get_model("omnispeed_vlm") == "wrapper"
        with pytest.raises(ValueError):
            models.get_model("other")

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original and calls == [("omnispeed", True), ("omnispeed_vlm", False)]


def test_registration_and_real_framework_evaluation(doc, tmp_path, monkeypatch):
    from lmms_eval import evaluator, utils as framework_utils
    from lmms_eval.api.task import ConfigurableMessagesTask
    from lmms_eval.tasks import TaskManager

    root = tmp_path / "LVOmniBench"
    root.mkdir()
    rows = [{**doc, "video_id": name} for name in ("video_0", "missing", "video_1", "video_2")]
    (root / "data.json").write_text(json.dumps(rows))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    config = framework_utils.load_yaml_config(str(TASK_DIR / "omnispeed_lvomnibench.yaml"))
    assert config["generation_kwargs"] == {"max_new_tokens": 100, "temperature": 0, "do_sample": False}
    assert config["cluster_key"] == "video_id" and config["metadata"]["requires_audio"] is True
    assert len(config["metric_list"]) == 15
    assert {m["metric"] for m in config["metric_list"]} == set(utils.SLICE_METRICS) | {
        "accuracy_all", "lvomnibench_accuracy", "invalid_response_rate", "evaluated_count", "excluded_count"}
    manager = TaskManager(include_defaults=False, include_path=str(TASK_DIR))
    assert utils.TASK_NAME in manager.all_tasks
    assert not (TASK_DIR.parent / "lvomnibench").exists()
    config["dataset_kwargs"]["cache_dir"] = str(tmp_path / "cache")
    task = ConfigurableMessagesTask(config=config)
    rows = list(task.test_docs())
    for row in (rows[0], rows[2], rows[3]):
        prepare_video(row)
    outputs = iter(["C", "Because...", "A"])
    obj = engine(rows)
    obj._generate_response = lambda *args: next(outputs)
    obj.clean = lambda: None
    task.set_fewshot_seed(0)
    result = evaluator.evaluate(lm=obj, task_dict={utils.TASK_NAME: task}, bootstrap_iters=0, log_samples=True)
    score = result["results"][utils.TASK_NAME]
    assert score["lvomnibench_accuracy,none"] == pytest.approx(100 / 3)
    assert score["invalid_response_rate,none"] == pytest.approx(100 / 3)
    assert score["evaluated_count,none"] == 3 and score["excluded_count,none"] == 1
    assert score["difficulty_low,none"] == pytest.approx(100 / 3)
    assert len(result["samples"][utils.TASK_NAME]) == 4


@pytest.mark.parametrize("response,expected", [
    ("I choose C", "C"), ("I select C", "C"), ("I pick C", "C"),
    ("The answer is C (Mother)", "C"), ("<answer>C. Mother</answer>", "C"),
    ("The host runs an a/b test. The answer is C.", "C"),
    ("A dog", None), ("The answer is a dog.", None), ("A or B", None), ("B is wrong.", None),
])
def test_choice_marker_regressions(response, expected):
    assert utils.extract_choice_answer(response) == expected


@pytest.mark.parametrize("value", [False, 0, "false", "0"])
def test_visual_only_requires_explicit_opt_in(monkeypatch, value):
    monkeypatch.delenv("ALLOW_VISUAL_ONLY", raising=False)
    with pytest.raises(ValueError, match="ALLOW_VISUAL_ONLY"):
        model.OfficialLVOmniBench(use_audio_in_video=value)


def test_accuracy_all_includes_failures(doc):
    good = utils.process_results(doc, [utils.encode_result("C")])
    failed = utils.process_results(doc, [utils.encode_result(failed=True)])
    assert utils.aggregate_accuracy([good['lvomnibench_accuracy'], failed['lvomnibench_accuracy']]) == 100
    assert utils.aggregate_accuracy_all([good["accuracy_all"], failed["accuracy_all"]]) == 50
    assert failed["accuracy_all"]["score"] == 0


@pytest.mark.parametrize("response,expected", [
    ("B. Option A is correct", None), ("B. (A) is correct", None),
    ("B\n</answer>", None), ("<answer>\nB", None), ("B. A is better", None),
    ("< answer>B", None), ("B< / answer>", None),
    ("<answer><answer>B</answer>", None),
    ("The answer is C. Option (A) is wrong.", "C"),
    ("The answer is C. Option A. is incorrect.", "C"),
    ("B. Choice of music", "B"),
    ("B. To the right of the woman. This is the best option because it matches.", "B"),
    ("The answer is C because there are two socks.", "C"),
    ("The answer is B. The host runs an a/b test.", "B"),
    ("I choose C.", "C"), ("The answer is C (Mother)", "C"),
    ("<answer>C. Mother</answer>", "C"),
    ("B. A woman is singing.", "B"), ("B. Option A is not correct.", "B"),
    ("B. (A) is false.", "B"), ("B. Choice C is invalid.", "B"),
])
def test_contradictory_choices_and_malformed_answer_tags(response, expected):
    assert utils.extract_choice_answer(response) == expected
