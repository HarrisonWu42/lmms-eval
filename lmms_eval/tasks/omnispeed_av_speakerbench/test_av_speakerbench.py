"""CPU contracts for local data, strict scoring and the three modality tasks."""

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from lmms_eval.tasks.omnispeed_av_speakerbench import run, utils


@pytest.fixture
def doc(tmp_path, monkeypatch):
    monkeypatch.delenv("AV_SPEAKERBENCH_DATA_DIR", raising=False)
    return {
        "question_id": "q1", "video_id": "clip", "question": "Who is speaking?",
        "choices": "['A. The woman', 'B. The child', 'C. The man in blue', 'D. Nobody']",
        "answer": "C", "category": "Speaker-centric", "task_id": "Speaker Detection",
        "sub_category": "Speaker Detection", "audio_visual_path": "audiovisual/clip.mp4",
        "visual_path": "visual_only/clip.mp4", "audio_path": "audio_only/clip.wav",
        "media_root": str(tmp_path),
    }


def prepare_media(doc):
    import wave

    for field in ("audio_visual_path", "visual_path", "audio_path"):
        path = Path(doc["media_root"]) / doc[field]
        path.parent.mkdir(parents=True, exist_ok=True)
        if field == "audio_path":
            with wave.open(str(path), "wb") as output:
                output.setnchannels(2)
                output.setsampwidth(2)
                output.setframerate(16000)
                output.writeframes(b"\0\0" * 320)
        else:
            path.write_bytes(b"video-fixture")


def test_exact_figure7_prompt_and_choices(doc):
    expected = (
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n"
        "Who is speaking?\nA. The woman\nB. The child\nC. The man in blue\nD. Nobody\nThe best answer is:"
    )
    assert utils.doc_to_text_av(doc) == expected
    assert utils.doc_to_text_audio(doc) == expected.replace("based on the video", "based on the audio clip")
    assert utils.doc_to_text_visual(doc) == expected.replace("based on the video", "based on the silent visual clip")
    assert utils.doc_to_text_av({**doc, "answer": "A", "explanation": "SECRET"}) == expected
    choices, mapping = utils.parse_choices(doc["choices"])
    assert utils.parse_choices(tuple(choices)) == (choices, mapping)
    assert utils.parse_choices([choice.replace(". ", ".", 1) for choice in choices]) == (choices, mapping)


@pytest.mark.parametrize("choices", ["not a list", "['A. one']", ["B. one"] * 4, "[1, 2, 3, 4]", "__import__('os').getcwd()"])
def test_invalid_choice_schema(choices):
    with pytest.raises(ValueError):
        utils.parse_choices(choices)


@pytest.mark.parametrize("response,expected", [
    (None, ""), (23, ""), ("", ""), (" \n ", ""),
    ("It is a woman...", ""), ("A dog is barking", ""), ("A or B", ""), ("A/B", ""),
    ("Answer: A or B", ""), ("Answer: A/B", ""), ("Answer: A. Or B.", ""),
    ("Answer: A. B might also work.", ""), ("Option: a woman", ""),
    ("<think>A</think> C", "C"), ("<think>truncated", ""), ("<think", ""),
    ("C </think>", ""), ("<THINK>A</THINK> C", "C"),
    ("<think>A</think><think>B</think> D", "D"),
    ("<answer>A</answer><answer>C</answer>", "C"),
    ("The best answer is: B.", "B"), ("**D**", "D"), ("`C`", "C"),
    (r"\boxed{\text{C}}", "C"), (r"\boxed{B}", "B"),
    ("C. The man in blue", "C"), ("the man IN blue.", "C"),
    ("C. The woman", ""), ("The best answer is: C. The man in blue", "C"),
    ("The best answer is: C. The woman", ""),
    ("The best answer is: C. Because the woman and the man are talking.", "C"),
    ("The best answer is: C. Because the woman or the man is talking.", "C"),
    ("The best answer is: C. and the woman", ""),
    ("The best answer is: C. OR the woman", ""),
    ("The best answer is: C. The woman/man", ""),
    ("The best answer is: C. The woman chose A", ""),
    ("The answer is option C.", "C"), ("The answer is choice C.", "C"),
    ("The answer is: option C.", "C"),
    ("I choose C", "C"), ("Choice: (D)", "D"),
    ("Answer: A.\nThe correct answer is: C.", "C"),
    ("Answer: A.\nAnswer: A or B", ""),
    ("There is a woman.\n\nC\n\n", "C"), ("c", "C"), ("E", ""),
])
def test_parser_regressions(doc, response, expected):
    _, choices = utils.parse_choices(doc["choices"])
    assert utils.parse_answer(response, choices) == expected
    scored = utils.process_results(doc, [response])
    assert scored["accuracy"]["score"] == int(expected == "C")
    assert scored["invalid_response_rate"]["score"] == int(not expected)


def test_no_a_fallback_or_ambiguous_option_body(doc):
    assert utils.process_results({**doc, "answer": "A"}, [""])["accuracy"]["score"] == 0
    assert utils.process_results(doc, [])["invalid_response_rate"]["score"] == 1
    assert utils.parse_answer("same", {"A": "same", "B": "same", "C": "different", "D": "last"}) == ""


@pytest.mark.parametrize("prefix", ["", "The best answer is: "])
@pytest.mark.parametrize("label", ["C.", "(C)", "[C]", "C)", "C:"])
def test_exact_option_label_formats_and_contradictions(doc, prefix, label):
    _, choices = utils.parse_choices(doc["choices"])
    assert utils.parse_answer(f"{prefix}{label} The man in blue", choices) == "C"
    assert utils.parse_answer(f"{prefix}{label} The woman", choices) == ""


@pytest.mark.parametrize("task_id", [None, ""])
def test_empty_task_id_uses_sub_category(doc, task_id):
    result = utils.process_results({**doc, "task_id": task_id, "sub_category": "Activity Recogntion", "category": "Visual-centric"}, ["C"])
    assert result["accuracy"]["task_id"] == "Activity Recognition"
    assert utils.aggregate_activity_recognition([result["Activity_Recognition"]]) == 100


@pytest.mark.parametrize("suffix,cluster_key", [("", "audio_visual_path"), ("_audio", "audio_path"), ("_visual", "visual_path")])
def test_actual_stderr_uses_clip_clusters_for_each_modality(doc, monkeypatch, suffix, cluster_key):
    import math
    from statistics import stdev

    from lmms_eval import utils as framework_utils
    from lmms_eval.api.metrics import clustered_stderr
    from lmms_eval.evaluator_utils import TaskOutput

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", doc["media_root"])
    config = framework_utils.load_yaml_config(str(Path(__file__).with_name(f"omnispeed_av_speakerbench{suffix}.yaml")))
    assert config["cluster_key"] == cluster_key
    aggregation = {metric["metric"]: metric["aggregation"] for metric in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    expected = {}
    for category, task, scores in (
        ("Speaker-centric", "Speaker Detection", [1, 1, 0, 0]),
        ("Visual-centric", "Activity Recogntion", [1, 0, 1, 0]),
    ):
        category_key = category.replace("-", "_")
        task_key = task.replace("Recogntion", "Recognition").replace(" ", "_")
        for index, score in enumerate(scores):
            clip = f"{category}-{index // 2}"
            row = {
                **doc, "category": category, "task_id": task,
                "audio_visual_path": f"audiovisual/{clip}.mp4",
                "audio_path": f"audio_only/{clip}.wav", "visual_path": f"visual_only/{clip}.mp4",
            }
            metrics = utils.process_results(row, ["C" if score else "B"])
            assert set(metrics) == {"accuracy", "invalid_response_rate", category_key, task_key}
            for metric, value in metrics.items():
                output.sample_metrics[(metric, "none")].append(value)
            for metric in ("accuracy", category_key, task_key):
                assert metrics[metric][cluster_key] == row[cluster_key]
                expected.setdefault(metric, []).append((score, row[cluster_key]))
    output.calculate_aggregate_metric(bootstrap_iters=0)
    output.calculate_clt_aggregate_metric()
    for metric, pairs in expected.items():
        scores, clusters = zip(*pairs)
        assert output.agg_metrics[f"{metric},none"] == pytest.approx(100 * sum(scores) / len(scores))
        assert output.agg_metrics[f"{metric}_stderr_clt,none"] == pytest.approx(stdev(scores) / math.sqrt(len(scores)))
        assert output.agg_metrics[f"{metric}_stderr_clustered,none"] == pytest.approx(clustered_stderr(scores, clusters))


@pytest.mark.parametrize("category,tasks", [
    ("Speaker-centric", ["Speaker Detection", "Speaker Recognition", "Speaker Counting"]),
    ("Visual-centric", ["Attribute Recognition", "Activity Recogntion", "Visual Counting"]),
    ("Audio-centric", ["Speech Recognition", "Speech Duration", "Speech Pitch", "Speech Rate", "Speech Intensity", "Speech Counting"]),
])
def test_subset_emission_and_micro_averages(doc, category, tasks):
    category_key = category.replace("-", "_")
    for task in tasks:
        row = {**doc, "category": category, "task_id": task}
        normalized = task.replace("Recogntion", "Recognition")
        task_key = normalized.replace(" ", "_")
        right, wrong = [utils.process_results(row, [response]) for response in ("C", "")]
        assert set(right) == {"accuracy", "invalid_response_rate", category_key, task_key}
        assert right["accuracy"]["task_id"] == normalized
        for key in (category_key, task_key):
            aggregate = getattr(utils, "aggregate_" + key.lower())
            assert aggregate([right[key]]) == 100.0
            assert aggregate([right[key], wrong[key], wrong[key]]) == pytest.approx(100 / 3)
            assert aggregate([]) == 0.0
    unknown = utils.process_results({**doc, "category": "unknown", "task_id": "unknown"}, ["C"])
    assert set(unknown) == {"accuracy", "invalid_response_rate"}


def test_overall_micro_and_full_breakdown_logging(doc, monkeypatch):
    logs = []
    monkeypatch.setattr(utils.eval_logger, "info", lambda *args: logs.append(args))
    outputs = [utils.process_results(doc, [response]) for response in ("C", "", "A")]
    assert utils.aggregate_accuracy([row["accuracy"] for row in outputs]) == pytest.approx(100 / 3)
    assert utils.aggregate_invalid_rate([row["invalid_response_rate"] for row in outputs]) == pytest.approx(100 / 3)
    assert {entry[3] for entry in logs} == set(utils.CATEGORY_METRICS) | set(utils.TASK_METRICS)
    assert utils.aggregate_accuracy([]) == utils.aggregate_invalid_rate([]) == 0.0


@pytest.mark.parametrize("mode,field,kind", [
    ("av", "audio_visual_path", "video"), ("audio", "audio_path", "audio"), ("visual", "visual_path", "video"),
])
def test_messages_and_call_time_media_root(doc, tmp_path, monkeypatch, mode, field, kind):
    from lmms_eval.protocol import ChatMessages

    prepare_media(doc)
    builder = getattr(utils, "doc_to_messages_" + mode)
    messages = builder(doc)
    path = str(Path(doc["media_root"]) / doc[field])
    assert messages == [{"role": "user", "content": [
        {"type": kind, "url": path}, {"type": "text", "text": getattr(utils, "doc_to_text_" + mode)(doc)},
    ]}]
    assert ChatMessages(messages=messages).to_hf_messages()[0]["content"][0] == {"type": kind, kind: path}
    alternate = tmp_path / "alternate"
    prepare_media({**doc, "media_root": str(alternate)})
    monkeypatch.setenv("AV_SPEAKERBENCH_DATA_DIR", str(alternate))
    assert builder(doc)[0]["content"][0]["url"] == str(alternate / doc[field])


@pytest.mark.parametrize("mode,field", [("audiovisual", "audio_visual_path"), ("audio", "audio_path"), ("visual", "visual_path")])
@pytest.mark.parametrize("empty", [False, True])
def test_missing_and_empty_media_fail(doc, mode, field, empty):
    path = Path(doc["media_root"]) / doc[field]
    if empty:
        path.parent.mkdir(parents=True)
        path.touch()
    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        getattr(utils, "doc_to_" + mode)(doc)
    message_mode = "av" if mode == "audiovisual" else mode
    with pytest.raises(FileNotFoundError, match="Missing or empty"):
        getattr(utils, "doc_to_messages_" + message_mode)(doc)


def test_simple_audio_waveform(doc):
    import numpy as np

    prepare_media(doc)
    audio = utils.doc_to_audio(doc)[0]
    assert audio["sampling_rate"] == 16000
    assert audio["array"].shape == (160,) and audio["array"].dtype == np.float32


@pytest.mark.parametrize("root", ["", "${OMNISPEED_DATA_ROOT}/AV-SpeakerBench", "${UNSET_AV_ROOT}"])
def test_unresolved_root_fails_before_mapping(monkeypatch, root):
    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    monkeypatch.delenv("UNSET_AV_ROOT", raising=False)
    with pytest.raises(ValueError, match="OMNISPEED_DATA_ROOT"):
        utils.process_docs(None, {"data_dir": root})


@pytest.mark.parametrize("mode,suffix,cluster", [
    ("av", "", "audio_visual_path"), ("audio", "-Audio", "audio_path"), ("visual", "-Visual", "visual_path"),
])
def test_registration_and_local_csv_pipeline(doc, tmp_path, monkeypatch, mode, suffix, cluster):
    from lmms_eval import utils as framework_utils
    from lmms_eval.api.task import ConfigurableMessagesTask
    from lmms_eval.tasks import TaskManager

    root = tmp_path / "AV-SpeakerBench"
    root.mkdir()
    row = {key: value for key, value in doc.items() if key != "media_root"}
    with (root / "test.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(row))
        writer.writeheader()
        writer.writerows([row, {**row, "question_id": "q2", "category": "Visual-centric", "task_id": "Activity Recogntion"}])
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    manager = TaskManager(include_defaults=False, include_path=str(Path(__file__).parent))
    assert set(manager.all_tasks) == {utils.TASK_NAME, utils.TASK_NAME + "-Audio", utils.TASK_NAME + "-Visual"}
    filename = "omnispeed_av_speakerbench" + ("_" + mode if suffix else "") + ".yaml"
    config = framework_utils.load_yaml_config(str(Path(__file__).with_name(filename)))
    assert config["task"] == utils.TASK_NAME + suffix
    assert config["dataset_path"] == "csv" and config["dataset_kwargs"]["data_files"] == {"test": "test.csv"}
    assert config["cluster_key"] == cluster and config["num_fewshot"] == 0 and config["reasoning_tags"] == "none"
    assert config["generation_kwargs"] == {"max_new_tokens": 1024, "temperature": 0, "top_p": 1.0, "num_beams": 1, "do_sample": False}
    assert config["metadata"]["modality"] == ("audiovisual" if mode == "av" else mode)
    assert config["metadata"]["use_audio_in_video"] is (mode == "av")
    assert config["metadata"]["requires_audio"] is (mode != "visual")
    assert config["metadata"]["official_revision"] == "533d8a3749035f3f0448170cfe7fd220f523de82"
    assert config["metadata"]["runner"] == "lmms_eval.tasks.omnispeed_av_speakerbench.run"
    metrics = {metric["metric"]: metric for metric in config["metric_list"]}
    assert set(metrics) == {"accuracy", "invalid_response_rate", *utils.CATEGORY_METRICS.values(), *utils.TASK_METRICS.values()}
    assert metrics["invalid_response_rate"]["higher_is_better"] is False
    config["dataset_kwargs"]["cache_dir"] = str(tmp_path / "cache")
    task = ConfigurableMessagesTask(config=config)
    rows = list(task.test_docs())
    assert [row["question_id"] for row in rows] == ["q1", "q2"]
    assert all(row["media_root"] == str(root) for row in rows)
    prepare_media(rows[0])
    assert task.doc_to_text(rows[0]) == getattr(utils, "doc_to_text_" + mode)(rows[0])
    messages = task.doc_to_messages(rows[0])
    assert messages[0]["content"][0]["url"] == str(root / rows[0][cluster])
    outcomes = [task.process_results(row, [answer]) for row, answer in zip(rows, ("", "C"))]
    assert metrics["accuracy"]["aggregation"]([row["accuracy"] for row in outcomes]) == 50
    assert metrics["Activity_Recognition"]["aggregation"]([row["Activity_Recognition"] for row in outcomes if "Activity_Recognition" in row]) == 100
    assert "Speaker_Detection" not in outcomes[1] and "Activity_Recognition" not in outcomes[0]


@pytest.fixture
def runner_backends(monkeypatch):
    monkeypatch.delenv("ALLOW_VISUAL_ONLY", raising=False)

    class Backend:
        def __init__(self, **kwargs):
            self.init_kwargs = kwargs
            self.fps = kwargs.get("fps")
            self.video_kwargs = {"min_pixels": 1024}
            self.use_audio_in_video = kwargs.get("use_audio_in_video")
            self.max_num_frames = kwargs.get("max_num_frames", 128)
            self.calls = []

        def generate_until(self, requests):
            self.calls.append((self.use_audio_in_video, list(requests)))
            return [f"{request.task_name}:{self.use_audio_in_video}" for request in requests]

    class Wrapped:
        def __init__(self, **kwargs):
            self._inner = Backend(**kwargs)

        def generate_until(self, requests):
            return self._inner.generate_until(requests)

    return Backend, Wrapped


def runner_request(suffix=""):
    return SimpleNamespace(task_name=utils.TASK_NAME + suffix)


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("settings,expected", [({}, 1.0), ({"fps": None}, 1.0), ({"fps": 3}, 3)])
def test_runner_sampling_defaults_and_explicit_override(runner_backends, wrapped, settings, expected):
    model = run.wrap_model_class(runner_backends[wrapped])(**settings)
    backend = getattr(model, "_inner", model)
    assert backend.fps == backend.video_kwargs["fps"] == backend.init_kwargs["fps"] == expected
    assert backend.video_kwargs["min_pixels"] == 1024
    assert "max_frames" not in backend.video_kwargs


@pytest.mark.parametrize("field", ["max_frames", "max_num_frames"])
@pytest.mark.parametrize("value", [0, 8, "16"])
def test_runner_rejects_explicit_small_frame_caps(runner_backends, field, value):
    with pytest.raises(ValueError, match="<= 16"):
        run.wrap_model_class(runner_backends[0])(**{field: value})


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("source", ["max_frames", "max_num_frames", "video_kwargs"])
def test_runner_checks_backend_frame_caps(runner_backends, wrapped, source):
    class Capped(runner_backends[wrapped]):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            backend = getattr(self, "_inner", self)
            setattr(backend, source, {"max_frames": 16} if source == "video_kwargs" else 16)

    with pytest.raises(ValueError, match="<= 16"):
        run.wrap_model_class(Capped)()


@pytest.mark.parametrize("field", ["max_frames", "max_num_frames"])
def test_runner_preserves_larger_explicit_frame_caps(runner_backends, field):
    model = run.wrap_model_class(runner_backends[0])(**{field: 32})
    assert model.max_num_frames == 32


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("value", [False, 0, "False", "0"])
def test_runner_rejects_muted_av_unless_explicit_ablation(runner_backends, monkeypatch, wrapped, value):
    model = run.wrap_model_class(runner_backends[wrapped])(use_audio_in_video=value)
    backend = getattr(model, "_inner", model)
    with pytest.raises(ValueError, match="ALLOW_VISUAL_ONLY=1"):
        model.generate_until([runner_request()])
    assert backend.calls == []
    monkeypatch.setenv("ALLOW_VISUAL_ONLY", "1")
    assert model.generate_until([runner_request()]) == [utils.TASK_NAME + ":False"]
    assert backend.calls[-1][0] is False


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("value", [None, True, False, "True", "0"])
def test_runner_ablation_audio_policy_and_mixed_requests(runner_backends, wrapped, value):
    model = run.wrap_model_class(runner_backends[wrapped])(use_audio_in_video=value)
    backend = getattr(model, "_inner", model)
    requests = [runner_request("-Visual"), runner_request("-Audio")]
    if value is None or value is True or value == "True":
        requests = [runner_request(), *requests, runner_request()]
    expected = [request.task_name == utils.TASK_NAME for request in requests]
    assert model.generate_until(requests) == [f"{request.task_name}:{audio}" for request, audio in zip(requests, expected)]
    assert all(audio is (request.task_name == utils.TASK_NAME) for audio, group in backend.calls for request in group)
    assert backend.use_audio_in_video == value  # Each invocation restores the underlying adapter policy.
    assert model.generate_until([]) == []


def test_runner_restores_audio_policy_on_generation_error(runner_backends):
    class Failing(runner_backends[0]):
        def generate_until(self, requests):
            assert self.use_audio_in_video is False
            raise RuntimeError("generation failed")

    model = run.wrap_model_class(Failing)(use_audio_in_video=True)
    with pytest.raises(RuntimeError, match="generation failed"):
        model.generate_until([runner_request("-Visual")])
    assert model.use_audio_in_video is True
    with pytest.raises(ValueError, match="accepts only"):
        model.generate_until([SimpleNamespace(task_name="other")])


def test_runner_model_names_and_scoped_factory(monkeypatch, runner_backends):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        return runner_backends[0]

    def cli():
        for name in ("qwen2_5_omni", "qwen2_5_omni_chat", "qwen3_omni", "qwen3_omni_chat"):
            assert isinstance(models.get_model(name)(), run.OfficialAVSpeakerBench)
        with pytest.raises(ValueError, match="supports"):
            models.get_model("other")

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original
    assert calls == [("qwen2_5_omni", False)] * 2 + [("qwen3_omni", False)] * 2


@pytest.mark.parametrize("name", ["omnispeed", "omnispeed_vlm"])
@pytest.mark.parametrize("base_model", ["qwen2_5_omni", "qwen3_omni", "qwen2_5_omni_chat", "qwen3_omni_chat"])
def test_runner_real_omnispeed_passthrough(monkeypatch, runner_backends, name, base_model):
    import torch
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[6]))
    import omnispeed
    from omnispeed.integrations.lmms_eval import OmniSpeedChatLM, OmniSpeedSimpleLM

    monkeypatch.setitem(omnispeed.__dict__, "apply", lambda *args, **kwargs: SimpleNamespace(set_next_sample_key=lambda key: None))

    class Backend(runner_backends[0]):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.task_dict = {}
            self.model = torch.nn.Linear(1, 1)
            self.batch_size_per_gpu = kwargs["batch_size"]

    calls = []

    def original(model_name, force_simple=False):
        calls.append((model_name, force_simple))
        if model_name.endswith("_chat"):
            raise ValueError(f"Model {model_name!r} not found")
        return {"omnispeed": OmniSpeedChatLM, "omnispeed_vlm": OmniSpeedSimpleLM}.get(model_name, Backend)

    def cli():
        wrapped = models.get_model(name)(base_model=base_model, batch_size=4)
        assert isinstance(wrapped, OmniSpeedSimpleLM if name == "omnispeed_vlm" else OmniSpeedChatLM)
        assert not isinstance(wrapped, run.OfficialAVSpeakerBench)
        assert isinstance(wrapped._inner, run.OfficialAVSpeakerBench)
        assert type(wrapped._inner).__mro__.count(run.OfficialAVSpeakerBench) == 1
        assert wrapped._inner.fps == wrapped._inner.video_kwargs["fps"] == 1.0
        assert wrapped._inner.init_kwargs["batch_size"] == 4
        assert wrapped.generate_until([runner_request()]) == [utils.TASK_NAME + ":True"]
        assert wrapped.generate_until([runner_request("-Visual")]) == [utils.TASK_NAME + "-Visual:False"]
        monkeypatch.delenv("ALLOW_VISUAL_ONLY", raising=False)
        muted = models.get_model(name)(base_model=base_model, batch_size=1, use_audio_in_video=False)
        with pytest.raises(ValueError, match="requires use_audio_in_video=True"):
            muted.generate_until([runner_request()])
        for unsupported in ("dummy", "qwen2_5_vl"):
            with pytest.raises(ValueError, match="supports"):
                models.get_model(name)(base_model=unsupported, batch_size=1)

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original
    assert calls == [(name, False), (base_model.removesuffix("_chat"), False)] * 2 + [(name, False)] * 2


@pytest.mark.parametrize("cluster_key", ['audio_visual_path', 'audio_path', 'visual_path'])
def test_invalid_rate_clt_and_clustered(doc, cluster_key):
    import numpy as np
    from lmms_eval.api.metrics import clustered_stderr
    from lmms_eval.evaluator_utils import TaskOutput

    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: {"invalid_response_rate": utils.aggregate_invalid_rate}),
                        task_config={"cluster_key": cluster_key})
    values = [0, 0, 1, 1, 1, 0]
    clusters = ["first"] * 3 + ["second"] * 3
    for invalid, cluster in zip(values, clusters):
        row = {**doc, cluster_key: cluster}
        record = utils.process_results(row, ["" if invalid else "B"])["invalid_response_rate"]
        assert record["score"] == invalid and record[cluster_key] == cluster
        output.sample_metrics[("invalid_response_rate", "none")].append(record)
    output.calculate_clt_aggregate_metric()
    assert output.agg_metrics["invalid_response_rate_stderr_clt,none"] == pytest.approx(np.std(values, ddof=1) / np.sqrt(6))
    assert output.agg_metrics["invalid_response_rate_stderr_clustered,none"] == pytest.approx(clustered_stderr(values, clusters))
    records = output.sample_metrics[("invalid_response_rate", "none")]
    assert utils.aggregate_invalid_rate(records) == utils.aggregate_invalid_rate(values) == 50

@pytest.mark.parametrize("explanation,expected", [
    ("A woman in a red shirt is speaking.", "B"),
    ("A or C", ""), ("Option A is wrong", ""), ("Not A.", ""), ("A/C", ""),
    ("The woman", ""),
])
def test_uppercase_article_explanation(doc, explanation, expected):
    _, choices = utils.parse_choices(doc["choices"])
    assert utils.parse_answer("The best answer is: B. " + explanation, choices) == expected

@pytest.mark.parametrize("response", ["<answer>\nB", "B\n</answer>", "< ANSWER>\nB", "B\n< / answer>"])
def test_review_malformed_answer_tags(doc, response):
    _, choices = utils.parse_choices(doc["choices"])
    assert utils.parse_answer(response, choices) == ""
