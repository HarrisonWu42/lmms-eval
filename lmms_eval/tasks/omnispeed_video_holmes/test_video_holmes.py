"""Task regressions; optional HOLMES_OFFICIAL_* variables enable full-corpus checks."""

import ast
import json
import os
import random
import re
import subprocess
import textwrap
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from lmms_eval.tasks.omnispeed_video_holmes import run as runner
from lmms_eval.tasks.omnispeed_video_holmes import utils as holmes

TASK_DIR = Path(__file__).parent


@pytest.fixture(autouse=True)
def clear_media_override(monkeypatch):
    monkeypatch.delenv("VIDEO_HOLMES_VIDEO_DIR", raising=False)


@pytest.fixture
def raw():
    return {
        "video ID": "clip", "Question ID": 1, "Question Type": "SR",
        "Question": "Where is the object?",
        "Options": dict(zip("ABCDEF", ["left", "right", "above", "below", "inside", "outside"])),
        "Answer": "C", "Explanation": "SECRET_GOLD_EXPLANATION",
    }


@pytest.fixture
def doc(raw, tmp_path):
    return {**raw, "media_root": str(tmp_path)}


@pytest.mark.parametrize("response, expected", [
    ("A", "A"), ("b", "WRONG"), ("C.", "C"), ("(D)", "D"), ("[E]", "E"), (" F! ", "F"),
    ("**C**", "C"), ("`C`", "C"), (r"\boxed{C}", "C"),
    ("Answer: C", "A"), ("The answer is C", "C"), ("Final Answer: C.", "A"),
    ("The correct answer is (C).", "C"),
    ("<answer>C</answer>", "C"), ("<ANSWER> c </ANSWER>", "A"),
    ("<answer>**C**</answer>", "C"), ("<answer>The answer is C.</answer>", "C"),
    ("<think>(A) is unlikely</think><answer>C</answer>", "C"),
    ("<think>Answer: A\nReasoning</think>\nC", "A"),
    ("<answer>A</answer>\n<answer>C</answer>", "C"),
    ("<answer>C</answer>\nAnswer: A", "C"),
    ("Reasoning mentions A.\nFinal answer: C", "A"),
    ("Final answer:\nC", "C"),
    ("", "WRONG"), (None, "WRONG"), (12, "WRONG"), ("  \n ", "WRONG"),
    ("Wrong", "WRONG"), ("WRONG", "WRONG"), ("I cannot determine the answer.", "WRONG"),
    ("Because it happened", "B"), ("A dog is barking", "A"), ("USA", "A"),
    ("A or C", "A"), ("A/C", "A"), ("Answer: A, C", "A"),
    ("A. Incorrect. C. Correct.", "A"), ("Answer: C or D", "C"),
    ("<answer>C or D</answer>", "C"), ("<answer>G</answer>", "WRONG"),
    ("<answer></answer>", "WRONG"), ("<answer>C", "C"),
    ("<answer>C</answer><answer>", "C"),
    ("<answer>C</answer><answer>G</answer>", "WRONG"),
    ("<think>Answer: A", "A"), ("<think><answer>A</answer></think>", "A"),
    ("Answer: (C]", "A"), ("G", "WRONG"), ("The answer is a dog", "WRONG"),
    ("<answer>C. explanation</answer>", "C"),
])
def test_parse_answer(response, expected):
    assert holmes.parse_answer(response) == expected


def test_deterministic_failures_and_no_gold_dependency(doc):
    assert [holmes.parse_answer("") for _ in range(50)] == ["WRONG"] * 50
    for gold in "ABCDEF":
        result = holmes.process_results({**doc, "Answer": gold}, ["<answer>C</answer>"])
        assert result["accuracy"]["pred_answer"] == "C"
        assert result["accuracy"]["score"] == int(gold == "C")
        for outputs in ([], [""], [None], ["WRONG"]):
            invalid = holmes.process_results({**doc, "Answer": gold}, outputs)
            assert invalid["accuracy"]["score"] == 0
            assert invalid["invalid_response_rate"]["score"] == 1


@pytest.mark.parametrize("field,value", [
    ("video ID", "../clip"), ("video ID", ""), ("Question ID", 0),
    ("Question ID", True), ("Question ID", "1"), ("Question", " "),
    ("Question Type", "Unknown"), ("Options", {"A": "one"}),
    ("Answer", "G"), ("Answer", ""),
])
def test_invalid_annotations_fail(raw, field, value):
    raw[field] = value
    with pytest.raises(ValueError):
        holmes._validate_doc(raw)


def test_annotation_processing_preserves_order_and_excludes_explanation(raw, tmp_path):
    from datasets import Dataset

    second = {**raw, "Question ID": 2, "Question Type": "TA", "Answer": "F"}
    rows = holmes.process_docs(Dataset.from_list([second, raw]), {"data_dir": str(tmp_path)})
    assert rows["Question ID"] == [2, 1]
    assert rows["Answer"] == ["F", "C"]
    assert "Explanation" not in rows.column_names
    assert "SECRET_GOLD" not in holmes.doc_to_text(rows[1])
    with pytest.raises(ValueError, match="Duplicate"):
        holmes.process_docs(Dataset.from_list([raw, raw]), {"data_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="empty"):
        holmes.process_docs(Dataset.from_list([]), {"data_dir": str(tmp_path)})
    with pytest.raises(ValueError, match="data_dir"):
        holmes.process_docs(Dataset.from_list([raw]))


def test_question_weighted_accuracy_and_categories(doc):
    rows = [
        holmes.process_results({**doc, "Question ID": i, "Question Type": kind}, [answer])["accuracy"]
        for i, (kind, answer) in enumerate([("SR", "C"), ("SR", "A"), ("SR", ""), ("TA", "C")], 1)
    ]
    assert holmes.aggregate_accuracy(rows) == 50
    assert holmes.aggregate_SR(rows) == pytest.approx(100 / 3)
    assert holmes.aggregate_TA(rows) == 100
    assert holmes.aggregate_CTI(rows) == 0
    assert holmes.aggregate_invalid_rate([row["invalid"] for row in rows]) == 25
    assert holmes.aggregate_accuracy([]) == holmes.aggregate_invalid_rate([]) == 0


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "videos_cropped" / "clip.mp4"
    path.parent.mkdir()
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=12",
        "-t", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ], check=True, capture_output=True)
    return path


def test_video_messages_and_no_sidecars(doc, video):
    from lmms_eval.protocol import ChatMessages

    root = video.parent.parent
    before = sorted(root.rglob("*"))
    assert holmes.doc_to_visual(doc) == [str(video)]
    messages = holmes.doc_to_messages(doc)
    hf = ChatMessages(messages=messages).to_hf_messages()
    assert [part["type"] for part in hf[0]["content"]] == ["video", "text"]
    assert hf[0]["content"][0]["video"] == str(video)
    assert hf[0]["content"][1]["text"] == holmes.doc_to_text(doc)
    assert before == sorted(root.rglob("*"))


def test_author_video_directory_supported(doc, video):
    destination = video.parent.parent / "videos"
    video.parent.rename(destination)
    assert holmes.doc_to_visual(doc) == [str(destination / "clip.mp4")]


@pytest.mark.parametrize("layout,direct", [
    ("videos_cropped", True), ("videos", True),
    ("videos_cropped", False), ("videos", False),
])
def test_media_override_accepts_direct_and_parent_directories(doc, tmp_path, monkeypatch, layout, direct):
    root = tmp_path / "override"
    video_dir = root / layout
    video_dir.mkdir(parents=True)
    (tmp_path / "videos_cropped").mkdir()
    monkeypatch.setenv("VIDEO_HOLMES_VIDEO_DIR", str(video_dir if direct else root))
    # An existing directory is sufficient; individual clips are attempted by inference.
    assert holmes.doc_to_visual(doc) == [str(video_dir / "clip.mp4")]


def test_media_override_prefers_cropped_directory_without_per_clip_fallback(doc, tmp_path, monkeypatch):
    root = tmp_path / "override"
    for layout in ("videos_cropped", "videos"):
        (root / layout).mkdir(parents=True)
    (root / "videos" / "clip.mp4").write_bytes(b"fixture")
    (root / "clip.mp4").write_bytes(b"fixture")
    monkeypatch.setenv("VIDEO_HOLMES_VIDEO_DIR", str(root))
    assert holmes.doc_to_visual(doc) == [str(root / "videos_cropped" / "clip.mp4")]


@pytest.mark.parametrize("override", ["env", "home"])
def test_media_override_expands_variables_and_home(doc, tmp_path, monkeypatch, override):
    root = tmp_path / "extracted"
    (root / "videos_cropped").mkdir(parents=True)
    monkeypatch.setenv("HOLMES_TEST_MEDIA_ROOT", str(root))
    value = "$HOLMES_TEST_MEDIA_ROOT" if override == "env" else f"~/{os.path.relpath(root, Path.home())}"
    monkeypatch.setenv("VIDEO_HOLMES_VIDEO_DIR", value)
    assert holmes.doc_to_visual(doc) == [str(root / "videos_cropped" / "clip.mp4")]


@pytest.mark.parametrize("exists_as_file", [False, True])
def test_invalid_override_directory_fails_without_default_fallback(doc, tmp_path, monkeypatch, exists_as_file):
    root = tmp_path / "invalid-override"
    if exists_as_file:
        root.write_bytes(b"not a directory")
    (tmp_path / "videos_cropped").mkdir()
    monkeypatch.setenv("VIDEO_HOLMES_VIDEO_DIR", str(root))
    with pytest.raises(holmes.MediaDirectoryNotFoundError, match="VIDEO_HOLMES_VIDEO_DIR does not exist"):
        holmes.doc_to_visual(doc)


@pytest.mark.parametrize("override", ["$UNSET_HOLMES_ROOT/videos", "https://example.com/videos", "s3://bucket/videos"])
def test_media_override_rejects_unresolved_variables_and_urls(doc, monkeypatch, override):
    monkeypatch.delenv("UNSET_HOLMES_ROOT", raising=False)
    monkeypatch.setenv("VIDEO_HOLMES_VIDEO_DIR", override)
    with pytest.raises(ValueError, match="VIDEO_HOLMES_VIDEO_DIR.*local directory"):
        holmes.doc_to_visual(doc)


@pytest.mark.parametrize("has_archive", [False, True])
def test_missing_media_directory_fails_with_actionable_hint(doc, tmp_path, has_archive):
    if has_archive:
        (tmp_path / "videos.zip").touch()
    with pytest.raises(holmes.MediaDirectoryNotFoundError) as error:
        holmes.doc_to_visual(doc)
    assert str(tmp_path) in str(error.value) and "VIDEO_HOLMES_VIDEO_DIR" in str(error.value)
    if has_archive:
        assert "videos.zip" in str(error.value) and "Extract" in str(error.value)
    else:
        assert "videos_cropped/ or videos/" in str(error.value)


@pytest.mark.parametrize("retry", [False, True])
def test_runner_propagates_missing_media_directory_from_batch_and_retry(doc, tmp_path, retry):
    (tmp_path / "videos.zip").touch()
    calls, cached = [], []

    class Backend:
        batch_size_per_gpu = 3
        def generate_until(self, requests):
            calls.append(requests)
            if retry and len(requests) > 1:
                raise RuntimeError("batch failed before media resolution")
            return [holmes.doc_to_visual(request.doc) for request in requests]

    requests = [SimpleNamespace(task_name=runner.TASK_NAME, doc_id=i, doc=doc, args=("q",)) for i in range(2)]
    model = runner.wrap_model_class(Backend)()
    model.cache_hook = SimpleNamespace(add_partial=lambda *args: cached.append(args))
    with pytest.raises(holmes.MediaDirectoryNotFoundError, match="videos.zip.*VIDEO_HOLMES_VIDEO_DIR"):
        model.generate_until(requests)
    assert calls == ([requests, [requests[0]]] if retry else [requests])
    assert cached == []


@pytest.mark.parametrize("payload", [None, b"", b"this is not a video"])
def test_missing_empty_or_corrupt_video_is_attempted_then_counted_wrong(doc, video, tmp_path, payload):
    import cv2

    doc = {**doc, "video ID": "bad"}
    if payload is not None:
        path = tmp_path / "videos_cropped" / "bad.mp4"
        path.write_bytes(payload)
    messages = holmes.doc_to_messages(doc)
    assert [c["type"] for c in messages[0]["content"]] == ["video", "text"]

    class DecodeModel:
        def generate_until(self, requests):
            request = requests[0]
            path = holmes.doc_to_visual(request.doc)[0]
            capture = cv2.VideoCapture(path)
            try:
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise ValueError("video decoder failed")
            finally:
                capture.release()
            return ["<answer>C</answer>"]

    good = {**doc, "video ID": "clip", "Question ID": 2}
    requests = [SimpleNamespace(task_name=runner.TASK_NAME, doc_id=i, doc=d) for i, d in enumerate([doc, good])]
    model = runner.wrap_model_class(DecodeModel)()
    outputs = model.generate_until(requests)
    assert outputs == ["Wrong", "<answer>C</answer>"]
    records = [holmes.process_results(d, [r])["accuracy"] for d, r in zip([doc, good], outputs)]
    assert holmes.aggregate_accuracy(records) == 50  # Failure remains in denominator.


def test_media_directory_does_not_change_for_a_missing_file(doc, video, tmp_path):
    other = tmp_path / "videos"
    other.mkdir()
    video.rename(other / "clip.mp4")
    assert holmes.doc_to_visual(doc) == [str(tmp_path / "videos_cropped" / "clip.mp4")]


def test_runner_catches_inference_errors_and_preserves_success_objects():
    success = object()

    class Backend:
        def generate_until(self, requests):
            if requests[0].doc_id == 0:
                raise RuntimeError("processor/generation failed")
            return [success]

    model = runner.wrap_model_class(Backend)()
    requests = [SimpleNamespace(task_name=runner.TASK_NAME, doc_id=i) for i in range(2)]
    assert model.generate_until(requests) == ["Wrong", success]
    assert model.generate_until([]) == []
    with pytest.raises(ValueError, match="only"):
        model.generate_until([SimpleNamespace(task_name="another_task", doc_id=0)])


def test_runner_does_not_swallow_user_interrupts():
    class Backend:
        def generate_until(self, requests):
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        runner.wrap_model_class(Backend)().generate_until([SimpleNamespace(task_name=runner.TASK_NAME, doc_id=0)])


def test_runner_factory_is_scoped_to_entrypoint(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    class Backend:
        def generate_until(self, requests):
            raise FileNotFoundError("missing video")

    def original_get_model(name, force_simple=False):
        assert name == "backend" and force_simple is True
        return Backend

    called = []

    def fake_cli():
        model_class = models.get_model("backend", True)
        called.append(model_class().generate_until([SimpleNamespace(task_name=runner.TASK_NAME, doc_id=0)]))

    monkeypatch.setattr(models, "get_model", original_get_model)
    monkeypatch.setattr(dispatch, "main", fake_cli)
    runner.main()
    assert called == [["Wrong"]]
    assert models.get_model is original_get_model
    with pytest.raises(FileNotFoundError):
        Backend().generate_until([])


@pytest.mark.parametrize("media_ready", [True, False], ids=["extracted", "unextracted_zip"])
def test_actual_task_loading_and_chat_request_loop(raw, video, tmp_path, monkeypatch, media_ready):
    from lmms_eval.tasks import TaskManager
    from lmms_eval.models.chat._chat_base import ChatMixin

    root = tmp_path / "Video-Holmes"
    root.mkdir()
    if media_ready:
        video.parent.rename(root / "videos_cropped")
    else:
        (root / "videos.zip").touch()
    (root / "test_Video-Holmes.json").write_text(json.dumps([raw, {**raw, "Question ID": 2, "Answer": "A"}]))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path / "hf-cache"))
    manager = TaskManager(include_path=str(TASK_DIR), include_defaults=False)
    name = "Omnispeed-VideoHolmes"
    assert name in manager.all_tasks
    task = manager.load_task_or_group([name], task_type="chat")[name]
    docs = task.test_docs()
    assert len(docs) == 2 and task.doc_to_target(docs[0]) == "C"
    assert task.config.generation_kwargs["max_new_tokens"] == 1024
    assert task.config.generation_kwargs["temperature"] == 0.1
    assert task.config.generation_kwargs["top_p"] == 0.001
    assert task.config.generation_kwargs["top_k"] == 0
    assert task.config.generation_kwargs["do_sample"] is True

    class InspectModel(ChatMixin):
        batch_size = 1
        rank = 1

        def _infer_one(self, messages, kwargs):
            images, videos, audios = messages.extract_media()
            assert len(videos) == 1 and not images and not audios
            assert Path(videos[0]).is_file()
            assert kwargs["max_new_tokens"] == 1024 and kwargs["temperature"] == 0.1
            return "<think>(A) is unlikely</think><answer>C</answer>"

    model = runner.wrap_model_class(InspectModel)()
    model.task_dict = {name: {"test": docs}}
    model.cache_hook = SimpleNamespace(add_partial=lambda *args: None)
    requests = [task.construct_requests(
        doc_id=i, ctx=task.doc_to_text(doc),
        metadata={"task": name, "doc_id": i, "repeats": 1, "split": "test"},
    ) for i, doc in enumerate(docs)]
    if not media_ready:
        # Exercise YAML callback imports and ChatMixin's actual exception boundary.
        with pytest.raises(holmes.MediaDirectoryNotFoundError, match="videos.zip.*VIDEO_HOLMES_VIDEO_DIR"):
            model.generate_until(requests)
        return
    outputs = model.generate_until(requests)
    records = [task.process_results(doc, [output])["accuracy"] for doc, output in zip(docs, outputs)]
    assert len(outputs) == 2 and [r["score"] for r in records] == [1, 0]
    assert task.aggregation()["accuracy"](records) == 50
    assert set(task.aggregation()) == {"accuracy", "invalid_response_rate", "answer_tag_rate", *holmes.QUESTION_TYPES}


def test_audio_clustering_and_diagnostic_yaml_contract(tmp_path, monkeypatch):
    from lmms_eval.utils import load_yaml_config

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    config = load_yaml_config(str(TASK_DIR / "omnispeed_video_holmes.yaml"))
    assert config["cluster_key"] == "video ID"
    assert config["num_fewshot"] == 0 and config["reasoning_tags"] == "none"
    assert config["metadata"]["requires_audio"] is config["metadata"]["use_audio_in_video"] is True
    assert config["metadata"]["runner"] == "lmms_eval.tasks.omnispeed_video_holmes.run"
    assert config["metadata"]["media_root_env"] == "VIDEO_HOLMES_VIDEO_DIR"
    metric = next(m for m in config["metric_list"] if m["metric"] == "answer_tag_rate")
    assert metric["higher_is_better"] is True
    assert metric["aggregation"]([1, 0, 1]) == pytest.approx(200 / 3)


def test_answer_tag_diagnostic_preserves_official_parser(doc):
    tagged = holmes.process_results(doc, ["<answer>C\n</answer>"])
    fallback = holmes.process_results(doc, ["Answer: C"])
    assert tagged["accuracy"]["pred_answer"] == "C" and tagged["answer_tag_rate"]["score"] == 1
    assert fallback["accuracy"]["pred_answer"] == "A" and fallback["answer_tag_rate"]["score"] == 0
    assert holmes.aggregate_answer_tag_rate([tagged["answer_tag_rate"], fallback["answer_tag_rate"]]) == 50
    assert holmes.aggregate_answer_tag_rate([]) == 0
    for response in (None, "", "<answer>C", "<ANSWER>C</ANSWER>"):
        assert holmes.process_results(doc, [response])["answer_tag_rate"]["score"] == 0


def test_question_type_metrics_receive_only_their_samples(doc):
    from collections import defaultdict

    collected = defaultdict(list)
    for kind in holmes.QUESTION_TYPES:
        for response in ("C", "Wrong"):
            result = holmes.process_results({**doc, "Question Type": kind}, [response])
            assert set(result) == {"accuracy", "invalid_response_rate", "answer_tag_rate", kind}
            for metric, value in result.items():
                collected[metric].append(value)
    for kind in holmes.QUESTION_TYPES:
        assert len(collected[kind]) == 2
        assert getattr(holmes, f"aggregate_{kind}")(collected[kind]) == 50
    with pytest.raises(ValueError, match="question type"):
        holmes.process_results({**doc, "Question Type": "unknown"}, ["C"])


def test_clustered_stderr_uses_video_ids_for_overall_and_each_type(doc, tmp_path, monkeypatch):
    from lmms_eval.api.metrics import clustered_stderr
    from lmms_eval.evaluator_utils import TaskOutput
    from lmms_eval.utils import load_yaml_config

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    config = load_yaml_config(str(TASK_DIR / "omnispeed_video_holmes.yaml"))
    aggregation = {metric["metric"]: metric["aggregation"] for metric in config["metric_list"]}
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config=config)
    for kind in holmes.QUESTION_TYPES:
        for i, response in enumerate(("C", "C", "Wrong", "Wrong")):
            row = {**doc, "Question Type": kind, "video ID": f"clip-{i // 2}"}
            metrics = holmes.process_results(row, [response])
            assert metrics["accuracy"]["video ID"] == metrics["accuracy"]["video_id"] == row["video ID"]
            for metric, value in metrics.items():
                output.sample_metrics[(metric, "none")].append(value)
    output.calculate_clt_aggregate_metric()
    for metric in ("accuracy", *holmes.QUESTION_TYPES):
        items = output.sample_metrics[(metric, "none")]
        assert len(items) == (4 * len(holmes.QUESTION_TYPES) if metric == "accuracy" else 4)
        stderr = output.agg_metrics[f"{metric}_stderr_clustered,none"]
        assert isinstance(stderr, float)
        assert stderr == pytest.approx(clustered_stderr(
            [item["score"] for item in items], [item["video ID"] for item in items],
        ))
        assert stderr > output.agg_metrics[f"{metric}_stderr_clt,none"]


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("disabled_audio", [False, 0], ids=["false", "numeric_zero"])
def test_runner_audio_default_and_explicit_visual_only_opt_in(monkeypatch, wrapped, disabled_audio):
    class Omni:
        def __init__(self, use_audio_in_video=None):
            self.use_audio_in_video = use_audio_in_video

        def generate_until(self, requests):
            return [self.use_audio_in_video for _ in requests]

    class OmniSpeed:
        def __init__(self, **kwargs):
            self._inner = Omni(**kwargs)

        def generate_until(self, requests):
            return self._inner.generate_until(requests)

    model_class = runner.wrap_model_class(OmniSpeed if wrapped else Omni)
    request = SimpleNamespace(task_name=runner.TASK_NAME, doc_id=0)
    monkeypatch.delenv("ALLOW_VISUAL_ONLY", raising=False)
    assert model_class().generate_until([request]) == [True]
    assert model_class(use_audio_in_video=True).generate_until([request]) == [True]
    with pytest.raises(ValueError, match="ALLOW_VISUAL_ONLY=1.*Table 2"):
        model_class(use_audio_in_video=disabled_audio)
    monkeypatch.setenv("ALLOW_VISUAL_ONLY", "1")
    assert model_class(use_audio_in_video=disabled_audio).generate_until([request]) == [disabled_audio]


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("kwargs,cap,rejected", [
    ({"max_frames": 16}, None, True), ({}, 16, True),
    ({"max_frames": 8}, 768, True), ({"max_frames": 32}, 32, False),
])
def test_runner_checks_omni_frame_caps_on_actual_backend(kwargs, cap, rejected, wrapped):
    class Omni:
        use_audio_in_video = None
        video_kwargs = kwargs
        max_num_frames = cap

    class OmniSpeed:
        def __init__(self):
            self._inner = Omni()

    model_class = runner.wrap_model_class(OmniSpeed if wrapped else Omni)
    if rejected:
        with pytest.raises(ValueError, match="16-frame"):
            model_class()
    else:
        model = model_class()
        assert (model._inner if wrapped else model).video_kwargs == kwargs


def test_runner_preserves_full_batch_on_happy_path():
    calls = []
    outputs = [object(), object(), object()]

    class Backend:
        batch_size_per_gpu = 3
        def generate_until(self, requests):
            calls.append(requests)
            return outputs

    requests = [SimpleNamespace(task_name=runner.TASK_NAME, doc_id=i) for i in range(3)]
    assert runner.wrap_model_class(Backend)().generate_until(requests) == outputs
    assert len(calls) == 1 and calls[0] == requests


@pytest.mark.parametrize("request_args,expected_kwargs", [
    (("q", None, {"max_new_tokens": 1024}, 0, runner.TASK_NAME, "test"), {"max_new_tokens": 1024}),
    (("q", {"temperature": 0.1}, lambda doc: []), {"temperature": 0.1}),
    (("q",), {}),
])
def test_batch_failure_isolates_items_and_caches_wrong(request_args, expected_kwargs):
    calls, cached = [], []

    class Backend:
        batch_size_per_gpu = 3
        def generate_until(self, requests):
            calls.append(requests)
            if any(r.doc_id == 1 for r in requests):
                raise RuntimeError("decoder error")
            return ["<answer>C</answer>"] * len(requests)

    requests = [SimpleNamespace(task_name=runner.TASK_NAME, doc_id=i, args=request_args) for i in range(3)]
    model = runner.wrap_model_class(Backend)()
    model.cache_hook = SimpleNamespace(add_partial=lambda *args: cached.append(args))
    assert model.generate_until(requests) == ["<answer>C</answer>", "Wrong", "<answer>C</answer>"]
    assert calls == [requests, *[[r] for r in requests]]
    assert cached == [("generate_until", ("q", expected_kwargs), "Wrong")]


@pytest.mark.parametrize("args", [None, (), object(), ("q",)])
def test_failure_cache_is_optional_and_never_loses_samples(args):
    class Backend:
        def generate_until(self, requests):
            raise RuntimeError("inference failed")

    request = SimpleNamespace(task_name=runner.TASK_NAME, doc_id=0, args=args)
    model = runner.wrap_model_class(Backend)()
    assert model.generate_until([request]) == ["Wrong"]

    def broken_cache(*args):
        raise RuntimeError("mock cache failed")

    model.cache_hook = SimpleNamespace(add_partial=broken_cache)
    assert model.generate_until([request]) == ["Wrong"]


@pytest.mark.parametrize("name", ["omnispeed", "omnispeed_vlm"])
def test_registry_preserves_omnispeed_factory_and_inner_audio(monkeypatch, name):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    class Omni:
        def __init__(self, use_audio_in_video=None):
            self.use_audio_in_video = use_audio_in_video

    class OmniSpeed:
        def __init__(self, base_model, recipe, **kwargs):
            assert recipe == "preserve"
            self._inner = models.get_model(base_model)(**kwargs)

    def original_get_model(model_name, force_simple=False):
        calls.append((model_name, force_simple))
        return Omni if model_name == "qwen2_5_omni" else OmniSpeed

    def fake_cli():
        model = models.get_model(name, True)(base_model="qwen2_5_omni", recipe="preserve")
        assert model._inner.use_audio_in_video is True

    monkeypatch.setattr(models, "get_model", original_get_model)
    monkeypatch.setattr(dispatch, "main", fake_cli)
    runner.main()
    assert calls == [(name, True), ("qwen2_5_omni", False)]
    assert models.get_model is original_get_model


@pytest.mark.skipif(not os.getenv("HOLMES_OFFICIAL_TEST_JSON"), reason="Optional official test annotations")
def test_full_official_annotations_and_prompt(tmp_path):
    from datasets import Dataset

    raw = json.loads(Path(os.environ["HOLMES_OFFICIAL_TEST_JSON"]).read_text())
    rows = holmes.process_docs(Dataset.from_list(raw), {"data_dir": str(tmp_path)})
    assert len(rows) == 1837 and len(set(rows["video ID"])) == 270
    assert Counter(rows["Question Type"]) == {"SR": 292, "IMC": 276, "TCI": 273, "TA": 200, "MHR": 332, "PAR": 194, "CTI": 270}
    prompt_expr = None
    if os.getenv("HOLMES_OFFICIAL_EVALUATE_PY"):
        tree = ast.parse(Path(os.environ["HOLMES_OFFICIAL_EVALUATE_PY"]).read_text())
        evaluate = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "evaluate")
        assignment = next(node for node in ast.walk(evaluate) if isinstance(node, ast.Assign)
                          and any(isinstance(t, ast.Name) and t.id == "question_prompt" for t in node.targets))
        prompt_expr = compile(ast.Expression(assignment.value), "official_prompt", "eval")
    for row, original in zip(rows, raw):
        for key in ["video ID", "Question ID", "Question Type", "Question", "Options", "Answer"]:
            assert row[key] == original[key]
        for response in [row["Answer"], f"<answer>{row['Answer']}</answer>", f"<answer>{row['Answer']}. explanation</answer>"]:
            assert holmes.process_results(row, [response])["accuracy"]["score"] == 1
        assert holmes.process_results(row, [""])["accuracy"]["score"] == 0
        if prompt_expr:
            official_prompt = eval(prompt_expr, {"__builtins__": {}}, {
                "question": original["Question"],
                "options": ", ".join(f"{k}: {v}" for k, v in original["Options"].items()),
            })
            assert holmes.doc_to_text(row) == official_prompt


@pytest.mark.skipif(not os.getenv("HOLMES_OFFICIAL_EVALUATE_PY"), reason="Optional pinned official evaluator")
def test_parser_matches_unmodified_official_extraction():
    source = Path(os.environ["HOLMES_OFFICIAL_EVALUATE_PY"]).read_text()
    start = source.index("        pattern = r'<answer>")
    end = source.index("        if predicted_answer == correct_answer:")
    namespace = {"re": re}
    exec("def official(predicted_answer):\n" + textwrap.indent(textwrap.dedent(source[start:end]), "    ")
         + "    return predicted_answer", namespace)
    cases = ["", "Wrong", "Answer: C", "<answer>C. explanation</answer>"]
    for letter in "ABCDEFabcdef":
        cases.extend([letter, f"Answer: {letter}", f"<answer>{letter}</answer>",
                      f"<think>A is possible</think><answer>{letter}</answer>",
                      f"<ANSWER>{letter}</ANSWER>", f"<answer>C</answer><answer>{letter}"])
    rng = random.Random(314159)
    fragments = ["A", "B", "C", "D", "E", "F", "Because", "Answer:", " ", "\n",
                 "<answer>", "</answer>", "<think>", "</think>", "[A", "(C)", ".", ":", "a", "c"]
    cases.extend("".join(rng.choices(fragments, k=rng.randint(0, 16))) for _ in range(5000))
    for response in cases:
        assert holmes.parse_answer(response) == namespace["official"](response), repr(response)


@pytest.mark.parametrize("bsz", [1, 2])
def test_late_failure_never_replays_completed_chunks(bsz):
    calls = []

    class Backend:
        batch_size_per_gpu = bsz

        def generate_until(self, requests):
            ids = [req.doc_id for req in requests]
            calls.append(ids)
            if 4 in ids:
                raise FileNotFoundError("late missing media")
            return ["B"] * len(ids)

    requests = [SimpleNamespace(task_name='Omnispeed-VideoHolmes', doc_id=i) for i in range(7)]
    assert runner.wrap_model_class(Backend)().generate_until(requests) == ["B"] * 4 + ['Wrong'] + ["B"] * 2
    assert sum(0 in call for call in calls) == 1
    assert max(map(len, calls)) <= bsz
    assert calls == ([[i] for i in range(7)] if bsz == 1 else [[0, 1], [2, 3], [4, 5], [4], [5], [6]])


def test_diagnostic_clustered_stderr(doc):
    import math
    from lmms_eval.evaluator_utils import TaskOutput
    aggregation = {"invalid_response_rate": holmes.aggregate_invalid_rate}
    aggregation["answer_tag_rate"] = holmes.aggregate_answer_tag_rate
    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config={"cluster_key": 'video ID'})
    for i, response in enumerate(["B", "", "B", ""]):
        metrics = holmes.process_results({**doc, 'video ID': str(i // 2)}, [response])
        for metric in aggregation:
            output.sample_metrics[(metric, "none")].append(metrics[metric])
    output.calculate_clt_aggregate_metric()
    for metric in aggregation:
        assert math.isfinite(output.agg_metrics[f"{metric}_stderr_clustered,none"])


def test_infer_one_failure_is_not_swallowed_as_empty():
    class Backend:
        def _infer_one(self, messages, gen_kwargs):
            raise RuntimeError("decode failed")

        def generate_until(self, requests):
            try:
                return [self._infer_one([], {}) for request in requests]
            except Exception:
                return [""]

    assert runner.wrap_model_class(Backend)().generate_until([SimpleNamespace(task_name=runner.TASK_NAME)]) == ["Wrong"]
    class Missing(Backend):
        def _infer_one(self, messages, gen_kwargs):
            raise holmes.MediaDirectoryNotFoundError("missing directory")
    with pytest.raises(holmes.MediaDirectoryNotFoundError):
        runner.wrap_model_class(Missing)()._infer_one([], {})


@pytest.mark.parametrize("base_model", ["qwen2_5_omni", "qwen3_omni", "qwen2_5_omni_chat", "qwen3_omni_chat"])
def test_omnispeed_vlm_forces_chat_and_fails_fast(monkeypatch, base_model):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    class Chat:
        def generate_until(self, requests):
            raise holmes.MediaDirectoryNotFoundError("missing video directory")

    class Simple(Chat):
        def generate_until(self, requests):
            try:
                return super().generate_until(requests)
            except Exception:
                return [""]

    class OmniSpeedVLM:
        def __init__(self, base_model):
            self._inner = models.get_model(base_model, force_simple=True)()

        def generate_until(self, requests):
            return self._inner.generate_until(requests)

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        return OmniSpeedVLM if name == "omnispeed_vlm" else (Simple if force_simple else Chat)

    def cli():
        wrapper = models.get_model("omnispeed_vlm", True)(base_model=base_model)
        assert not isinstance(wrapper, runner.OfficialFailurePolicy)
        with pytest.raises(holmes.MediaDirectoryNotFoundError, match="missing video directory"):
            wrapper.generate_until([SimpleNamespace(task_name=runner.TASK_NAME)])

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    runner.main()
    assert calls == [("omnispeed_vlm", True), (base_model.removesuffix("_chat"), False)]
    assert models.get_model is original
