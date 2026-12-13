"""AVUT annotation, parser, offline loading, and scoped runner regressions."""

import importlib.util
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

TASK_DIR = Path(__file__).parent
spec = importlib.util.spec_from_file_location("avut_under_test", TASK_DIR / "utils.py")
avut = importlib.util.module_from_spec(spec)
spec.loader.exec_module(avut)
spec = importlib.util.spec_from_file_location("avut_runner", TASK_DIR / "run.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

# Pro6000x2 stream audit: these released Gemini containers have no audio.
# Only path resolution is tested here; audio fallback belongs to shared adapter tests.
SILENT_GEMINI_VIDEO_QUESTIONS = {
    "meeting/VdbfIqFo1UY_430s_492s.mp4": 4,
    "meeting/12ldE_DDDoE_3906s_4015s.mp4": 6,
}


@pytest.fixture
def doc(tmp_path):
    return {
        "QA_id": 1, "question": "What is heard?", "option_A": "dog", "option_B": "cat",
        "option_C": "bird", "option_D": "fish", "answer": "B",
        "task_type": "Audio Information Extraction", "video_type": "vlog",
        "video_path": "data/clip.mp4", "media_root": str(tmp_path),
    }


def test_exact_algorithm1_and_initials(doc):
    doc.update(QA_id=2465, option_B="D. Ferguson and Bristol", option_C="D. Ferguson and Gentry")
    assert avut.doc_to_text(doc, {"post_prompt": "ignored"}) == (
        "Select the best answer to the following multiple-choice question based on the video.\n"
        "What is heard?\nA. dog\nB. D. Ferguson and Bristol\nC. D. Ferguson and Gentry\nD. fish\n"
        "Respond with only the letter (A, B, C, or D) of the correct option. The best answer is:"
    )


@pytest.mark.parametrize("response,expected", [
    ("A", "A"), (" b ", "B"), ("C.", "C"), ("(D)", "D"), ("[B]", "B"),
    ("**B**", "B"), ("`C`", "C"), (r"\boxed{C}", "C"), (r"\boxed{\text{D}}", "D"),
    ("<answer>D</answer>", "D"), ("<answer>**B**</answer>", "B"),
    ("<think>A or B\nmaybe</think><answer>C</answer>", "C"),
    ("<think>A</think><think>B</think>D", "D"), ("```text\nB\n```", "B"),
    ("The best answer is: C", "C"), ("Final answer: B", "B"), ("Answer: D", "D"),
    ("Option: B", "B"), ("Choice: C", "C"), ("I choose A", "A"),
    ("CAT", "B"), ("B. cat", "B"), ("A dog is barking", ""), ("a cat", ""),
    ("A or B", ""), ("C/D", ""), ("E", ""), ("", ""), (" ", ""), (None, ""), (12, ""),
    ("<think>reasoning B", ""), ("<answer>B", ""), ("<answer>B</answer><answer>C</answer>", ""),
    ("Final answer: B or C", ""), ("reasoning says A. Final answer: C", ""),
])
def test_strict_prediction_parser(response, expected):
    assert avut.parse_answer(response, ["dog", "cat", "bird", "fish"]) == expected


def test_exact_option_matches_are_unique_and_preserve_initials():
    options = ["dog", "D. Ferguson and Bristol", "D. Ferguson and Gentry", "fish"]
    assert avut.parse_answer("B. D. Ferguson and Bristol", options) == "B"
    assert avut.parse_answer("d.  Ferguson and Gentry", options) == "C"
    assert avut.parse_answer("cat", ["cat", "CAT", "bird", "fish"]) == ""
    assert avut.normalize_gold("cat", ["cat", "CAT", "bird", "fish"]) is None


@pytest.mark.parametrize("response,score", [("C", 1), ("", 0), (" ", 0), (None, 0)])
def test_blank_released_option_remains_valid_gold(doc, response, score):
    doc.update(QA_id=455, option_A="3", option_B="4", option_C=" ", option_D="6", answer="C")
    result = avut.process_results(doc, [response])["accuracy"]
    assert result["answer"] == "C" and result["invalid_gold"] is False
    assert result["score"] == score
    assert "\nC.  \n" in avut.doc_to_text(doc)


@pytest.mark.parametrize("gold,options,expected", [
    ("A ", ["1", "2", "3", "4"], "A"), (" C", ["1", "2", "3", "4"], "C"),
    ("1", ["1", "2", "3", "4"], "A"),
    ("A、C、D", ["1", "2", "3", "4"], None),
    ("best help", ["better hlep", "Brutal", "butter", "bitter help"], None),
    ("27", ["12", "15", "18", "21"], None),
    ("", ["", " ", "bird", "fish"], None), (None, ["dog", "cat", "bird", "fish"], None),
])
def test_gold_anomalies_stay_in_denominator(doc, gold, options, expected):
    assert avut.normalize_gold(gold, options) == expected
    doc.update(answer=gold, **dict(zip([f"option_{letter}" for letter in "ABCD"], options)))
    row = avut.process_results(doc, [expected or "A"])["accuracy"]
    assert row["invalid_gold"] is (expected is None)
    assert row["score"] == int(expected is not None)
    assert avut.aggregate_accuracy([row]) == (100 if expected else 0)


def test_process_docs_preserves_rows_order_count_and_blank_option(doc, tmp_path, monkeypatch):
    from datasets import Dataset

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    rows = [dict(doc, QA_id=455, option_C=" "), dict(doc, QA_id=1, answer="A、C、D")]
    result = avut.process_docs(Dataset.from_list(rows))
    assert len(result) == 2 and result["QA_id"] == [455, 1]
    assert result["media_root"] == [str(tmp_path / "AVUTBenchmark")] * 2
    for actual, original in zip(result, rows):
        assert {k: v for k, v in actual.items() if k != "media_root"} == {k: v for k, v in original.items() if k != "media_root"}
    with pytest.raises(ValueError, match="Duplicate"):
        avut.process_docs(Dataset.from_list([doc, doc]), {"data_dir": str(tmp_path)})


def test_released_gemini_blank_question_exception_is_narrow(doc, tmp_path):
    released = {
        **doc, "QA_id": 4357, "question": " ", "answer": "C",
        "task_type": "Audio Character Matching", "video_path": "education/gNHwa4Gbtno.mp4",
        "option_A": "A black suit", "option_B": "A white shirt and black pants",
        "option_C": "A white coat", "option_D": "None of the above",
    }
    rows = avut.process_docs([doc, released], {"data_dir": str(tmp_path)})
    assert len(rows) == 2 and rows["QA_id"] == [1, 4357]
    assert rows[1]["question"] == " " and "\n \nA. A black suit\n" in avut.doc_to_text(rows[1])
    assert avut.process_results(rows[1], ["C"])["accuracy"]["score"] == 1
    for change in ({"QA_id": 4358}, {"video_path": "education/other.mp4"},
                   {"task_type": "Audio Information Extraction"}, {"question": ""}, {"question": None}):
        with pytest.raises(ValueError, match="question must be non-empty"):
            avut.process_docs([{**released, **change}], {"data_dir": str(tmp_path)})


@pytest.mark.parametrize("root", ["$UNSET_AVUT_ROOT/AVUTBenchmark", "${UNSET_AVUT_ROOT}", "https://example.com", "s3://bucket", ""])
def test_reject_nonlocal_or_unresolved_roots(doc, root, monkeypatch):
    monkeypatch.delenv("UNSET_AVUT_ROOT", raising=False)
    with pytest.raises(ValueError, match="local directory"):
        avut.process_docs([doc], {"data_dir": root})


@pytest.mark.parametrize("field,value", [
    ("question", " "), ("option_A", None), ("task_type", "wrong"), ("video_path", ""),
    ("video_path", "https://example.com/video.mp4"), ("video_path", "../clip.mp4"),
    ("video_path", "/tmp/clip.mp4"), ("QA_id", None),
])
def test_reject_invalid_annotations(doc, tmp_path, field, value):
    with pytest.raises(ValueError):
        avut.process_docs([{**doc, field: value}], {"data_dir": str(tmp_path)})


@pytest.mark.parametrize("relative,location", [
    ("data/clip.mp4", "clip.mp4"), ("data/clip.mp4", "data/clip.mp4"),
    ("DIY/clip.mp4", "DIY/clip.mp4"), ("DIY/clip.mp4", "videos/DIY/clip.mp4"),
    ("DIY/clip.mp4", "videos/clip.mp4"), ("DIY/clip.mp4", "data/clip.mp4"),
])
def test_media_layouts_and_messages(doc, tmp_path, monkeypatch, relative, location):
    monkeypatch.delenv("AVUTBENCH_VIDEO_DIR", raising=False)
    path = tmp_path / location
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"fixture")
    doc["video_path"] = relative
    assert avut.doc_to_visual(doc) == [str(path)]
    assert avut.doc_to_messages(doc) == [{"role": "user", "content": [
        {"type": "video", "url": str(path)}, {"type": "text", "text": avut.doc_to_text(doc)},
    ]}]


@pytest.mark.parametrize("relative", SILENT_GEMINI_VIDEO_QUESTIONS)
def test_released_silent_gemini_video_paths_and_messages(doc, tmp_path, monkeypatch, relative):
    monkeypatch.delenv("AVUTBENCH_VIDEO_DIR", raising=False)
    path = tmp_path / relative
    path.parent.mkdir()
    path.write_bytes(b"path-only fixture; no media decoding in this test")
    doc = {**doc, "video_path": relative, "video_type": "meeting"}
    assert avut.doc_to_visual(doc) == [str(path)]
    assert avut.doc_to_messages(doc) == [{"role": "user", "content": [
        {"type": "video", "url": str(path)}, {"type": "text", "text": avut.doc_to_text(doc)},
    ]}]


def test_media_priority_override_and_missing_empty(doc, tmp_path, monkeypatch):
    root = tmp_path / "override"
    monkeypatch.setenv("AVUTBENCH_VIDEO_DIR", str(root))
    doc["video_path"] = "DIY/clip.mp4"
    candidates = [root / p for p in ("DIY/clip.mp4", "clip.mp4", "videos/DIY/clip.mp4", "videos/clip.mp4", "data/clip.mp4")]
    for path in candidates:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture")
    for path in candidates:
        assert avut.doc_to_visual(doc) == [str(path)]
        path.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="missing or empty"):
        avut.doc_to_visual(doc)
    for path in candidates:
        path.unlink()
    with pytest.raises(FileNotFoundError):
        avut.doc_to_visual(doc)


def test_clean_subset_emission_and_breakdown_logging(doc):
    collected = defaultdict(list)
    for task_type, code in avut.TASK_TYPE_TO_CODE.items():
        for response in ("B", ""):
            result = avut.process_results({**doc, "task_type": task_type}, [response])
            assert set(result) == {"accuracy", "invalid_response_rate", code}
            for metric, value in result.items():
                collected[metric].append(value)
    messages = []
    sink = avut.eval_logger.add(lambda message: messages.append(str(message)), level="INFO")
    try:
        assert avut.aggregate_accuracy(collected["accuracy"]) == 50
    finally:
        avut.eval_logger.remove(sink)
    assert "task_code=AIE" in "".join(messages) and "video_type=vlog" in "".join(messages)
    assert "invalid gold: 0" in "".join(messages)
    for code in avut.TASK_TYPE_TO_CODE.values():
        assert len(collected[code]) == 2
        assert getattr(avut, f"aggregate_{code}")(collected[code]) == 50
        assert getattr(avut, f"aggregate_{code}")([]) == 0
    assert avut.aggregate_invalid_rate(collected["invalid_response_rate"]) == 50
    assert avut.aggregate_accuracy([]) == avut.aggregate_invalid_rate([]) == 0


def test_task_manager_registration_local_loading_and_full_group(doc, tmp_path, monkeypatch):
    from lmms_eval.tasks import TaskManager
    from lmms_eval.utils import load_yaml_config

    root = tmp_path / "AVUTBenchmark"
    root.mkdir()
    for split in ("Human", "Gemini"):
        (root / f"AV_{split}_data.json").write_text(json.dumps([doc]))
    (root / "clip.mp4").write_bytes(b"fixture")
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("AVUTBENCH_VIDEO_DIR", raising=False)
    manager = TaskManager(include_path=str(TASK_DIR), include_defaults=False)
    assert set(manager.all_tasks) == {*runner.TASK_NAMES, "Omnispeed-AVUTBench-Full"}
    for name, suffix, subset in [("Omnispeed-AVUTBench", "", "AV-Human"), ("Omnispeed-AVUTBench-Gemini", "_gemini", "AV-Gemini")]:
        config = load_yaml_config(str(TASK_DIR / f"omnispeed_avutbench{suffix}.yaml"))
        assert config["dataset_path"] == "json" and config["test_split"] == "test"
        assert config["dataset_kwargs"]["data_files"] == {"test": f"AV_{subset.removeprefix('AV-')}_data.json"}
        assert config["num_fewshot"] == 0 and config["reasoning_tags"] == "none"
        assert config["cluster_key"] == "video_path"
        assert config["metadata"]["subset"] == subset
        assert config["metadata"]["requires_audio"] is config["metadata"]["use_audio_in_video"] is True
        assert config["metadata"]["runner"] == "lmms_eval.tasks.omnispeed_avutbench.run"
        assert config["generation_kwargs"] == {"max_new_tokens": 32, "temperature": 0, "top_p": 1.0, "num_beams": 1, "do_sample": False}
        task = manager.load_task_or_group([name], task_type="chat")[name]
        row = task.test_docs()[0]
        assert task.doc_to_target(row) == "B" and task.doc_to_visual(row) == [str(root / "clip.mp4")]
        assert set(task.aggregation()) == {"accuracy", "invalid_response_rate", *avut.TASK_TYPE_TO_CODE.values()}
        result = task.process_results(row, ["B"])
        assert set(result) == {"accuracy", "invalid_response_rate", "AIE"}
        assert task.aggregation()["accuracy"]([result["accuracy"]]) == 100
    group = load_yaml_config(str(TASK_DIR / "omnispeed_avutbench_full.yaml"))
    assert group["task"] == ["Omnispeed-AVUTBench", "Omnispeed-AVUTBench-Gemini"]
    assert group["aggregate_metric_list"] == [{"metric": "accuracy", "aggregation": "mean", "weight_by_size": True}]
    assert manager.load_task_or_group(["Omnispeed-AVUTBench-Full"], task_type="chat")


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("disabled_audio", [False, 0], ids=["false", "numeric_zero"])
def test_runner_enforces_audio_on_actual_backend(monkeypatch, wrapped, disabled_audio):
    class Omni:
        def __init__(self, use_audio_in_video=None):
            self.use_audio_in_video = use_audio_in_video

        def generate_until(self, requests):
            return [self.use_audio_in_video] * len(requests)

    class OmniSpeed:
        def __init__(self, **kwargs):
            self._inner = Omni(**kwargs)

        def generate_until(self, requests):
            return self._inner.generate_until(requests)

    model_class = runner.wrap_model_class(OmniSpeed if wrapped else Omni)
    request = SimpleNamespace(task_name="Omnispeed-AVUTBench", doc_id=0)
    monkeypatch.delenv("ALLOW_VISUAL_ONLY", raising=False)
    assert model_class().generate_until([request]) == [True]
    with pytest.raises(ValueError, match="ALLOW_VISUAL_ONLY=1"):
        model_class(use_audio_in_video=disabled_audio)
    monkeypatch.setenv("ALLOW_VISUAL_ONLY", "1")
    assert model_class(use_audio_in_video=disabled_audio).generate_until([request]) == [disabled_audio]


@pytest.mark.parametrize("kwargs,cap", [({"max_frames": 16}, None), ({}, 16), ({"max_frames": 8}, 768)])
def test_runner_rejects_truncated_omni_video(kwargs, cap):
    class Omni:
        use_audio_in_video = None
        video_kwargs = kwargs
        max_num_frames = cap

    with pytest.raises(ValueError, match="16-frame"):
        runner.wrap_model_class(Omni)()


def test_runner_batch_fallback_failure_cache_and_denominator(doc):
    calls, cached = [], []

    class Backend:
        batch_size_per_gpu = 3
        def generate_until(self, requests):
            calls.append(requests)
            if any(r.doc_id == 1 for r in requests):
                raise OSError("missing or corrupt video")
            return ["B"] * len(requests)

    model = runner.wrap_model_class(Backend)()
    model.cache_hook = SimpleNamespace(add_partial=lambda *args: cached.append(args))
    requests = [SimpleNamespace(task_name="Omnispeed-AVUTBench", doc_id=i, args=(f"q{i}", None, {"max_new_tokens": 32})) for i in range(3)]
    assert model.generate_until([requests[0], requests[2]]) == ["B", "B"]
    assert len(calls) == 1 and calls[0] == [requests[0], requests[2]]
    calls.clear()
    outputs = model.generate_until(requests)
    assert outputs == ["B", "", "B"] and calls == [requests, *[[r] for r in requests]]
    assert cached == [("generate_until", ("q1", {"max_new_tokens": 32}), "")]
    assert avut.aggregate_accuracy([avut.process_results(doc, [r])["accuracy"] for r in outputs]) == pytest.approx(200 / 3)
    assert model.generate_until([]) == []
    with pytest.raises(ValueError, match="only"):
        model.generate_until([SimpleNamespace(task_name="wrong")])


@pytest.mark.parametrize("exc", [KeyboardInterrupt, SystemExit])
def test_runner_propagates_interrupts(exc):
    class Backend:
        def generate_until(self, requests):
            raise exc

    with pytest.raises(exc):
        runner.wrap_model_class(Backend)().generate_until([SimpleNamespace(task_name="Omnispeed-AVUTBench")])


@pytest.mark.parametrize("name", ["qwen2_5_omni", "qwen2_5_omni_chat", "qwen3_omni", "qwen3_omni_chat", "omnispeed", "omnispeed_vlm"])
def test_scoped_registry_passthrough_and_aliases(monkeypatch, name):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    class Backend:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.use_audio_in_video = None
            self.video_kwargs = {}

        def generate_until(self, requests):
            return [dict(self.video_kwargs) for _ in requests]

    def original_get_model(model_name, force_simple=False):
        calls.append((model_name, force_simple))
        return Backend

    def fake_cli():
        model = models.get_model(name, True)(recipe="keep", pretrained="local")
        assert isinstance(model, runner.OfficialFailurePolicy) is (name not in ("omnispeed", "omnispeed_vlm"))
        assert model.kwargs == {"recipe": "keep", "pretrained": "local"}
        assert model.use_audio_in_video is (None if name in ("omnispeed", "omnispeed_vlm") else True)
        human = SimpleNamespace(task_name="Omnispeed-AVUTBench")
        gemini = SimpleNamespace(task_name="Omnispeed-AVUTBench-Gemini")
        expected = {"fps": 2, "max_frames": 128, "min_pixels": 100352, "max_pixels": 112896, "total_pixels": 19267584}
        if not name.startswith("qwen2_5_omni"):
            expected = {}
        assert model.generate_until([human, gemini, human]) == [expected, {}, expected]
        assert model.video_kwargs == {}

    monkeypatch.setattr(models, "get_model", original_get_model)
    monkeypatch.setattr(dispatch, "main", fake_cli)
    runner.main()
    assert calls == [(name.removesuffix("_chat"), not name.endswith("_chat"))]
    assert models.get_model is original_get_model


def test_seats_explicit_overrides_and_interrupt_restore_settings():
    class Backend:
        def __init__(self):
            self.video_kwargs = {"fps": 1, "max_frames": 64, "total_pixels": 5000000}

        def generate_until(self, requests):
            assert self.video_kwargs == {"fps": 1, "max_frames": 64, "min_pixels": 100352, "max_pixels": 112896, "total_pixels": 5000000}
            raise KeyboardInterrupt

    model = runner.wrap_model_class(Backend, use_seats_video=True)()
    original = model.video_kwargs
    with pytest.raises(KeyboardInterrupt):
        model.generate_until([SimpleNamespace(task_name="Omnispeed-AVUTBench")])
    assert model.video_kwargs is original
    assert original == {"fps": 1, "max_frames": 64, "total_pixels": 5000000}


@pytest.mark.skipif(not os.getenv("AVUT_OFFICIAL_DATA_DIR"), reason="Optional official AVUT annotations")
def test_full_released_annotations(tmp_path):
    from datasets import Dataset

    root = Path(os.environ["AVUT_OFFICIAL_DATA_DIR"])
    for split, count, videos, task_counts, invalid_gold in [
        ("Human", 1734, 691, [326, 118, 170, 417, 392, 311], 0),
        ("Gemini", 9874, 1964, [1305, 1881, 1918, 1794, 1533, 1443], 3),
    ]:
        raw = json.loads((root / f"AV_{split}_data.json").read_text())
        rows = avut.process_docs(Dataset.from_list(raw), {"data_dir": str(tmp_path)})
        assert len(rows) == count and len(set(rows["video_path"])) == videos
        assert Counter(rows["task_type"]) == dict(zip(avut.TASK_TYPE_TO_CODE, task_counts))
        if split == "Gemini":
            assert Counter(row["video_path"] for row in rows
                           if row["video_path"] in SILENT_GEMINI_VIDEO_QUESTIONS) == SILENT_GEMINI_VIDEO_QUESTIONS
        records = []
        for row, original in zip(rows, raw):
            assert {k: v for k, v in row.items() if k != "media_root"} == original
            records.append(avut.process_results(row, [row["answer"]])["accuracy"])
        assert sum(r["invalid_gold"] for r in records) == invalid_gold
        assert sum(r["score"] for r in records) == count - invalid_gold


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

    requests = [SimpleNamespace(task_name='Omnispeed-AVUTBench', doc_id=i) for i in range(7)]
    assert runner.wrap_model_class(Backend)().generate_until(requests) == ["B"] * 4 + [''] + ["B"] * 2
    assert sum(0 in call for call in calls) == 1
    assert max(map(len, calls)) <= bsz
    assert calls == ([[i] for i in range(7)] if bsz == 1 else [[0, 1], [2, 3], [4, 5], [4], [5], [6]])


def test_diagnostic_clustered_stderr(doc):
    import math
    from lmms_eval.evaluator_utils import TaskOutput
    aggregation = {"invalid_response_rate": avut.aggregate_invalid_rate}

    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: aggregation), task_config={"cluster_key": 'video_path'})
    for i, response in enumerate(["B", "", "B", ""]):
        metrics = avut.process_results({**doc, 'video_path': str(i // 2)}, [response])
        for metric in aggregation:
            output.sample_metrics[(metric, "none")].append(metrics[metric])
    output.calculate_clt_aggregate_metric()
    for metric in aggregation:
        assert math.isfinite(output.agg_metrics[f"{metric}_stderr_clustered,none"])


@pytest.mark.parametrize("text", ["B. 0:05-0:10.", "B)", "B) 0:05-0:10", "Based on the video, the answer is B.", "Let me think. <answer>B</answer>"])
def test_explicit_answer_edge_cases(text):
    assert avut.parse_answer(text, ["0:00-0:05", "0:05-0:10"]) == "B"
