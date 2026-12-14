"""CPU protocol regressions, including real local parquet and audio/video media."""

from __future__ import annotations

import copy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from lmms_eval.tasks.omnispeed_videomme import run, utils

TASK_DIR = Path(__file__).parent
OPTIONS = ["A. Black", "B. Gray", "C. White", "D. Blue"]


@pytest.fixture
def doc(tmp_path):
    return {
        "videoID": "clip", "question_id": "clip-0", "duration": "short",
        "domain": "Knowledge", "sub_category": "Technology", "task_type": "Attribute Perception",
        "question": "What color is the shirt?", "options": OPTIONS, "answer": "B",
        "media_root": str(tmp_path), "subtitle": "MUST NOT LEAK",
    }


@pytest.fixture
def av_clip(tmp_path):
    path = tmp_path / "data" / "clip.mp4"
    path.parent.mkdir()
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=12",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    ], check=True, capture_output=True)
    return path


def test_verbatim_official_prompt(doc, av_clip):
    expected = (
        "Select the best answer to the following multiple-choice question based on the video. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n"
        "What color is the shirt?\nA. Black\nB. Gray\nC. White\nD. Blue\nThe best answer is:"
    )
    assert utils.doc_to_text(doc, {"post_prompt": "SUBTITLES"}) == expected
    assert "subtitle" not in expected.lower() and "MUST NOT LEAK" not in expected
    assert utils.doc_to_messages(doc) == [{"role": "user", "content": [
        {"type": "video", "url": str(av_clip)}, {"type": "text", "text": expected},
    ]}]


@pytest.mark.parametrize("response,expected", [
    ("A", "A"), ("b", "B"), ("(C)", "C"), ("[D]", "D"), ("**B**", "B"), ("`B`", "B"),
    (r"\boxed{C}", "C"), (r"\boxed{\text{A}}", "A"), (r"\boxed{A.}", "A"),
    ("The best answer is: B", "B"), ("The correct choice is C.", "C"),
    ("Option B", "B"), ("Choice C", "C"), ("Answer B", "B"),
    ("Final answer: Option B", "B"), ("The final answer is option B", "B"),
    ("Final answer: Choice C", "C"),
    ("I choose B", "B"), ("I select B", "B"), ("I pick B", "B"),
    ("Based on the video, the answer is D.", "D"), ("A. The shirt looks black.", "A"),
    ("Answer: B. The shirt is gray.", "B"), ("Answer: B (gray)", "B"),
    ("B. Gray.", "B"), ("B) Gray.", "B"), ("(B) Gray.", "B"), ("Gray", "B"), ("GRAY!", "B"),
    ("<think>Answer: A</think>\nB", "B"), ("<answer>C</answer>", "C"),
    ("Answer: A\n<answer>B</answer>", "B"), ("Answer: A\nFinal answer: B", "B"),
    ("Final answer: B\nAnswer: A", "B"), ("Answer: A\nB", "B"), ("```text\nB\n```", "B"),
    ("", ""), (None, ""), ("\n\t", ""), ("A man is walking", ""), ("Because it happened", ""),
    ("A or B", ""), ("A and B", ""), ("A/B", ""), ("A, B", ""), ("Answer: A, B", ""),
    ("Answer: A and B", ""), ("Answer: A or B", ""), ("Answer: A/B", ""), ("Answer: A. or B", ""),
    ("<think>Answer: A", ""), ("E", ""), ("Final answer: E", ""), ("<answer>B", ""),
])
def test_parse_answer(response, expected):
    assert utils.parse_answer(response, OPTIONS) == expected


@pytest.mark.parametrize("response,expected", [
    ("B. A woman singing a song", "B"), ("A. A man playing guitar", "A"),
    ("B. A woman singing", "B"), ("Answer: B. A woman singing", "B"),
    ("Answer: B (a woman singing)", "B"), ("Answer: B (a louder sound)", "B"),
    ("B. A woman singing in the room", "B"), ("Answer: B. I hear a woman singing.", "B"),
    ("B. I hear a woman singing.", "B"), ("Answer: B. a louder sound", "B"),
    ("Answer: A. B", ""), ("Answer: (A) (B)", ""), ("Answer: A or B", ""),
    ("Answer: A and B", ""), ("Answer: A/B", ""), ("Answer: A, B", ""),
    ("Answer: A. or B", ""), ("Answer: (A) [B]", ""), ("Answer: A. B.", ""),
    ("Answer: A. B, C", ""), ("Answer: A. B/C", ""), ("Answer: A. B or C", ""),
    ("Answer: A. B and C", ""), ("Answer: A. B C", ""),
    ("(B", ""), ("[B", ""), ("(B]", ""), ("B]", ""),
])
def test_labelled_prose_and_option_prefixes_precede_choice_lists(response, expected):
    options = ["A. A man playing guitar on stage", "B. A woman singing a song loudly",
               "C. A dog barking at the door", "D. A car honking in traffic"]
    assert utils.parse_answer(response, options) == expected


def test_option_echo_precedes_choice_list_heuristic():
    options = ["A. A minor in the first verse", "B. B major throughout the song", "C. C minor", "D. D major"]
    assert utils.parse_answer("Answer: B. B major throughout the song", options) == "B"
    assert utils.parse_answer("Answer: B. B major throughout", options) == "B"


def test_unique_truncated_option_echo():
    options = ["A. Black wool shirt with buttons", "B. Gray cotton shirt with long sleeves",
               "C. White jacket", "D. Blue vest"]
    assert utils.parse_answer("B. Gray cotton shirt", options) == "B"
    assert utils.parse_answer("B) Gray cotton shirt", options) == "B"
    assert utils.parse_answer("B. Gray", options) == ""
    assert utils.parse_answer("B. Black wool shirt", options) == ""
    options[2] = "C. Gray cotton shirt with short sleeves"
    assert utils.parse_answer("B. Gray cotton shirt", options) == ""
    assert utils.parse_answer("same", ["A. same", "B. same", "C. other", "D. last"]) == ""


def test_duration_metrics_and_actual_stderr_isolation(doc):
    from lmms_eval.evaluator_utils import TaskOutput
    from lmms_eval.api.metrics import clustered_stderr

    aggregation = {
        "accuracy": utils.aggregate_accuracy, "short": utils.aggregate_short,
        "medium": utils.aggregate_medium, "long": utils.aggregate_long,
        "invalid_response_rate": utils.aggregate_invalid_rate,
    }
    task = SimpleNamespace(aggregation=lambda: aggregation)
    output = TaskOutput(task=task, task_config={"cluster_key": "videoID"})
    scores = {"short": [1, 1, 0, 0, 0, 0], "medium": [1] * 6, "long": [0] * 6}
    for duration, values in scores.items():
        for i, correct in enumerate(values):
            row = {**doc, "duration": duration, "videoID": f"{duration}-{i // 3}", "question_id": str(i)}
            metrics = utils.process_results(row, ["B" if correct else ""])
            assert set(metrics) == {"accuracy", duration, "invalid_response_rate"}
            for name, value in metrics.items():
                output.sample_metrics[(name, "none")].append(value)
    output.calculate_clt_aggregate_metric()
    for duration, values in scores.items():
        assert len(output.sample_metrics[(duration, "none")]) == 6
        assert output.agg_metrics[f"{duration}_stderr_clt,none"] == pytest.approx(np.std(values, ddof=1) / np.sqrt(6))
        assert output.agg_metrics[f"{duration}_stderr_clustered,none"] == pytest.approx(
            clustered_stderr(values, [f"{duration}-{i // 3}" for i in range(6)])
        )
        assert aggregation[duration](output.sample_metrics[(duration, "none")]) == pytest.approx(100 * sum(values) / 6)
    assert len(output.sample_metrics[("accuracy", "none")]) == 18
    with pytest.raises(ValueError, match="duration"):
        utils.process_results({**doc, "duration": "unknown"}, ["B"])


def test_breakdowns_exact_dimension_counts_and_invalid_denominator(doc):
    rows = [
        utils.process_results(doc, ["B"])["accuracy"],
        utils.process_results({**doc, "duration": "long", "domain": "Multilingual", "sub_category": "Multilingual"}, [""])["accuracy"],
        utils.process_results({**doc, "duration": "medium", "sub_category": "Multilingual", "task_type": "Counting Problem"}, ["B"])["accuracy"],
    ]
    report = utils.compute_breakdowns(rows)
    assert report["duration"]["short"] == {"correct": 1, "total": 1, "accuracy": 100.0}
    assert report["duration"]["long"] == {"correct": 0, "total": 1, "accuracy": 0.0}
    assert report["domain"]["Multilingual"]["total"] == 1
    assert report["domain"]["Knowledge"] == {"correct": 2, "total": 2, "accuracy": 100.0}
    assert report["sub_category"]["Multilingual"] == {"correct": 1, "total": 2, "accuracy": 50.0}
    assert report["task_type"]["Attribute Perception"]["total"] == 2
    assert report["task_type"]["Counting Problem"]["total"] == 1
    assert utils.aggregate_accuracy(rows) == pytest.approx(200 / 3)
    assert utils.aggregate_invalid_rate([row["invalid"] for row in rows]) == pytest.approx(100 / 3)


class FakeChat:
    rank = 1

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.video_kwargs = {"fps": 2, "max_frames": 16, "max_pixels": 384 * 384}
        self.image_kwargs = {"max_pixels": 512 * 512}
        self.max_num_frames = 128
        self.cache = []
        self.cache_hook = SimpleNamespace(add_partial=lambda *args: self.cache.append(args))

    def _infer_one(self, messages, generation):
        assert self.use_audio_in_video is True
        assert messages.extract_media()[1]
        if hasattr(self, "error"):
            raise self.error
        generation["temperature"] = 99  # Caller generation must be copied.
        return "B"


def request(generation=None, builder=utils.doc_to_messages):
    return SimpleNamespace(task_name=utils.TASK_NAME, args=(
        "prompt", builder, generation or {"do_sample": False, "temperature": 0, "num_beams": 1},
        0, utils.TASK_NAME, "test",
    ))


@pytest.mark.parametrize("value", [False, "False", "false", "0", 0, "no"])
def test_runner_rejects_muted_audio(value):
    with pytest.raises(ValueError, match="use_audio_in_video=True"):
        run.wrap_model_class(FakeChat)(use_audio_in_video=value)


def test_runner_fails_before_model_load_without_audio_probe(monkeypatch):
    calls = []
    monkeypatch.setattr(run.shutil, "which", lambda name: None)
    monkeypatch.setattr(run.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(FakeChat, "__init__", lambda self, **kwargs: calls.append(kwargs))
    with pytest.raises(RuntimeError, match="ffprobe or PyAV"):
        run.wrap_model_class(FakeChat)()
    assert calls == []


@pytest.mark.parametrize("ffprobe,pyav", [("/mock/ffprobe", None), (None, object())])
def test_runner_accepts_either_audio_probe_backend(monkeypatch, ffprobe, pyav):
    monkeypatch.setattr(run.shutil, "which", lambda name: ffprobe)
    monkeypatch.setattr(run.importlib.util, "find_spec", lambda name: pyav)
    assert run.wrap_model_class(FakeChat)().use_audio_in_video is True


def test_runner_audio_and_frame_limits():
    cls = run.wrap_model_class(FakeChat)
    for value in (None, True, "true", "1", "yes"):
        model = cls(use_audio_in_video=value)
        assert model.use_audio_in_video is True and model.init_kwargs["use_audio_in_video"] is True
        assert model.is_simple is False
        assert model.video_kwargs == {} and model.image_kwargs == {}
    model = cls(fps=1.0, max_num_frames=256, max_pixels=1000000)
    assert model.video_kwargs == {"fps": 1.0, "max_frames": 256, "max_pixels": 1000000}
    for kwargs in ({"use_custom_video_loader": True}, {"use_custom_video_loader": "yes"}, {"batch_size": 2}):
        with pytest.raises(ValueError):
            cls(**kwargs)


def test_audio_probe_cached_and_silent_video_invalid(doc, av_clip, monkeypatch):
    run._probe_audio.cache_clear()
    original = run.subprocess.run
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(run.subprocess, "run", counted)
    model = run.wrap_model_class(FakeChat)()
    model.task_dict = {utils.TASK_NAME: {"test": [doc]}}
    req = request()
    assert model.generate_until([req, req, req]) == ["B"] * 3
    assert req.args[2]["temperature"] == 0
    assert len(calls) == 1
    silent = av_clip.with_name("silent.mp4")
    original(["ffmpeg", "-nostdin", "-v", "error", "-i", str(av_clip), "-c:v", "copy", "-an", str(silent)], check=True, capture_output=True)
    model.task_dict[utils.TASK_NAME]["test"] = [{**doc, "videoID": "silent"}]
    errors = []
    monkeypatch.setattr(run, "eval_logger", SimpleNamespace(error=lambda *args: errors.append(args)))
    assert model.generate_until([req]) == [""]
    assert model.use_audio_in_video is True
    assert "audio track" in str(errors[0][-1])
    assert model.cache[-1][-1] == ""


def test_pyav_fallback_closes_container(tmp_path, monkeypatch):
    path = tmp_path / "clip.mp4"
    path.write_bytes(b"synthetic")
    calls = []

    class Container:
        streams = SimpleNamespace(audio=[object()])

        def __enter__(self):
            calls.append("open")
            return self

        def __exit__(self, *args):
            calls.append("close")

    monkeypatch.setattr(run.shutil, "which", lambda name: None)
    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=lambda path: Container()))
    assert run.video_has_audio(path) is True
    assert run.video_has_audio(path) is True
    assert calls == ["open", "close"]


@pytest.mark.parametrize("generation", [
    {"do_sample": True}, {"temperature": 0.1}, {"num_beams": 2},
    {"do_sample": False, "temperature": 0, "thinker_do_sample": True, "thinker_temperature": 0.7},
    {"num_beams": 1, "thinker_num_beams": 4}, {"thinker_num_return_sequences": 2},
    {"thinker_generation_config": {}},
])
def test_runner_rejects_nongreedy(generation):
    with pytest.raises(ValueError, match="greedy"):
        run.wrap_model_class(FakeChat)().generate_until([request(generation)])


def test_inference_errors_stay_in_denominator_and_interrupts_propagate(doc, av_clip):
    model = run.wrap_model_class(FakeChat)()
    model.task_dict = {utils.TASK_NAME: {"test": [doc]}}
    model.error = RuntimeError("synthetic OOM")
    response = model.generate_until([request()])
    assert response == [""]
    metrics = utils.process_results(doc, response)
    assert metrics["accuracy"]["score"] == 0 and metrics["invalid_response_rate"]["score"] == 1
    for error in (KeyboardInterrupt(), SystemExit()):
        model.error = error
        with pytest.raises(type(error)):
            model.generate_until([request()])
    wrong = request()
    wrong.task_name = "unrelated"
    with pytest.raises(ValueError, match="only"):
        model.generate_until([wrong])


def test_scoped_registry_aliases_and_omnispeed_passthrough(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch

    calls = []

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        return FakeChat

    def cli():
        for name in ("qwen2_5_omni", "qwen2_5_omni_chat", "qwen3_omni", "qwen3_omni_chat"):
            cls = models.get_model(name, True)
            assert issubclass(cls, run.OfficialVideoMME)
            assert calls[-1] == (name.removesuffix("_chat"), False)
            model = cls()
            assert model.image_kwargs == {}
            if name.startswith("qwen2_5_omni"):
                expected = {"fps": 2, "max_frames": 768, "min_pixels": 100352, "max_pixels": 112896, "total_pixels": 19267584}
                assert model.video_kwargs == expected
                override = cls(max_num_frames=64, total_pixels=5000000)
                assert override.video_kwargs == {**expected, "max_frames": 64, "total_pixels": 5000000}
                assert model.video_kwargs == expected
            else:
                assert model.video_kwargs == {}
        for name in ("omnispeed", "omnispeed_vlm"):
            assert models.get_model(name, True) is FakeChat
            assert calls[-1] == (name, True)
        with pytest.raises(ValueError):
            models.get_model("unrelated")

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original


def test_task_registration_parquet_loading_and_real_requests(doc, av_clip, tmp_path, monkeypatch):
    from datasets import Dataset
    from lmms_eval.api.task import ConfigurableMessagesTask
    from lmms_eval.tasks import TaskManager
    from lmms_eval.utils import load_yaml_config

    root = tmp_path / "Video-MME"
    (root / "videomme").mkdir(parents=True)
    (root / "data").mkdir()
    av_clip.rename(root / "data" / "clip.MP4")
    rows = [{**doc, "duration": duration, "question_id": str(i)} for i, duration in enumerate(utils.DURATIONS)]
    Dataset.from_list(rows).remove_columns("media_root").to_parquet(str(root / "videomme" / "test-00000.parquet"))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path / "hf-cache"))
    monkeypatch.delenv("VIDEOMME_VIDEO_DIR", raising=False)
    manager = TaskManager(include_path=str(TASK_DIR), include_defaults=False)
    assert utils.TASK_NAME in manager.all_tasks
    config = load_yaml_config(str(TASK_DIR / "omnispeed_videomme.yaml"))
    assert config["cluster_key"] == "videoID" and config["reasoning_tags"] == "none"
    assert config["metadata"]["runner"] == run.__name__ and config["metadata"]["requires_audio"] is True
    assert config["generation_kwargs"] == {
        "max_new_tokens": 16, "temperature": 0, "top_p": 1.0, "num_beams": 1, "do_sample": False,
    }
    task = ConfigurableMessagesTask(config=copy.deepcopy(config))
    docs = task.test_docs()
    assert len(docs) == 3 and [row["duration"] for row in docs] == list(utils.DURATIONS)
    assert task.doc_to_target(docs[0]) == "B"
    # macOS may resolve a lower-case candidate to the upper-case file.
    assert Path(task.doc_to_visual(docs[0])[0]).samefile(root / "data" / "clip.MP4")
    model = run.wrap_model_class(FakeChat)()
    model.task_dict = {utils.TASK_NAME: {"test": docs}}
    requests = [task.construct_requests(doc_id=i, ctx=task.doc_to_text(row), metadata={
        "task": utils.TASK_NAME, "doc_id": i, "repeats": 1, "split": "test",
    }) for i, row in enumerate(docs)]
    assert all(req.args[2]["max_new_tokens"] == 16 for req in requests)
    assert model.generate_until(requests) == ["B"] * 3
    for row in docs:
        assert set(task.process_results(row, ["B"])) == {"accuracy", row["duration"], "invalid_response_rate"}


@pytest.mark.parametrize("cluster_key", ['videoID'])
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

@pytest.mark.parametrize("response,expected", [
    ("The answer is C. Option (A) is wrong.", "C"),
    ("The answer is C. Option A. is incorrect.", "C"),
    ("B. Choice of music", "B"),
    ("B. To the right of the woman. This is the best option because it matches.", "B"),
    ("The answer is C because there are two socks.", "C"),
    ("The answer is C because A is wrong", ""),
    ("A man is walking", ""), ("A dog is barking", ""),
    ("Option A or B", ""), ("Either A or B", ""),
    ("A. Foo / B. Bar", ""), ("<answer>\nB", ""),
    ("B. A woman is smiling", "B"), ("<answer>B</answer>", "B"),
    ("Final answer: Option B", "B"), ("The final answer is option B", "B"),
    ("B. Some explanation. The answer is unclear", "B"),
    ("Answer: B. Answer: unclear", "B"),
])
def test_answer_marker_regressions(response, expected):
    assert utils.parse_answer(response, ["A. Foo", "B. Bar", "C. two socks", "D. other"]) == expected

def test_simple_request_layout(doc, av_clip):
    from lmms_eval.tasks.omnispeed_videomme import run

    model = run.wrap_model_class(FakeChat)()
    model.task_dict = {utils.TASK_NAME: {"test": [doc]}}
    req = request()
    context, builder, generation, doc_id, task, split = req.args
    def forbidden_visual(doc):
        raise AssertionError("The simple visual callback drops audio")
    req.args = (context, generation, forbidden_visual, doc_id, task, split)
    assert model.generate_until([req]) == ["B"]
    assert generation["temperature"] == 0


@pytest.mark.parametrize("response,expected", [
    ("B. Option A is correct", ""), ("B. A is better", ""),
    ("B. Maybe A", ""), ("A. Option B is also possible", ""),
    ("B. Choice (A) is correct", ""), ("B. (A) is better", ""),
    ("The answer is C. Option (A) is wrong.", "C"),
    ("The answer is C. Option A. is incorrect.", "C"),
    ("The answer is (C). Option A is wrong.", "C"),
    ("The answer is [C]: Option A is wrong.", "C"),
    ("B. Choice of music", "B"),
    ("B. To the right of the woman. This is the best option because it matches.", "B"),
    ("The answer is C because there are two socks.", "C"),
    ("B. A woman is smiling", "B"), ("B. Not A.", "B"),
    ("B. (A) is wrong", "B"), ("B. A is not correct", "B"),
])
def test_review_competing_answer_letters(response, expected):
    assert utils.parse_answer(response, ["A. Foo", "B. Bar", "C. two socks", "D. other"]) == expected
