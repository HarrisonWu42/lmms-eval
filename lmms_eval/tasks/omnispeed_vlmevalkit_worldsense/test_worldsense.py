"""Run from lmms-eval: python -m pytest -q <this directory> -p no:cacheprovider."""

from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

TASK_DIR = Path(__file__).parent
spec = importlib.util.spec_from_file_location("worldsense_under_test", TASK_DIR / "utils.py")
ws = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ws)


@pytest.fixture
def raw():
    return {"clip": {
        "video_id": "clip", "duration": "<1min", "domain": "Music", "sub_category": "Covers",
        "audio_class": ["Speech", "Music"], "video_caption": "MUST NOT LEAK INTO THE PROMPT",
        "task0": {"question": "What changes?", "candidates": ["A. quieter", "B. louder", "C. unchanged"],
                  "answer": "B", "task_domain": "Reasoning", "task_type": "Audio Change"},
        "task1": {"question": "Where?", "candidates": ["A. left", "B. right", "C. above", "D. below"],
                  "answer": "D", "task_domain": "Understanding", "task_type": "Spatial Relation"},
    }}


@pytest.fixture
def doc(raw, tmp_path):
    return ws.flatten_annotations(raw, tmp_path)[0]


@pytest.mark.parametrize("response,expected", [
    ("A", "A"), ("b", "B"), ("C.", "C"), ("(B)", "B"), ("[C]", "C"),
    ("**B**", "B"), ("`B`", "B"), (r"\boxed{C}", "C"),
    (r"\boxed{\text{B}}", "B"), (r"\boxed{B.}", "B"),
    ("Option B", "B"), ("Choice C", "C"), ("Answer B", "B"),
    ("Final answer: Option B", "B"), ("The final answer is option B", "B"),
    ("Final answer: Choice C", "C"),
    ("I choose B", "B"), ("I select B", "B"), ("I pick B", "B"),
    ("The correct choice is C", "C"), ("B) louder", "B"), ("(B) louder", "B"),
    ("Answer: B (louder)", "B"), ("The answer is **B** (louder).", "B"),
    ("LOUDER!", "B"), ("(B) LOUDER.", "B"),
    ("Answer: C", "C"), ("The answer is B", "B"), ("The correct answer is **B**.", "B"),
    ("Because the sound rises, the final answer: B", "B"),
    ("First I considered A.\nFinal answer: B", "B"),
    ("The answer is A.\nC", "C"), ("Final answer:\nB", "B"),
    ("<think>Answer: A</think>\nB", "B"),
    ("<answer>C</answer>", "C"), ("Answer: A\n<answer>B</answer>", "B"),
    ("Answer: B. The audio grows louder.", "B"),
    ("louder", "B"), ("B. louder", "B"),
    ("", None), (None, None), ("\n\t", None),
    ("Because it happened", None), ("A dog is barking", None),
    ("The answer is a dog", None), ("I cannot determine the answer.", None),
    ("A or B", None), ("A/B", None), ("Answer: A or B", None),
    ("A and B", None), ("A, B", None), ("A man is walking", None),
    ("Answer: A and B", None), ("Answer: A/B", None),
    ("Answer: A, B", None), ("Answer: A. or B", None),
    ("<think>Answer: A", None), ("Answer: Z", None),
    ("<answer>B", None), ("<answer>\nB", None),
    ("D", None), ("Answer: D", None), ("Answer: B\nFinal answer: D", None),
])
def test_answer_parser(response, expected):
    assert ws.parse_answer(response, {"A": "quieter", "B": "louder", "C": "unchanged"}) == expected


@pytest.mark.parametrize("response,expected", [
    ("Answer: B. A woman singing", "B"), ("Answer: B (a woman singing)", "B"),
    ("Answer: B (a louder sound)", "B"), ("Answer: B. a louder sound", "B"),
    ("B. A woman singing in the room", "B"), ("Answer: B. I hear a woman singing.", "B"),
    ("B. I hear a woman singing.", "B"),
    ("Answer: A or B", None), ("Answer: A and B", None), ("Answer: A/B", None),
    ("Answer: A, B", None), ("Answer: A. or B", None), ("Answer: A. B", None),
    ("Answer: (A) (B)", None), ("Answer: (A) [B]", None), ("Answer: A. B.", None),
    ("Answer: A. B, C", None), ("Answer: A. B/C", None), ("Answer: A. B or C", None),
    ("Answer: A. B and C", None), ("Answer: A. B C", None),
    ("(B", None), ("[B", None), ("(B]", None), ("B]", None),
])
def test_labelled_prose_does_not_confuse_articles_with_choice_lists(response, expected):
    choices = {"A": "A man playing guitar", "B": "A woman singing", "C": "A dog barking", "D": "A car honking"}
    assert ws.parse_answer(response, choices) == expected


def test_exact_option_echo_precedes_choice_list_heuristic():
    choices = {"A": "A minor", "B": "B major", "C": "C minor"}
    assert ws.parse_answer("Answer: B. B major", choices) == "B"


def test_ambiguous_answer_text_is_not_guessed():
    assert ws.parse_answer("same", {"A": "same", "B": "same", "C": "other"}) is None
    assert ws.parse_answer("B", {"A": "same", "B": "same", "C": "other"}) == "B"


def test_flatten_preserves_all_questions_and_domains(raw, tmp_path):
    rows = ws.flatten_annotations(raw, tmp_path)
    assert [row["index"] for row in rows] == [0, 1]
    assert [row["question_id"] for row in rows] == ["clip/task0", "clip/task1"]
    assert [row["answer"] for row in rows] == ["B", "D"]
    assert all(row["domain"] == "Music" for row in rows)
    assert rows[0]["task_domain"] == "Reasoning"
    assert "video_caption" not in rows[0]
    assert ws.flatten_annotations(raw, tmp_path / "other")[0]["media_root"] != rows[0]["media_root"]


@pytest.mark.parametrize("field,value", [("answer", "D"), ("candidates", ["A. only"]), ("question", "")])
def test_bad_annotations_fail(raw, tmp_path, field, value):
    raw["clip"]["task0"][field] = value
    with pytest.raises(ValueError):
        ws.flatten_annotations(raw, tmp_path)


def test_bad_video_id_fails(raw, tmp_path):
    raw["../clip"] = raw.pop("clip")
    with pytest.raises(ValueError):
        ws.flatten_annotations(raw, tmp_path)


def test_unlabelled_audio_keeps_questions_in_overall_score(raw, tmp_path):
    raw["clip"]["audio_class"] = []
    rows = ws.flatten_annotations(raw, tmp_path)
    assert len(rows) == 2
    records = [ws.worldsense_process_results(row, [row["answer"]])["accuracy"] for row in rows]
    report = ws.dimension_scores(records)
    assert report["overall"]["overall"]["all"] == {"accuracy": 100.0, "count": 2, "invalid": 0}
    assert "audio_class" not in report["overall"]


def test_prompt_has_options_but_no_caption_or_subtitle(doc):
    prompt = ws.worldsense_doc_to_text(doc)
    assert "corresponding audio" in prompt
    assert "(A, B, or C)" in prompt
    assert all(option in prompt for option in doc["candidates"])
    assert "MUST NOT LEAK" not in prompt and "subtitle" not in prompt.lower()
    assert prompt.endswith("Answer: ")


@pytest.mark.parametrize("frames,n,expected", [(100, 4, [20, 40, 60, 80]), (2, 4, [0, 0, 1, 1]), (1, 3, [0, 0, 0])])
def test_vlmevalkit_frame_positions(frames, n, expected):
    assert ws.sample_frame_indices(frames, n) == expected


@pytest.mark.parametrize("n", [0, -1, 1.5, True])
def test_invalid_frame_settings_fail(n):
    with pytest.raises(ValueError):
        ws.sample_frame_indices(10, n)


def test_simple_interface_and_missing_media_fail(doc):
    with pytest.raises(RuntimeError, match="chat-style"):
        ws.worldsense_doc_to_visual(doc, {"media_mode": "frames_audio"})
    with pytest.raises(FileNotFoundError):
        ws.worldsense_doc_to_messages(doc)


def test_empty_predictions_are_wrong_for_every_gold(doc):
    for label in "ABC":
        item = {**doc, "answer": label}
        result = ws.worldsense_process_results(item, [""])
        assert result["accuracy"]["score"] == 0
        assert result["invalid_response_rate"]["score"] == 1


def test_no_gold_leakage_and_question_weighted_metrics(doc):
    records = []
    for gold in ["B", "A", "C"]:
        item = {**doc, "answer": gold, "question_id": f"clip/{gold}"}
        result = ws.worldsense_process_results(item, ["Answer: B"])["accuracy"]
        assert result["pred_answer"] == "B"
        records.append(result)
    records.append(ws.worldsense_process_results({**doc, "domain": "Games", "question_id": "other/0"}, [""])["accuracy"])
    assert ws.worldsense_aggregate_results(records) == 25.0
    report = ws.dimension_scores(records)
    assert report["overall"]["domain"]["Music"]["accuracy"] == pytest.approx(100 / 3)
    assert report["overall"]["task_domain"]["Reasoning"]["count"] == 4
    assert report["overall"]["audio_class"]["Speech"]["count"] == 4
    assert report["overall"]["overall"]["all"]["count"] == 4
    assert ws.aggregate_invalid_rate([r["invalid"] for r in records]) == 25.0
    assert ws.worldsense_aggregate_results([]) == 0


@pytest.fixture
def av_clip(tmp_path):
    path = tmp_path / "videos" / "clip.mp4"
    path.parent.mkdir()
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=64x48:rate=12",
        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100", "-t", "1",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(path),
    ], check=True, capture_output=True)
    return path


def test_real_media_decode_and_chat_protocol(doc, av_clip):
    before = sorted(p.relative_to(av_clip.parent.parent) for p in av_clip.parent.parent.rglob("*"))
    messages = ws.worldsense_doc_to_messages(doc, {"media_mode": "frames_audio", "frame_num": 4})
    content = messages[0]["content"]
    assert [part["type"] for part in content] == ["text"] + ["image"] * 4 + ["audio", "text"]
    assert content[0]["text"] == ws.SYSTEM_PROMPT
    assert ws.SYSTEM_PROMPT not in content[-1]["text"]
    assert all(part["url"].size == (64, 48) for part in content[1:5])
    audio = content[5]["url"]
    assert audio.dtype == np.float32 and audio.ndim == 1 and 15000 <= len(audio) <= 17000
    assert np.isfinite(audio).all() and np.max(np.abs(audio)) > 0.01
    assert sorted(p.relative_to(av_clip.parent.parent) for p in av_clip.parent.parent.rglob("*")) == before
    from lmms_eval.protocol import ChatMessages
    hf = ChatMessages(messages=messages).to_hf_messages()
    assert len(hf[0]["content"]) == 7
    assert hf[0]["content"][5]["audio"] is audio


def test_missing_audio_is_not_silently_ignored(av_clip):
    silent = av_clip.with_name("silent.mp4")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(av_clip), "-c:v", "copy", "-an", str(silent)], check=True, capture_output=True)
    with pytest.raises(RuntimeError, match="Cannot decode"):
        ws._read_audio(silent)


def test_actual_task_registration_loading_and_requests(raw, tmp_path, monkeypatch, av_clip):
    from lmms_eval.tasks import TaskManager
    from lmms_eval.api.task import ConfigurableMessagesTask
    from lmms_eval.utils import load_yaml_config
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    root = tmp_path / "WorldSense"
    root.mkdir()
    (root / "videos").mkdir()
    av_clip.rename(root / "videos" / "clip.mp4")
    (root / "worldsense_qa.json").write_text(json.dumps(raw))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path / "hf-cache"))
    manager = TaskManager(include_path=str(TASK_DIR), include_defaults=False)
    assert "Omnispeed-VLMEvalKit-WorldSense" in manager.all_tasks
    config = load_yaml_config(str(TASK_DIR / "omnispeed_vlmevalkit_worldsense.yaml"))
    assert config["reasoning_tags"] == "none"
    assert config["cluster_key"] == "video"
    assert config["num_fewshot"] == 0
    assert config["metadata"]["runner"] == run.__name__
    assert config["metadata"]["requires_audio"] is True
    assert config["generation_kwargs"] == {
        "max_new_tokens": 32, "temperature": 0, "top_p": 1.0, "num_beams": 1, "do_sample": False,
    }
    task = ConfigurableMessagesTask(config=copy.deepcopy(config))
    assert len(task.test_docs()) == 2
    assert task.doc_to_target(task.test_docs()[0]) == "B"
    assert task.doc_to_text(task.test_docs()[0]).endswith("Answer: ")
    result = task.process_results(task.test_docs()[0], ["Answer: B"])
    assert result["accuracy"]["score"] == 1
    assert result["accuracy"]["video"] == "clip"
    assert task.aggregation()["accuracy"]([result["accuracy"]]) == 100.0

    # Exercise the real request loop up to the model boundary, without weights.
    class InspectMessages:
        batch_size = 1
        rank = 1

        def _infer_one(self, messages, gen_kwargs):
            images, videos, audios = messages.extract_media()
            assert not images and len(videos) == 1 and not audios
            assert self.use_audio_in_video is True
            assert gen_kwargs["temperature"] == 0
            return "Answer: B"

    class Base(InspectMessages):
        def __init__(self, **kwargs):
            pass

    model = run.wrap_model_class(Base)()
    model.task_dict = {task.config.task: {"test": task.test_docs()}}
    model.cache_hook = SimpleNamespace(add_partial=lambda *args: None)
    requests = [task.construct_requests(
        doc_id=i, ctx=task.doc_to_text(doc),
        metadata={"task": task.config.task, "doc_id": i, "repeats": 1, "split": "test"},
    ) for i, doc in enumerate(task.test_docs())]
    responses = model.generate_until(requests)
    assert responses == ["Answer: B", "Answer: B"]
    assert [task.process_results(doc, [response])["accuracy"]["score"]
            for doc, response in zip(task.test_docs(), responses)] == [1, 0]


def test_four_choice_prompt(raw, tmp_path):
    doc = ws.flatten_annotations(raw, tmp_path)[1]
    assert "(A, B, C, or D)" in ws.worldsense_doc_to_text(doc)


def test_native_video_and_system_order(doc, av_clip):
    content = ws.worldsense_doc_to_messages(doc)[0]["content"]
    assert [part["type"] for part in content] == ["text", "video", "text"]
    assert content[0]["text"] == ws.SYSTEM_PROMPT
    assert content[1]["url"] == str(av_clip)
    assert content[0]["text"] + "\n" + content[-1]["text"] == ws.worldsense_doc_to_text(doc)
    assert ws.worldsense_doc_to_visual(doc) == [str(av_clip)]


def test_video_validation_and_cached_probe(doc, av_clip, monkeypatch):
    ws._probe_audio.cache_clear()
    original = ws.subprocess.run
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(ws.subprocess, "run", counted)
    ws.worldsense_doc_to_messages(doc)
    ws.worldsense_doc_to_visual(doc)
    assert len(calls) == 1
    silent = av_clip.with_name("silent.mp4")
    original(["ffmpeg", "-nostdin", "-v", "error", "-i", str(av_clip), "-c:v", "copy", "-an", str(silent)], check=True, capture_output=True)
    silent_doc = {**doc, "video_path": "videos/silent.mp4"}
    for builder in (ws.worldsense_doc_to_messages, ws.worldsense_doc_to_visual):
        with pytest.raises(RuntimeError, match="audio track"):
            builder(silent_doc)
    av_clip.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="empty"):
        ws.worldsense_doc_to_messages(doc)


def test_decord_sampling_preferred(monkeypatch):
    calls = []

    class Reader:
        def __init__(self, path):
            calls.append(path)

        def __len__(self):
            return 100

        def get_batch(self, indices):
            calls.append(indices)
            return SimpleNamespace(asnumpy=lambda: np.zeros((len(indices), 2, 3, 3), dtype=np.uint8))

    monkeypatch.setitem(sys.modules, "decord", SimpleNamespace(VideoReader=Reader))
    assert len(ws._read_frames("clip.mp4", 4)) == 4
    assert calls == ["clip.mp4", [20, 40, 60, 80]]


class FakeChat:
    rank = 1

    def __init__(self, **kwargs):
        self.init_kwargs = kwargs
        self.video_kwargs = {"fps": 2, "max_frames": 16, "max_pixels": 384 * 384}
        self.image_kwargs = {"max_pixels": 512 * 512}
        self.max_num_frames = 128  # Constructor defaults must not become caps.
        self.cache = []
        self.cache_hook = SimpleNamespace(add_partial=lambda *args: self.cache.append(args))

    def _infer_one(self, messages, generation):
        self.last_messages = messages
        if hasattr(self, "error"):
            raise self.error
        return "B"


def world_request(doc, builder=None, generation=None):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import utils

    return SimpleNamespace(task_name=utils.TASK_NAME, args=(
        "prompt", builder or utils.worldsense_doc_to_messages,
        generation or {"do_sample": False, "temperature": 0, "num_beams": 1},
        0, utils.TASK_NAME, "test",
    ))


@pytest.mark.parametrize("value", [False, "False", "false", "0", 0, "no"])
def test_runner_rejects_muted_native_audio(value):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    with pytest.raises(ValueError, match="use_audio_in_video=True"):
        run.wrap_model_class(FakeChat)(use_audio_in_video=value)


@pytest.mark.parametrize("media_mode", [None, "video", "frames_audio"])
def test_runner_fails_before_model_load_without_audio_probe(monkeypatch, media_mode):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    calls = []
    monkeypatch.setattr(run.shutil, "which", lambda name: None)
    monkeypatch.setattr(run.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(FakeChat, "__init__", lambda self, **kwargs: calls.append(kwargs))
    with pytest.raises(RuntimeError, match="ffprobe or PyAV"):
        run.wrap_model_class(FakeChat)(media_mode=media_mode)
    assert calls == []


@pytest.mark.parametrize("ffprobe,pyav", [("/mock/ffprobe", None), (None, object())])
def test_runner_accepts_either_audio_probe_backend(monkeypatch, ffprobe, pyav):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    monkeypatch.setattr(run.shutil, "which", lambda name: ffprobe)
    monkeypatch.setattr(run.importlib.util, "find_spec", lambda name: pyav)
    cls = run.wrap_model_class(FakeChat)
    assert cls().use_audio_in_video is True
    assert cls(media_mode="frames_audio", use_audio_in_video=0).use_audio_in_video is False


def test_runner_media_budgets_and_explicit_frames_audio(doc, av_clip):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    cls = run.wrap_model_class(FakeChat)
    model = cls()
    assert model.is_simple is False and model.use_audio_in_video is True
    assert model.video_kwargs == {} and model.image_kwargs == {}
    configured = cls(fps=1.0, max_num_frames=256, max_pixels=900000, total_pixels=19267584)
    assert configured.video_kwargs == {"fps": 1.0, "max_frames": 256, "max_pixels": 900000, "total_pixels": 19267584}
    assert configured.image_kwargs == {"max_pixels": 900000}
    model = cls(media_mode="frames_audio", frame_num=32, use_audio_in_video=False)
    model.task_dict = {ws.TASK_NAME: {"test": [doc]}}
    assert model.generate_until([world_request(doc)]) == ["B"]
    images, videos, audios = model.last_messages.extract_media()
    assert len(images) == 32 and not videos and len(audios) == 1
    assert model.use_audio_in_video is False
    with pytest.raises(ValueError, match="custom_video_loader"):
        cls(use_custom_video_loader=True)


@pytest.mark.parametrize("generation", [
    {"do_sample": True}, {"temperature": 0.1}, {"num_beams": 2},
    {"do_sample": False, "temperature": 0, "thinker_do_sample": True, "thinker_temperature": 0.7},
    {"num_beams": 1, "thinker_num_beams": 4}, {"thinker_num_return_sequences": 2},
    {"thinker_generation_config": {}},
])
def test_runner_rejects_nongreedy(generation):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    with pytest.raises(ValueError, match="greedy"):
        run.wrap_model_class(FakeChat)().generate_until([world_request({}, generation=generation)])


def test_runner_failure_denominator_and_interrupts(doc, av_clip):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    model = run.wrap_model_class(FakeChat)()
    model.task_dict = {ws.TASK_NAME: {"test": [doc]}}
    model.error = RuntimeError("synthetic decode failure")
    responses = model.generate_until([world_request(doc)])
    assert responses == [""] and model.cache[-1][-1] == ""
    assert ws.worldsense_process_results(doc, responses)["invalid_response_rate"]["score"] == 1
    for error in (KeyboardInterrupt(), SystemExit()):
        model.error = error
        with pytest.raises(type(error)):
            model.generate_until([world_request(doc)])


def test_runner_registry_aliases_passthrough_and_scope(monkeypatch):
    from lmms_eval import models
    from lmms_eval.cli import dispatch
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    calls = []

    def original(name, force_simple=False):
        calls.append((name, force_simple))
        return FakeChat

    def cli():
        for name in ("qwen2_5_omni", "qwen2_5_omni_chat", "qwen3_omni", "qwen3_omni_chat"):
            assert issubclass(models.get_model(name, True), run.OfficialWorldSense)
            assert calls[-1] == (name.removesuffix("_chat"), False)
        for name in ("omnispeed", "omnispeed_vlm"):
            assert models.get_model(name, True) is FakeChat
            assert calls[-1] == (name, True)
        with pytest.raises(ValueError):
            models.get_model("unrelated")

    monkeypatch.setattr(models, "get_model", original)
    monkeypatch.setattr(dispatch, "main", cli)
    run.main()
    assert models.get_model is original


@pytest.mark.parametrize("cluster_key", ['video'])
def test_invalid_rate_clt_and_clustered(doc, cluster_key):
    import numpy as np
    from lmms_eval.api.metrics import clustered_stderr
    from lmms_eval.evaluator_utils import TaskOutput

    output = TaskOutput(task=SimpleNamespace(aggregation=lambda: {"invalid_response_rate": ws.aggregate_invalid_rate}),
                        task_config={"cluster_key": cluster_key})
    values = [0, 0, 1, 1, 1, 0]
    clusters = ["first"] * 3 + ["second"] * 3
    for invalid, cluster in zip(values, clusters):
        row = {**doc, cluster_key: cluster}
        record = ws.worldsense_process_results(row, ["" if invalid else "B"])["invalid_response_rate"]
        assert record["score"] == invalid and record[cluster_key] == cluster
        output.sample_metrics[("invalid_response_rate", "none")].append(record)
    output.calculate_clt_aggregate_metric()
    assert output.agg_metrics["invalid_response_rate_stderr_clt,none"] == pytest.approx(np.std(values, ddof=1) / np.sqrt(6))
    assert output.agg_metrics["invalid_response_rate_stderr_clustered,none"] == pytest.approx(clustered_stderr(values, clusters))
    records = output.sample_metrics[("invalid_response_rate", "none")]
    assert ws.aggregate_invalid_rate(records) == ws.aggregate_invalid_rate(values) == 50

@pytest.mark.parametrize("response,expected", [
    ("The answer is C. Option (A) is wrong.", "C"),
    ("The answer is C. Option A. is incorrect.", "C"),
    ("B. Choice of music", "B"),
    ("B. To the right of the woman. This is the best option because it matches.", "B"),
    ("The answer is C because there are two socks.", "C"),
    ("The answer is C because A is wrong", None),
    ("A man is walking", None), ("A dog is barking", None),
    ("Option A or B", None), ("Either A or B", None),
    ("A. Foo / B. Bar", None), ("<answer>\nB", None),
    ("B. A woman is smiling", "B"), ("<answer>B</answer>", "B"),
    ("Final answer: Option B", "B"), ("The final answer is option B", "B"),
    ("B. Some explanation. The answer is unclear", "B"),
    ("Answer: B. Answer: unclear", "B"),
])
def test_answer_marker_regressions(response, expected):
    assert ws.parse_answer(response, {"A": "Foo", "B": "Bar", "C": "two socks", "D": "other"}) == expected

def test_simple_request_layout(doc, av_clip):
    from lmms_eval.tasks.omnispeed_vlmevalkit_worldsense import run

    model = run.wrap_model_class(FakeChat)()
    model.task_dict = {ws.TASK_NAME: {"test": [doc]}}
    req = world_request(doc)
    context, builder, generation, doc_id, task, split = req.args
    def forbidden_visual(doc):
        raise AssertionError("The simple visual callback drops audio")
    req.args = (context, generation, forbidden_visual, doc_id, task, split)
    assert model.generate_until([req]) == ["B"]
    assert model.last_messages is not None


@pytest.mark.parametrize("response,expected", [
    ("B. Option A is correct", None), ("B. A is better", None),
    ("B. Maybe A", None), ("A. Option B is also possible", None),
    ("B. Choice (A) is correct", None), ("B. (A) is better", None),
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
    assert ws.parse_answer(response, {"A": "Foo", "B": "Bar", "C": "two socks", "D": "other"}) == expected
