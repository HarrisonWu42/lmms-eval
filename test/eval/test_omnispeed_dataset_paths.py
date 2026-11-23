"""Effective task configuration must select annotations, metadata and audio together."""
import copy
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile as sf

from lmms_eval.api.task import ConfigurableMessagesTask, ConfigurableTask, TaskConfig
from lmms_eval.tasks.audiomarathon_omnispeed import utils as marathon
from lmms_eval.utils import load_yaml_config


TASKS = Path(__file__).resolve().parents[2] / "lmms_eval/tasks"


PORTABLE_TASK_YAMLS = sorted(
    path for directory in TASKS.iterdir()
    if directory.is_dir() and (directory.name.endswith("_omnispeed") or directory.name == "mmau_pro")
    for path in directory.glob("*.yaml")
)


def test_portable_tasks_are_indexed_without_dataset_root(monkeypatch):
    from lmms_eval.tasks import TaskManager

    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    manager = TaskManager()
    for path in PORTABLE_TASK_YAMLS:
        config = load_yaml_config(str(path), mode="simple")
        name = config.get("task")
        if isinstance(name, str):
            assert name in manager.all_tasks
        elif "group" in config:
            assert config["group"] in manager.all_tasks


@pytest.mark.parametrize("path", PORTABLE_TASK_YAMLS, ids=lambda path: path.stem)
def test_portable_task_paths_require_root_only_when_loaded(path, monkeypatch, tmp_path):
    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    indexed = load_yaml_config(str(path), mode="simple")
    if "dataset_path" not in indexed:
        assert load_yaml_config(str(path)) == indexed
        return
    with pytest.raises(ValueError, match="Set OMNISPEED_DATA_ROOT"):
        load_yaml_config(str(path))
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    loaded = load_yaml_config(str(path))
    root = loaded.get("dataset_kwargs", {}).get("data_dir", loaded["dataset_path"])
    assert Path(root).is_relative_to(tmp_path)
    specific = loaded.get("lmms_eval_specific_kwargs", {})
    for kwargs in [specific, *(v for v in specific.values() if isinstance(v, dict))]:
        for key in ("data_dir", "dataset_path", "audio_root"):
            if key in kwargs:
                assert kwargs[key] == root


@pytest.mark.parametrize("nested", [False, True])
def test_audio_directory_expansion_preserves_prompt_literals(tmp_path, monkeypatch, nested):
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    kwargs = {"data_dir": "${OMNISPEED_DATA_ROOT}/AudioMarathon", "post_prompt": "Keep ${LITERAL} unchanged"}
    config = load_yaml_config(yaml_config={
        "dataset_kwargs": {"data_dir": kwargs["data_dir"]},
        "lmms_eval_specific_kwargs": {"default": kwargs} if nested else kwargs,
    }, yaml_dir=str(TASKS))
    resolved = config["lmms_eval_specific_kwargs"]
    if nested:
        resolved = resolved["default"]
    assert resolved["post_prompt"] == "Keep ${LITERAL} unchanged"
    assert resolved["data_dir"] == config["dataset_kwargs"]["data_dir"]
    assert marathon.resolve_audio_path({"audio_path": "TAU/clip.wav"}, resolved) == str(
        (tmp_path / "AudioMarathon/TAU/clip.wav").resolve()
    )


def test_missing_audio_directory_variable_reports_its_name(monkeypatch):
    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    with pytest.raises(ValueError, match="Set OMNISPEED_DATA_ROOT"):
        load_yaml_config(yaml_config={
            "lmms_eval_specific_kwargs": {"data_dir": "${OMNISPEED_DATA_ROOT}/AudioMarathon"},
        }, yaml_dir=str(TASKS))


@pytest.mark.parametrize("name", ["mmar", "mmsu"])
def test_two_task_instances_keep_their_own_dataset_directory(name, tmp_path, monkeypatch):
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("MMSU_OMNISPEED_DATASET_DIR", str(tmp_path / "stale"))
    monkeypatch.setenv("LMMS_EVAL_DATASETS_CACHE", str(tmp_path / "cache"))
    config = load_yaml_config(str(TASKS / f"{name}_omnispeed/{name}_omnispeed.yaml"))
    tasks = []
    for index in range(2):
        root = tmp_path / f"release-{index}"
        (root / "data").mkdir(parents=True)
        (root / "_audio_cache").mkdir()
        doc = {"id": "sample", "question_text": "Which sound?", "multi_choice": ["owl", "rooster"],
               "answer": "rooster", "question_type": "reasoning", "audio_path": "nested/sample.wav"}
        (root / f"{name.upper()}.jsonl").write_text(json.dumps(doc) + "\n", encoding="utf-8")
        metadata = ({"modality": "speech", "subcategory": f"release-{index}"} if name == "mmar"
                    else {"task_name": "speech", "sub_category": f"release-{index}"})
        pq.write_table(pa.Table.from_pylist([{"id": "sample", **metadata}]), root / "data/test.parquet")
        sf.write(root / "_audio_cache/sample.wav", np.zeros(160), 16000)
        current = copy.deepcopy(config)
        current["dataset_kwargs"]["data_dir"] = str(root)
        current["dataset_kwargs"]["cache_dir"] = str(tmp_path / "cache")
        tasks.append((ConfigurableTask(config=current), root, metadata, doc))

    # Check both after loading the second task: no module-global root may leak.
    for task, root, metadata, original in tasks:
        doc = task.test_docs()[0]
        assert all(doc[key] == value for key, value in original.items())
        assert all(doc[key] == value for key, value in metadata.items())
        assert task.doc_to_visual(doc) == [{"type": "audio", "url": str(root / "_audio_cache/sample.wav")}]
        metric = "mmar_accuracy" if name == "mmar" else "accuracy"
        assert task.process_results(doc, ["B"])[metric]["score"] == 1.0


@pytest.mark.parametrize("task_name", ["mmau_pro", "mmau_pro_test_mini"])
@pytest.mark.parametrize("task_class", [ConfigurableTask, ConfigurableMessagesTask])
def test_pro_audio_uses_effective_dataset_path_and_preserves_judge_settings(task_name, task_class, tmp_path, monkeypatch):
    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    config = load_yaml_config(str(TASKS / f"mmau_pro/{task_name}.yaml"))
    original_kwargs = copy.deepcopy(config["lmms_eval_specific_kwargs"]["default"])
    config["dataset_path"] = str(tmp_path / task_name)
    # Exercise the real callback dispatcher without loading a benchmark or judge.
    task = object.__new__(task_class)
    task._config = TaskConfig(**config)
    task.lmms_eval_specific_kwargs = copy.deepcopy(original_kwargs)
    doc = {"id": "sample", "audio_path": ["audio/clip.wav"], "question": "Which sound?", "category": "sound", "choices": ["owl", "rooster"]}
    result = task.doc_to_visual(doc)
    assert result == [{"type": "audio", "audio": str(tmp_path / task_name / "audio/clip.wav")}]
    if task_class is ConfigurableMessagesTask:
        assert task.doc_to_messages(doc) == [{"role": "user", "content": [
            {"type": "audio", "url": str(tmp_path / task_name / "audio/clip.wav")},
            {"type": "text", "text": task.doc_to_text(doc)},
        ]}]
    assert task.lmms_eval_specific_kwargs == original_kwargs


@pytest.mark.parametrize("task_name", ["mmau_pro", "mmau_pro_test_mini"])
def test_pro_aggregation_receives_configured_judge_models(task_name, tmp_path, monkeypatch):
    from lmms_eval.tasks.mmau_pro import utils as pro

    monkeypatch.setenv("OMNISPEED_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(pro, "_EVALUATOR_CONFIG", dict(pro._EVALUATOR_CONFIG))
    monkeypatch.delenv("MMAU_PRO_QWEN_JUDGE_MODEL", raising=False)
    config = load_yaml_config(str(TASKS / f"mmau_pro/{task_name}.yaml"))
    kwargs = dict(config["lmms_eval_specific_kwargs"]["default"])
    kwargs["qwen_judge_model"] = str(tmp_path / "local-judge")
    config["doc_to_text"]({"question": "Which sound?", "choices": ["owl", "rooster"], "category": "sound"}, kwargs)
    aggregate = config["metric_list"][0]["aggregation"]
    assert aggregate.__globals__["_EVALUATOR_CONFIG"]["qwen_judge_model"] == str(tmp_path / "local-judge")
