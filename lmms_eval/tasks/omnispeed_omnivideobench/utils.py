"""Official OmniVideoBench prompts, answer normalization, and valid-result scoring."""

import ast
import json
import os
import re
import string
from pathlib import Path

from loguru import logger as eval_logger

__all__ = [
    "TASK_NAME", "RESULT_PREFIX", "SYSTEM_PROMPT", "GENERATION",
    "convert_duration_to_seconds", "duration_bucket", "process_docs", "video_path",
    "doc_to_visual", "doc_to_text", "doc_to_messages", "build_conversation",
    "extract_model_answer", "clean_text", "encode_result", "process_results", "aggregate_accuracy", "aggregate_accuracy_all",
    "aggregate_audio_speech", "aggregate_audio_sound", "aggregate_audio_music",
    "aggregate_dur_0_1m", "aggregate_dur_1_5m", "aggregate_dur_5_10m", "aggregate_dur_10_30m", "aggregate_count",
]

TASK_NAME = "Omnispeed-OmniVideoBench"
RESULT_PREFIX = "OMNISPEED_OMNIVIDEOBENCH_RESULT:"
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
GENERATION = {"max_new_tokens": 1024, "temperature": 0.7, "do_sample": True}

SLICE_METRICS = {
    "audio_speech": ("audio_type", "Speech"),
    "audio_sound": ("audio_type", "Sound"),
    "audio_music": ("audio_type", "Music"),
    "dur_0_1m": ("duration_bucket", "(0,1]min"),
    "dur_1_5m": ("duration_bucket", "(1,5]min"),
    "dur_5_10m": ("duration_bucket", "(5,10]min"),
    "dur_10_30m": ("duration_bucket", "(10,30]min"),
}


def _normalize_options(raw):
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            raw = [line.strip() for line in raw.splitlines() if line.strip()]
    if not isinstance(raw, (list, tuple)) or len(raw) < 2 or not all(isinstance(option, str) for option in raw):
        raise ValueError("OmniVideoBench options must contain at least two strings")
    return list(raw)


def duration_bucket(seconds):
    if seconds <= 60:
        return "(0,1]min"
    if seconds <= 300:
        return "(1,5]min"
    if seconds <= 600:
        return "(5,10]min"
    return "(10,30]min"


def _flatten_video_record(record):
    if "questions" not in record:
        return [record]
    shared = {key: value for key, value in record.items() if key != "questions"}
    return [{**shared, **question} for question in record["questions"]]


def convert_duration_to_seconds(time_str):
    # Literal official dataloader behavior: the release uses MM:SS.
    parts = time_str.split(":")
    if len(parts) != 2:
        raise ValueError("Invalid time format. Please use 'MM:SS' or 'HH:MM:SS'.")
    return int(parts[0]) * 60 + int(parts[1])


def process_docs(dataset, dataset_kwargs=None):
    """Adapt flat/nested releases; apply the author's strict duration < limit filter."""
    from datasets import Dataset

    root = os.path.expandvars(str((dataset_kwargs or {}).get("data_dir", "")))
    if not root or "${" in root:
        raise ValueError("Set OMNISPEED_DATA_ROOT or dataset_kwargs.data_dir for OmniVideoBench")
    root = str(Path(root).expanduser().resolve())
    max_duration = int(os.environ.get("OMNIVIDEOBENCH_MAX_DURATION", "6000"))
    rows, total = [], 0
    for video in dataset:
        for row in _flatten_video_record(video):
            total += 1
            seconds = convert_duration_to_seconds(row["duration"])
            if seconds >= max_duration:
                continue
            # The official loop cannot score malformed rows (model_answer=None
            # later triggers .startswith). Stop explicitly instead of inventing a score.
            if not all(row.get(key) for key in ("video", "question", "options", "correct_option")):
                raise ValueError(f"Malformed OmniVideoBench annotation at QA row {total - 1}")
            rows.append({**row, "options": _normalize_options(row["options"]), "media_root": root, "duration_seconds": seconds})
    eval_logger.info("{}: {} / {} questions have duration < {}s", TASK_NAME, len(rows), total, max_duration)
    if not rows:
        raise ValueError("No OmniVideoBench QA pairs remain after duration filtering")
    return Dataset.from_list(rows)


def video_path(doc):
    base = os.environ.get("OMNIVIDEOBENCH_VIDEO_DIR")
    if base is None:
        root = doc.get("media_root") or Path(os.environ["OMNISPEED_DATA_ROOT"]) / "OmniVideoBench"
        base = Path(root) / "videos"
    relative = str(doc["video"])
    if relative.startswith("videos/"):
        relative = relative[len("videos/"):]
    if not relative.endswith(".mp4"):
        relative += ".mp4"
    return str(Path(base).expanduser() / relative)


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    return [video_path(doc)]


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    options_text = "\n".join(_normalize_options(doc["options"]))
    return (
        "You are given a video. Based on the content of the video, answer the following question:\n\n"
        f"Question:\n{doc['question']}\n\n"
        f"Options:\n{options_text}\n\n"
        "Answer with the option's letter directly(e.g., A, B, C, or D)."
        "If your access to the video content is limited, at least one option that is more likely than the others must be chosen."
        "Mustn't give any other reason for can not choose!"
    )


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    return [{"role": "user", "content": [
        {"type": "video", "url": video_path(doc)},
        {"type": "text", "text": doc_to_text(doc)},
    ]}]


def build_conversation(doc):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "video": video_path(doc)},
            {"type": "text", "text": doc_to_text(doc)},
        ]},
    ]


def extract_model_answer(response_text, prompt=None):
    # Literal official extraction, including splitting at the last 'assistant'.
    if "assistant" in response_text:
        model_answer = response_text.split("assistant")[-1].strip()
    else:
        model_answer = response_text.split(prompt)[-1].strip()
    box_match = re.search(r"/box\{([^}]+)\}", model_answer)
    if box_match:
        model_answer = box_match.group(1).strip()
    boxed_match = re.search(r"\\boxed\{([^}]+)\}", model_answer)
    if boxed_match:
        model_answer = boxed_match.group(1).strip()
    return model_answer


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    box_match = re.search(r"/box\{([^}]+)\}", text)
    if box_match:
        text = box_match.group(1)
    if text and len(text) > 1 and text[1] == ".":
        text = text[0]
    text_clean = text.translate(str.maketrans("", "", string.punctuation))
    return " ".join(text_clean.split())


def encode_result(model_answer, raw_response=""):
    return RESULT_PREFIX + json.dumps({"model_answer": model_answer, "raw_response": raw_response}, ensure_ascii=False)


def process_results(doc, results):
    response = results[0] if results else None
    if not isinstance(response, str) or not response.startswith(RESULT_PREFIX):
        raise ValueError("Use python -m lmms_eval.tasks.omnispeed_omnivideobench.run for official failure-aware inference")
    outcome = json.loads(response[len(RESULT_PREFIX):])
    answer = outcome["model_answer"]
    # Same prefix filter as the author's valid_results list, including model-produced Error: text.
    excluded = answer.startswith(("Video file not found", "Error:"))
    seconds = doc.get("duration_seconds")
    if seconds is None and doc.get("duration") is not None:
        seconds = convert_duration_to_seconds(str(doc["duration"]))
    record = {
        **outcome, "video": doc.get("video"), "excluded": excluded,
        "audio_type": str(doc.get("audio_type") or "unknown"),
        "duration_bucket": duration_bucket(seconds) if seconds is not None else "unknown",
        "question_type": str(doc.get("question_type") or "unknown"),
        "video_type": str(doc.get("video_type") or "unknown"),
    }
    # TaskOutput uses the presence of "score" to select numerical observations.
    # Excluded rows retain coverage metadata but must not enter either stderr.
    if not excluded:
        record["score"] = int(clean_text(answer) == clean_text(doc["correct_option"]))
    return {
        "omnivideobench_perception_score": record,
        "accuracy_all": {"score": record.get("score", 0), "video": record["video"]},
        **{metric: record for metric, (field, value) in SLICE_METRICS.items() if record[field] == value},
        "evaluated_count": int(not excluded), "excluded_count": int(excluded),
    }


def aggregate_accuracy_all(results):
    return 100.0 * sum(row["score"] for row in results) / len(results) if results else float("nan")


def aggregate_accuracy(results):
    valid = [row for row in results if not row["excluded"]]
    for field in ("audio_type", "duration_bucket", "question_type", "video_type"):
        for value in sorted({row[field] for row in valid}):
            rows = [row for row in valid if row[field] == value]
            eval_logger.info("{} {}={}: {:.4f}% (n={})", TASK_NAME, field, value, _accuracy(rows), len(rows))
    if not valid:
        eval_logger.warning("{}: no questions were processed", TASK_NAME)
        return float("nan")
    score = 100 * sum(row["score"] for row in valid) / len(valid)
    eval_logger.info("{}: {:.4f}% ({} valid, {} excluded)", TASK_NAME, score, len(valid), len(results) - len(valid))
    return score


def aggregate_count(results):
    return sum(results)


def _accuracy(results):
    valid = [row for row in results if not row["excluded"]]
    return 100 * sum(row["score"] for row in valid) / len(valid) if valid else float("nan")


def _slice_accuracy(results, metric):
    field, value = SLICE_METRICS[metric]
    return _accuracy([row for row in results if row[field] == value])


def aggregate_audio_speech(results):
    return _slice_accuracy(results, "audio_speech")


def aggregate_audio_sound(results):
    return _slice_accuracy(results, "audio_sound")


def aggregate_audio_music(results):
    return _slice_accuracy(results, "audio_music")


def aggregate_dur_0_1m(results):
    return _slice_accuracy(results, "dur_0_1m")


def aggregate_dur_1_5m(results):
    return _slice_accuracy(results, "dur_1_5m")


def aggregate_dur_5_10m(results):
    return _slice_accuracy(results, "dur_5_10m")


def aggregate_dur_10_30m(results):
    return _slice_accuracy(results, "dur_10_30m")
