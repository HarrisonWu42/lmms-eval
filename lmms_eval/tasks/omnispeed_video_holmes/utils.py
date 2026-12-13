"""Official Video-Holmes prompt, answer extraction, and metrics.

This task reads prepared local data; it never downloads or extracts media.
See README.md for the upstream source and intentional protocol differences.
"""

import os
import re
from pathlib import Path

from loguru import logger as eval_logger

__all__ = [
    "QUESTION_TYPES", "LETTERS", "MediaDirectoryNotFoundError", "process_docs", "doc_to_visual", "doc_to_text",
    "doc_to_messages", "parse_answer", "process_results", "aggregate_accuracy",
    "aggregate_invalid_rate", "aggregate_answer_tag_rate", "aggregate_SR",
    "aggregate_IMC", "aggregate_TCI", "aggregate_TA", "aggregate_MHR",
    "aggregate_PAR", "aggregate_CTI",
]

QUESTION_TYPES = ("SR", "IMC", "TCI", "TA", "MHR", "PAR", "CTI")
LETTERS = "ABCDEF"


class MediaDirectoryNotFoundError(FileNotFoundError):
    pass


def _validate_doc(doc):
    video_id = doc["video ID"]
    if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
        raise ValueError(f"Invalid Video-Holmes video ID: {video_id!r}")
    question_id = doc["Question ID"]
    if isinstance(question_id, bool) or not isinstance(question_id, int) or question_id < 1:
        raise ValueError(f"Invalid Video-Holmes question ID: {question_id!r}")
    if doc["Question Type"] not in QUESTION_TYPES:
        raise ValueError(f"Unknown Video-Holmes question type: {doc['Question Type']!r}")
    if not isinstance(doc["Question"], str) or not doc["Question"].strip():
        raise ValueError(f"Empty question: {question_id}")
    options = doc["Options"]
    if not isinstance(options, dict) or set(options) != set(LETTERS):
        raise ValueError(f"Question {question_id} must have exactly A-F options")
    if any(not isinstance(value, str) or not value.strip() for value in options.values()):
        raise ValueError(f"Question {question_id} has an empty option")
    if not isinstance(doc["Answer"], str) or doc["Answer"] not in options:
        raise ValueError(f"Invalid answer for question {question_id}")


def process_docs(dataset, dataset_kwargs=None):
    """Keep the original rows and labels; exclude explanations from task records."""
    from datasets import Dataset

    root = os.path.expandvars(str((dataset_kwargs or {}).get("data_dir", "")))
    if not root or "${" in root:
        raise ValueError("Set OMNISPEED_DATA_ROOT or dataset_kwargs.data_dir for Video-Holmes")
    root = str(Path(root).expanduser().resolve())
    rows, seen = [], set()
    for doc in dataset:
        _validate_doc(doc)
        question_id = doc["Question ID"]
        if question_id in seen:
            raise ValueError(f"Duplicate Video-Holmes question ID: {question_id}")
        seen.add(question_id)
        rows.append({
            "video ID": doc["video ID"], "Question ID": question_id,
            "Question Type": doc["Question Type"], "Question": doc["Question"],
            "Options": {letter: doc["Options"][letter] for letter in LETTERS},
            "Answer": doc["Answer"], "media_root": root,
        })
    if not rows:
        raise ValueError("Video-Holmes test annotations are empty")
    return Dataset.from_list(rows)


def _resolve_video_dir(media_root: str) -> Path:
    override = os.environ.get("VIDEO_HOLMES_VIDEO_DIR")
    if override:
        expanded = os.path.expandvars(override)
        if not expanded.strip() or "$" in expanded or "://" in expanded:
            raise ValueError("Set VIDEO_HOLMES_VIDEO_DIR to a prepared local directory")
        base = Path(expanded).expanduser().resolve()
        for candidate in (base / "videos_cropped", base / "videos", base):
            if candidate.is_dir():
                return candidate
        raise MediaDirectoryNotFoundError(f"VIDEO_HOLMES_VIDEO_DIR does not exist: {base}")

    root = Path(media_root)
    for candidate in (root / "videos_cropped", root / "videos"):
        if candidate.is_dir():
            return candidate
    if (root / "videos.zip").is_file():
        raise MediaDirectoryNotFoundError(
            f"Video-Holmes media directory not found under {root} (found unextracted {root / 'videos.zip'}). "
            "Extract videos.zip to a writable directory and set VIDEO_HOLMES_VIDEO_DIR=/path/to/videos_cropped."
        )
    raise MediaDirectoryNotFoundError(
        f"Video-Holmes media directory not found under {root} "
        "(expected videos_cropped/ or videos/, or set VIDEO_HOLMES_VIDEO_DIR)."
    )


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    video_id = doc["video ID"]
    if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
        raise ValueError(f"Invalid Video-Holmes video ID: {video_id!r}")
    video_dir = _resolve_video_dir(doc["media_root"])
    # Select a directory once by layout, not a different fallback for each file.
    # Like the official runner, always pass the path and let inference try it.
    return [str(video_dir / f"{video_id}.mp4")]


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    # Exact official evaluate.py wording and A-F option formatting.
    options = ", ".join(f"{letter}: {doc['Options'][letter]}" for letter in LETTERS)
    return (
        "Based on the given video, reason and answer the single-choice question. "
        "Provide your reasoning between the <think> and </think> tags, and then give "
        "your final answer between the <answer> and </answer> tags. "
        f"The question is: {doc['Question']}. The options are: {options}. Your answer:"
    )


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    path = doc_to_visual(doc, lmms_eval_specific_kwargs)[0]
    return [{"role": "user", "content": [
        {"type": "video", "url": path},
        {"type": "text", "text": doc_to_text(doc, lmms_eval_specific_kwargs)},
    ]}]


def parse_answer(response):
    """Match the author's case-sensitive two-pass A-F extraction, including quirks.

    The official model returns strings. None/non-string framework outputs are
    normalized to the same 'Wrong' value used for official inference failures.
    """
    if not isinstance(response, str):
        response = "Wrong"
    matches = re.findall(r"<answer>\s*(.*?)\s*</answer>", response, re.DOTALL)
    choice = matches[-1].strip() if matches else response
    # Preserve official priority: all formatted A-F patterns before any bare letter.
    for letter in LETTERS:
        if f"{letter} " in choice or f"{letter}:" in choice or f"[{letter}" in choice:
            return letter
    for letter in LETTERS:
        if letter in choice:
            return letter
    return "WRONG"


def process_results(doc, results):
    question_type = doc["Question Type"]
    if question_type not in QUESTION_TYPES:
        raise ValueError(f"Unknown Video-Holmes question type: {question_type!r}")
    raw = results[0] if results and isinstance(results[0], str) else "Wrong"
    prediction = parse_answer(raw)
    record = {
        "question_id": doc["Question ID"], "video_id": doc["video ID"],
        "video ID": doc["video ID"],  # YAML cluster_key; retain video_id for log compatibility.
        "question_type": doc["Question Type"], "answer": doc["Answer"],
        "pred_answer": prediction, "invalid": int(prediction == "WRONG"),
        "has_answer_tag": int(bool(re.search(r"<answer>.*?</answer>", raw, re.DOTALL))),
        "score": int(prediction == doc["Answer"]),
    }
    return {"accuracy": record, "invalid_response_rate": {"score": record["invalid"], "video ID": doc["video ID"]},
            "answer_tag_rate": {"score": record["has_answer_tag"], "video ID": doc["video ID"]}, question_type: record}


def _accuracy(results):
    return 100.0 * sum(row["score"] for row in results) / len(results) if results else 0.0


def aggregate_accuracy(results):
    accuracy = _accuracy(results)
    eval_logger.info("Omnispeed-VideoHolmes accuracy: {:.4f}% ({} questions)", accuracy, len(results))
    return accuracy


def aggregate_invalid_rate(results):
    return 100.0 * sum(item["score"] if isinstance(item, dict) else item for item in results) / len(results) if results else 0.0


def aggregate_answer_tag_rate(results):
    return 100.0 * sum(item["score"] if isinstance(item, dict) else item for item in results) / len(results) if results else 0.0


def _accuracy_by_type(results, question_type):
    return _accuracy([row for row in results if row["question_type"] == question_type])


def aggregate_SR(results):
    return _accuracy_by_type(results, "SR")


def aggregate_IMC(results):
    return _accuracy_by_type(results, "IMC")


def aggregate_TCI(results):
    return _accuracy_by_type(results, "TCI")


def aggregate_TA(results):
    return _accuracy_by_type(results, "TA")


def aggregate_MHR(results):
    return _accuracy_by_type(results, "MHR")


def aggregate_PAR(results):
    return _accuracy_by_type(results, "PAR")


def aggregate_CTI(results):
    return _accuracy_by_type(results, "CTI")
