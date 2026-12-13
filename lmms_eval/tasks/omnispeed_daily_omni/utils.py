"""Daily-Omni's official Qwen2.5-Omni `all` protocol, adapted to lmms-eval."""

import json
import os
import re
from collections import defaultdict
from pathlib import Path

from loguru import logger as eval_logger

TASK_NAME = "Omnispeed-Daily-Omni"
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)
REQUIRED_FIELDS = ("Question", "Choice", "Answer", "video_id", "Type", "video_category", "video_duration")
RESULT_PREFIX = "OMNISPEED_DAILY_OMNI_RESULT:"
TYPE_METRICS = {
    "AV Event Alignment": "AV_Event_Alignment",
    "Comparative": "Comparative",
    "Context understanding": "Context_understanding",
    "Event Sequence": "Event_Sequence",
    "Inference": "Inference",
    "Reasoning": "Reasoning",
}
DURATION_METRICS = {"30s": "dur_30s", "60s": "dur_60s"}


def process_docs(dataset, dataset_kwargs=None):
    """Keep every original row, including rows the official loop would skip."""
    root = os.path.expandvars(str((dataset_kwargs or {}).get("data_dir", "")))
    if not root or "${" in root:
        raise ValueError("Set OMNISPEED_DATA_ROOT or dataset_kwargs.data_dir for Daily-Omni")
    root = str(Path(root).expanduser().resolve())
    return dataset.map(lambda doc: {"media_root": root})


def media_paths(doc):
    # Explicit override has the same meaning as the author's --video_base_dir.
    base = os.environ.get("DAILYOMNI_VIDEO_DIR")
    if base is None:
        base = Path(doc["media_root"]) / "Videos"
    base = Path(base).expanduser()
    video_id = str(doc.get("video_id", ""))
    return {
        "video_path": str(base / video_id / f"{video_id}_video.mp4"),
        "audio_path": str(base / video_id / f"{video_id}_audio.wav"),
    }


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    # Preserve the official leading/trailing newline and Python list formatting.
    question, choices = doc.get("Question"), doc.get("Choice")
    return f"""
Your task is to accurately answer multiple-choice questions based on the given video and audio together.
Select the single most accurate answer from the given choices.
Question: {question}
Choices: {choices}
Your answer should be a capital letter representing your choice: A, B, C, or D. Don't generate any other text.
"""


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    raise RuntimeError("Daily-Omni requires chat/messages models or lmms_eval.tasks.omnispeed_daily_omni.run to preserve separate audio")


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    paths = media_paths(doc)
    return [{"role": "user", "content": [
        {"type": "video", "url": paths["video_path"]},
        {"type": "audio", "url": paths["audio_path"]},
        {"type": "text", "text": doc_to_text(doc)},
    ]}]


def build_conversation(doc, *, qwen3=False):
    """Exact HF messages used by the author's Transformers `all` branch."""
    paths = media_paths(doc)
    user = {"role": "user", "content": [
            {"type": "video", "video": paths["video_path"]},
            {"type": "audio", "audio": paths["audio_path"]},
            {"type": "text", "text": doc_to_text(doc).lstrip("\n") if qwen3 else doc_to_text(doc)},
        ]}
    if qwen3:
        return [user]
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        user,
    ]


def doc_to_target(doc):
    return doc.get("Answer") or ""


def extract_choice_letter(text):
    """Literal official extraction, including 'Answer: C' -> 'A'."""
    if not text:
        return None
    s = text.strip()
    if not s:
        return None
    first_char = s[0]
    if first_char in "ABCD":
        return first_char
    first_standalone = re.search(r"\b([ABCD])\b", s)
    if first_standalone:
        return first_standalone.group(1)
    return None


def encode_result(raw_output="", *, failed=False, skipped=False, reason=None):
    """Carry failure status through lmms-eval's string responses and JSON cache."""
    if not isinstance(raw_output, str):
        raise TypeError("Daily-Omni model output must be a string")
    return RESULT_PREFIX + json.dumps({
        "raw_output": raw_output, "failed": failed, "skipped": skipped, "reason": reason,
    }, ensure_ascii=False)


def process_results(doc, results):
    response = results[0] if results else None
    if isinstance(response, str) and response.startswith(RESULT_PREFIX):
        outcome = json.loads(response[len(RESULT_PREFIX):])
    elif os.environ.get("DAILYOMNI_REQUIRE_ENVELOPE") == "1":
        raise ValueError(
            "Daily-Omni requires its official failure-aware runner: "
            "python -m lmms_eval.tasks.omnispeed_daily_omni.run"
        )
    else:
        outcome = {
            "raw_output": response if isinstance(response, str) else "",
            "failed": False, "skipped": False, "reason": None,
        }
    failed = outcome["failed"]
    prediction = None if failed else extract_choice_letter(outcome["raw_output"])
    gold = doc_to_target(doc).strip().upper()
    record = {
        **outcome, "video_id": doc.get("video_id"), "prediction": prediction,
        "invalid": int((not failed) and (prediction is None)),
        "video_category": doc.get("video_category"), "question_type": doc.get("Type"),
        "duration": doc.get("video_duration"),
    }
    invalid_record = {
        "video_id": record["video_id"], "failed": failed, "invalid": record["invalid"],
    }
    # TaskOutput consumes "score" for both CLT and clustered standard errors.
    # Failed rows must remain available for coverage but provide no numeric score.
    if not failed:
        record["score"] = int(prediction is not None and prediction == gold)
        invalid_record["score"] = record["invalid"]
    metrics = {
        "dailyomni_score": record, "evaluated_count": int(not failed),
        "failed_count": int(failed), "invalid_response_rate": invalid_record,
    }
    for key in (TYPE_METRICS.get(doc.get("Type")), DURATION_METRICS.get(doc.get("video_duration"))):
        if key:
            metrics[key] = record
    return metrics


def aggregate_accuracy(results):
    valid = [row for row in results if not row["failed"]]
    for key in ("video_category", "question_type", "duration"):
        groups = defaultdict(list)
        for row in valid:
            groups[row[key]].append(row["score"])
        for category, scores in sorted(groups.items()):
            eval_logger.info("{} {}={}: {:.2f}% ({})", TASK_NAME, key, category, 100 * sum(scores) / len(scores), len(scores))
    if not valid:
        eval_logger.warning("{} accuracy: N/A (0 valid questions; {} failed)", TASK_NAME, len(results))
        return float("nan")  # Official 0/0 = N/A, never a measured zero accuracy.
    score = 100 * sum(row["score"] for row in valid) / len(valid)
    eval_logger.info("{} accuracy: {:.4f}% ({} evaluated, {} failed)", TASK_NAME, score, len(valid), len(results) - len(valid))
    return score


def aggregate_count(results):
    return sum(results)


def aggregate_invalid_rate(results):
    valid = [row for row in results if not row["failed"]]
    return 100.0 * sum(row["invalid"] for row in valid) / len(valid) if valid else float("nan")


def _aggregate_subset(results, field, value):
    valid = [row for row in results if not row["failed"] and row[field] == value]
    return 100.0 * sum(row["score"] for row in valid) / len(valid) if valid else float("nan")


def aggregate_dur_30s(results):
    return _aggregate_subset(results, "duration", "30s")


def aggregate_dur_60s(results):
    return _aggregate_subset(results, "duration", "60s")


def aggregate_type_av_event_alignment(results):
    return _aggregate_subset(results, "question_type", "AV Event Alignment")


def aggregate_type_comparative(results):
    return _aggregate_subset(results, "question_type", "Comparative")


def aggregate_type_context_understanding(results):
    return _aggregate_subset(results, "question_type", "Context understanding")


def aggregate_type_event_sequence(results):
    return _aggregate_subset(results, "question_type", "Event Sequence")


def aggregate_type_inference(results):
    return _aggregate_subset(results, "question_type", "Inference")


def aggregate_type_reasoning(results):
    return _aggregate_subset(results, "question_type", "Reasoning")
