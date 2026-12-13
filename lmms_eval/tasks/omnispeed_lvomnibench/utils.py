"""Local LVOmniBench annotations, official prompts, and failure-aware metrics."""

import ast
import json
import math
import os
import re
import string
from pathlib import Path

from loguru import logger as eval_logger

__all__ = [
    "TASK_NAME", "RESULT_PREFIX", "SYSTEM_PROMPT", "SUPER_CATEGORY_MAP",
    "parse_duration_seconds", "duration_bucket", "process_docs", "video_path",
    "doc_to_visual", "doc_to_text", "doc_to_target", "doc_to_messages", "build_conversation",
    "extract_choice_answer", "encode_result", "process_results", "aggregate_accuracy", "aggregate_accuracy_all",
    "aggregate_difficulty_low", "aggregate_difficulty_medium", "aggregate_difficulty_high",
    "aggregate_cat_perception", "aggregate_cat_understanding", "aggregate_cat_inference", "aggregate_cat_logical",
    "aggregate_dur_10_25m", "aggregate_dur_25_40m", "aggregate_dur_gt_40m",
    "aggregate_invalid_rate", "aggregate_count",
]

TASK_NAME = "Omnispeed-LVOmniBench"
RESULT_PREFIX = "OMNISPEED_LVOMNIBENCH_RESULT:"
SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech. "
    "Please analyze the video carefully and select the most appropriate answer from the given options."
)
SUPER_CATEGORY_MAP = {
    "Attribute Perception": "Perception",
    "Counting": "Perception",
    "Music Perception": "Perception",
    "Event Understanding": "Understanding",
    "Human-Centric Understanding": "Understanding",
    "Spatial Inference": "Inference",
    "Sound Inference": "Inference",
    "Temporal Inference": "Inference",
    "Logical Reasoning": "Logical",
}
BREAKDOWN_FIELDS = (
    "difficulty", "super_category", "question_type", "audio_type",
    "duration_bucket", "video_category", "sub_category",
)
SLICE_METRICS = {
    "difficulty_low": ("difficulty", "Low"),
    "difficulty_medium": ("difficulty", "Medium"),
    "difficulty_high": ("difficulty", "High"),
    "cat_perception": ("super_category", "Perception"),
    "cat_understanding": ("super_category", "Understanding"),
    "cat_inference": ("super_category", "Inference"),
    "cat_logical": ("super_category", "Logical"),
    "dur_10_25m": ("duration_bucket", "10-25min"),
    "dur_25_40m": ("duration_bucket", "25-40min"),
    "dur_gt_40m": ("duration_bucket", ">40min"),
}


def _normalize_options(raw):
    if isinstance(raw, str):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            raw = [line.strip() for line in raw.splitlines() if line.strip()]
    if not isinstance(raw, (list, tuple)) or len(raw) < 2 or not all(isinstance(option, str) for option in raw):
        raise ValueError("LVOmniBench options must contain at least two strings")
    return list(raw)


def parse_duration_seconds(value):
    try:
        parts = [float(part) for part in str(value).strip().split(":")]
    except ValueError:
        raise ValueError(f"Invalid LVOmniBench duration: {value!r}") from None
    if not 1 <= len(parts) <= 3 or any(not math.isfinite(part) or part < 0 for part in parts):
        raise ValueError(f"Invalid LVOmniBench duration: {value!r}")
    return sum(part * 60 ** power for power, part in enumerate(reversed(parts)))


def duration_bucket(seconds):
    if seconds <= 1500:
        return "10-25min"
    if seconds <= 2400:
        return "25-40min"
    return ">40min"


def process_docs(dataset, dataset_kwargs=None):
    from datasets import Dataset

    root = os.path.expandvars(str((dataset_kwargs or {}).get("data_dir", "${OMNISPEED_DATA_ROOT}/LVOmniBench")))
    if not root or "${" in root:
        raise ValueError("Set OMNISPEED_DATA_ROOT or dataset_kwargs.data_dir for LVOmniBench")
    root = str(Path(root).expanduser().resolve())
    rows = []
    for index, row in enumerate(dataset):
        if not all(row.get(key) for key in ("video_id", "question", "options")):
            raise ValueError(f"Malformed LVOmniBench annotation at row {index}")
        answer = str(row.get("correct_option") or row.get("answer") or "").strip().upper()
        if answer not in {"A", "B", "C", "D"}:
            raise ValueError(f"Invalid LVOmniBench correct_option at row {index}: {answer!r}")
        seconds = parse_duration_seconds(row["duration"])
        rows.append({
            **row, "options": _normalize_options(row["options"]), "correct_option": answer,
            "media_root": root, "duration_seconds": seconds,
            "super_category": SUPER_CATEGORY_MAP.get(row.get("question_type"), "unknown"),
        })
    return Dataset.from_list(rows)


def video_path(doc):
    relative = str(doc["video_id"])
    if relative.startswith("videos/"):
        relative = relative[len("videos/"):]
    if relative.endswith(".mp4"):
        relative = relative[:-4]
    relative += ".mp4"
    override = os.environ.get("LVOMNIBENCH_VIDEO_DIR")
    if override:
        root = Path(os.path.expandvars(override)).expanduser()
        candidates = (root / relative, root / "videos" / relative)
    else:
        root = Path(doc.get("media_root") or Path(os.environ["OMNISPEED_DATA_ROOT"]) / "LVOmniBench")
        candidates = (root / "videos" / relative, root / relative)
    return str(next((path for path in candidates if path.is_file()), candidates[0]))


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    return [video_path(doc)]


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    options_text = "\n".join(_normalize_options(doc["options"]))
    return (
        f"Question: {doc['question']}\n"
        f"Options:\n{options_text}\n\n"
        "Select the best answer from the options above. "
        "Directly provide the letter representing your choice and nothing else. "
        "Do not include the full text of the option, do not provide any explanation."
    )


def doc_to_target(doc):
    return str(doc.get("correct_option") or doc.get("answer")).strip().upper()


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "video", "url": video_path(doc)},
            {"type": "text", "text": doc_to_text(doc)},
        ]},
    ]


def build_conversation(doc):
    messages = doc_to_messages(doc)
    messages[1]["content"][0] = {"type": "video", "video": video_path(doc)}
    return messages


def _option_text(text):
    return " ".join(text.casefold().translate(str.maketrans("", "", string.punctuation)).split())


def _has_competing_choice(tail, chosen):
    mentions = re.finditer(
        r"(?i:\b(?:option|choice)\s*)\(?([A-D])\b\)?|\(([A-D])\)|\b([A-D])\b", tail,
    )
    for mention in mentions:
        letter = next(group for group in mention.groups() if group)
        if letter == chosen:
            continue
        after = tail[mention.end():]
        before = tail[:mention.start()]
        # An uppercase article in ordinary prose is not another answer label.
        if mention.group(3) == "A" and re.match(
            r"\s+(?!(?:is|was|seems|would|could|should|must|might|can|will)\b)[a-z]+\b", after,
        ):
            continue
        if re.search(r"(?i)\b(?:not|wrong|incorrect|false|invalid)\s*$", before) or re.match(
            r"(?i)^[\s.,:;!?]*(?:(?:is|was|seems|would\s+be|must\s+be)\s+)?"
            r"(?:wrong|incorrect|not|false|invalid)\b", after,
        ):
            continue
        return True
    return False


def extract_choice_answer(response, options=()):
    """Accept explicit, unambiguous A-D answers; never guess a letter from prose."""
    text = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", str(response or ""), flags=re.I | re.S).strip()
    if not text or re.search(r"</?think\b", text, re.I):
        return None
    closed_tag = r"<\s*answer\s*>(.*?)<\s*/\s*answer\s*>"
    tagged = re.findall(closed_tag, text, flags=re.I | re.S)
    remainder = re.sub(closed_tag, "", text, flags=re.I | re.S)
    if re.search(r"<\s*/?\s*answer\b", remainder, re.I):
        return None
    tagged_choices = {extract_choice_answer(body, options) for body in tagged}
    if tagged and (None in tagged_choices or len(tagged_choices) != 1):
        return None
    # Full option text/body is permitted, including an option starting with 'A man'.
    matches = set()
    normalized = _option_text(text)
    for index, option in enumerate(_normalize_options(options) if options else []):
        if index >= 4:
            break
        body = re.sub(r"^\s*[A-D][.):]\s*", "", option, flags=re.I)
        if normalized in {_option_text(body), _option_text(option)}:
            matches.add(chr(65 + index))
    if matches:
        return next(iter(matches)) if len(matches) == 1 else None
    # Verbatim options can themselves contain combinations such as 'B and C'.
    if re.search(r"\b[A-D]\s*(?:or|and|/)\s*[A-D]\b", text):
        return None

    patterns = (
        r"\\boxed\{\s*(?:\\text\{\s*([A-D])\s*\}|([A-D]))\s*\}",
        r"\*\*\s*([A-D])\s*\*\*",
        r"<answer>\s*([A-D])(?:\s*|[.):]\s*[^<>]*)</answer>",
        # Bare letters need punctuation or an explicit explanation following an
        # uppercase choice; a trailing word boundary alone also matches article 'a'.
        r"\b(?:THE\s+)?(?:BEST\s+|CORRECT\s+|FINAL\s+)?(?:(?:ANSWER|OPTION|CHOICE)\s*(?:IS|:)|I\s+(?:CHOOSE|SELECT|PICK))\s*"
        r"(?:\(\s*([A-D])\s*\)|\[\s*([A-D])\s*\]|([A-D])(?=$|[.):,;!?]|\s*\n|\s+\()|"
        r"(?-i:([A-D]))(?=\s+(?:because|since|as|for|is|was)\b))",
        r"^\s*[\[(]([A-D])[\])]",
        r"^\s*([A-D])(?:$|[.):,;!?]|\s*\n)",
    )
    found = [match for pattern in patterns for match in re.finditer(pattern, text, re.I)]
    candidates = tagged_choices | {group.upper() for match in found for group in match.groups() if group}
    if len(candidates) != 1:
        return None
    chosen = next(iter(candidates))
    for match in found:
        for index, group in enumerate(match.groups(), 1):
            if group and group.upper() == chosen:
                tail = text[match.end(index):]
                if re.match(r"[.):,;!?]", tail) and _has_competing_choice(tail, chosen):
                    return None
    return chosen


def encode_result(raw_response="", *, failed=False, reason=""):
    return RESULT_PREFIX + json.dumps({"raw_response": raw_response, "failed": bool(failed), "reason": reason}, ensure_ascii=False)


def process_results(doc, results):
    response = results[0] if results else None
    if not isinstance(response, str) or not response.startswith(RESULT_PREFIX):
        raise ValueError("Use python -m lmms_eval.tasks.omnispeed_lvomnibench.run for official failure-aware inference")
    outcome = json.loads(response[len(RESULT_PREFIX):])
    excluded = bool(outcome["failed"])
    prediction = extract_choice_answer(outcome["raw_response"], doc["options"])
    seconds = doc.get("duration_seconds")
    if seconds is None:
        seconds = parse_duration_seconds(doc["duration"])
    invalid = int(not excluded and prediction is None)
    record = {
        **outcome, "video_id": doc.get("video_id"), "excluded": excluded, "prediction": prediction,
        "invalid": invalid,
        **{field: str(doc.get(field) or "unknown") for field in BREAKDOWN_FIELDS},
        "super_category": doc.get("super_category") or SUPER_CATEGORY_MAP.get(doc.get("question_type"), "unknown"),
        "duration_bucket": duration_bucket(seconds),
    }
    invalid_record = {"video_id": record["video_id"], "excluded": excluded, "invalid": invalid}
    # TaskOutput reads "score" for CLT and clustered stderr, even for failures.
    # Keep excluded rows for coverage, without contributing numerical observations.
    if not excluded:
        record["score"] = int(prediction == doc_to_target(doc))
        invalid_record["score"] = invalid
    return {
        "lvomnibench_accuracy": record,
        "accuracy_all": {"score": record.get("score", 0), "video_id": record["video_id"]}, "invalid_response_rate": invalid_record,
        **{metric: record for metric, (field, value) in SLICE_METRICS.items() if record[field] == value},
        "evaluated_count": int(not excluded), "excluded_count": int(excluded),
    }


def _percent(results, key="score"):
    valid = [row for row in results if not row["excluded"]]
    return 100 * sum(row[key] for row in valid) / len(valid) if valid else float("nan")


def aggregate_accuracy_all(results):
    return 100.0 * sum(row["score"] for row in results) / len(results) if results else float("nan")


def aggregate_accuracy(results):
    valid = [row for row in results if not row["excluded"]]
    score = _percent(valid)
    eval_logger.info("{}: {:.4f}%, evaluated_count={}, excluded_count={}, invalid_response_rate={:.4f}%",
                     TASK_NAME, score, len(valid), len(results) - len(valid), aggregate_invalid_rate(valid))
    for field in BREAKDOWN_FIELDS:
        for value in sorted({row[field] for row in valid}):
            rows = [row for row in valid if row[field] == value]
            eval_logger.info("{} {}={}: {:.4f}% (n={})", TASK_NAME, field, value, _percent(rows), len(rows))
    return score


def _slice_accuracy(results, metric):
    field, value = SLICE_METRICS[metric]
    return _percent([row for row in results if row[field] == value])


def aggregate_difficulty_low(results):
    return _slice_accuracy(results, "difficulty_low")


def aggregate_difficulty_medium(results):
    return _slice_accuracy(results, "difficulty_medium")


def aggregate_difficulty_high(results):
    return _slice_accuracy(results, "difficulty_high")


def aggregate_cat_perception(results):
    return _slice_accuracy(results, "cat_perception")


def aggregate_cat_understanding(results):
    return _slice_accuracy(results, "cat_understanding")


def aggregate_cat_inference(results):
    return _slice_accuracy(results, "cat_inference")


def aggregate_cat_logical(results):
    return _slice_accuracy(results, "cat_logical")


def aggregate_dur_10_25m(results):
    return _slice_accuracy(results, "dur_10_25m")


def aggregate_dur_25_40m(results):
    return _slice_accuracy(results, "dur_25_40m")


def aggregate_dur_gt_40m(results):
    return _slice_accuracy(results, "dur_gt_40m")


def aggregate_invalid_rate(results):
    return _percent(results, "invalid")


def aggregate_count(results):
    return sum(results)
