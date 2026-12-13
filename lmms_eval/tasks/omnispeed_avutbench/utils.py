"""Offline AVUT MCQA: Algorithm 1 prompt, strict answers, and task accuracies."""

import os
import re
from collections import defaultdict
from pathlib import Path

from loguru import logger as eval_logger

__all__ = [
    "TASK_TYPE_TO_CODE", "LETTERS", "process_docs", "doc_to_visual", "doc_to_text",
    "doc_to_messages", "parse_answer", "normalize_gold", "process_results",
    "aggregate_accuracy", "aggregate_invalid_rate", "aggregate_AIE", "aggregate_ACC",
    "aggregate_AEL", "aggregate_AVCM", "aggregate_AVOM", "aggregate_AVTM",
]

TASK_TYPE_TO_CODE = {
    "Audio Information Extraction": "AIE",
    "Audio Content Counting": "ACC",
    "Audio Event Location": "AEL",
    "Audio Character Matching": "AVCM",
    "Audio Object Matching": "AVOM",
    "Audio OCR Matching": "AVTM",
}
LETTERS = "ABCD"


def _local_root(value):
    expanded = os.path.expandvars(str(value))
    if not expanded.strip() or "$" in expanded or "://" in expanded:
        raise ValueError("Set OMNISPEED_DATA_ROOT / data_dir or AVUTBENCH_VIDEO_DIR to a prepared local directory")
    return Path(expanded).expanduser().resolve()


def _relative_video(value):
    if not isinstance(value, str) or not value.strip() or "://" in value or "$" in value:
        raise ValueError(f"Invalid AVUTBench video_path: {value!r}")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"AVUTBench video_path must be relative to the media root: {value!r}")
    return path


def process_docs(dataset, dataset_kwargs=None):
    """Validate without filtering, reordering, or normalizing the released rows."""
    from datasets import Dataset

    root = _local_root((dataset_kwargs or {}).get("data_dir", "${OMNISPEED_DATA_ROOT}/AVUTBenchmark"))
    rows, seen = [], set()
    for doc in dataset:
        question = doc.get("question")
        # Released AV-Gemini row 3632 has a whitespace-only question. Match its
        # identity narrowly and keep the original text and 9,874-row denominator.
        released_blank_question = (
            doc.get("QA_id") == 4357
            and doc.get("task_type") == "Audio Character Matching"
            and doc.get("video_path") == "education/gNHwa4Gbtno.mp4"
            and isinstance(question, str) and question.isspace()
        )
        if not isinstance(question, str) or (not question.strip() and not released_blank_question):
            raise ValueError("AVUTBench question must be non-empty")
        for letter in LETTERS:
            # QA_id=455 has option_C=" ": preserve it, including its whitespace.
            if not isinstance(doc.get(f"option_{letter}"), str):
                raise ValueError(f"AVUTBench option_{letter} must be a string")
        if doc.get("task_type") not in TASK_TYPE_TO_CODE:
            raise ValueError(f"Unknown AVUTBench task_type: {doc.get('task_type')!r}")
        _relative_video(doc.get("video_path"))
        qa_id = doc.get("QA_id")
        if isinstance(qa_id, bool) or not isinstance(qa_id, (int, str)) or not str(qa_id).strip():
            raise ValueError(f"Invalid AVUTBench QA_id: {qa_id!r}")
        if qa_id in seen:
            raise ValueError(f"Duplicate AVUTBench QA_id: {qa_id!r}")
        seen.add(qa_id)
        rows.append({**doc, "media_root": str(root)})
    return Dataset.from_list(rows)


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    override = os.environ.get("AVUTBENCH_VIDEO_DIR")
    root = _local_root(override if override is not None else doc["media_root"])
    relative = _relative_video(doc["video_path"])
    candidates = [
        root / relative,
        root / relative.name,
        root / "videos" / relative,
        root / "videos" / relative.name,
        root / "data" / relative.name,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return [str(path)]
    raise FileNotFoundError(
        f"AVUTBench video {doc['video_path']!r} missing or empty; searched: "
        + ", ".join(str(path) for path in candidates)
    )


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    options = "\n".join(f"{letter}. {doc[f'option_{letter}']}" for letter in "ABCD")
    return (
        "Select the best answer to the following multiple-choice question based on the video.\n"
        f"{doc['question']}\n"
        f"{options}\n"
        "Respond with only the letter (A, B, C, or D) of the correct option. The best answer is:"
    )


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    return [{"role": "user", "content": [
        {"type": "video", "url": doc_to_visual(doc, lmms_eval_specific_kwargs)[0]},
        {"type": "text", "text": doc_to_text(doc, lmms_eval_specific_kwargs)},
    ]}]


def parse_answer(response, options=()):
    """Accept a complete answer payload; never guess from a leading article."""
    if not isinstance(response, str):
        return ""
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE).strip()
    if re.search(r"</?think\b", text, flags=re.IGNORECASE):
        return ""
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    remainder = re.sub(r"<answer>.*?</answer>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"</?answer\b", remainder, flags=re.IGNORECASE):
        return ""
    if tags:
        answers = {parse_answer(tag, options) for tag in tags}
        return answers.pop() if len(answers) == 1 else ""
    fenced = re.fullmatch(r"```(?:text)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    marker = re.search(
        r"\b(?:(?:the\s+)?(?:best\s+|correct\s+|final\s+)?(?:answer|option|choice)"
        r"(?:\s+is\s*:?|\s*[:：=])|I\s+choose\s*:?)\s*",
        text, flags=re.IGNORECASE,
    )
    if marker:
        if re.search(r"\b[A-D]\b", text[:marker.start()]):
            return ""
        text = text[marker.end():].strip()
    if not text:
        return ""
    match = re.fullmatch(
        r"(?:([A-D])|\(\s*([A-D])\s*\)|\[\s*([A-D])\s*\]"
        r"|\\boxed\{\s*(?:([A-D])|\\text\{\s*([A-D])\s*\})\s*\}"
        r"|\*\*([A-D])\*\*|`([A-D])`)[.!:)]?",
        text, flags=re.IGNORECASE,
    )
    if match:
        return next(value.upper() for value in match.groups() if value)
    normalized = " ".join(text.split()).casefold().rstrip(".!。")
    matches = {
        letter for letter, body in zip(LETTERS, options)
        if isinstance(body, str) and body.strip()
        and normalized in {" ".join(value.split()).casefold().rstrip(".!。")
                           for value in (body, *(f"{letter}{delimiter} {body}" for delimiter in ".!:)"))}
    }
    return matches.pop() if len(matches) == 1 else ""


def normalize_gold(raw_answer, options):
    """Normalize released gold anomalies independently from prediction parsing."""
    if not isinstance(raw_answer, str):
        return None
    text = raw_answer.strip()
    if len(text) == 1 and text.upper() in LETTERS:
        return text.upper()
    matches = [
        letter for letter, body in zip(LETTERS, options)
        if isinstance(body, str) and body.strip() and text.casefold() == body.strip().casefold()
    ]
    return matches[0] if len(matches) == 1 else None


def process_results(doc, results):
    options = [doc[f"option_{letter}"] for letter in LETTERS]
    task_code = TASK_TYPE_TO_CODE[doc["task_type"]]
    gold = normalize_gold(doc.get("answer"), options)
    prediction = parse_answer(results[0] if results else None, options)
    record = {
        "qa_id": doc["QA_id"], "video_path": doc["video_path"],
        "video_type": doc.get("video_type", "unknown"), "task_type": doc["task_type"],
        "task_code": task_code, "answer": gold, "pred_answer": prediction,
        "invalid": int(not prediction), "invalid_gold": gold is None,
        "score": int(gold is not None and prediction == gold),
    }
    # Each subset metric receives only its own samples, including for bootstrap stderr.
    return {"accuracy": record, "invalid_response_rate": {"score": record["invalid"], "video_path": doc["video_path"]}, task_code: record}


def _accuracy(results):
    return 100.0 * sum(row["score"] for row in results) / len(results) if results else 0.0


def aggregate_accuracy(results):
    for field in ("task_code", "video_type"):
        groups = defaultdict(list)
        for row in results:
            groups[row[field]].append(row)
        for label, rows in sorted(groups.items()):
            eval_logger.info("Omnispeed-AVUTBench {}={}: {:.4f}% ({} questions)", field, label, _accuracy(rows), len(rows))
    invalid_gold = sum(row["invalid_gold"] for row in results)
    log = eval_logger.warning if invalid_gold else eval_logger.info
    log("Omnispeed-AVUTBench invalid gold: {} (kept in denominator)", invalid_gold)
    score = _accuracy(results)
    eval_logger.info("Omnispeed-AVUTBench accuracy: {:.4f}% ({} questions)", score, len(results))
    return score


def aggregate_invalid_rate(results):
    return 100.0 * sum(item["score"] if isinstance(item, dict) else item for item in results) / len(results) if results else 0.0


def _task_accuracy(results, task_code):
    return _accuracy([row for row in results if row["task_code"] == task_code])


def aggregate_AIE(results):
    return _task_accuracy(results, "AIE")


def aggregate_ACC(results):
    return _task_accuracy(results, "ACC")


def aggregate_AEL(results):
    return _task_accuracy(results, "AEL")


def aggregate_AVCM(results):
    return _task_accuracy(results, "AVCM")


def aggregate_AVOM(results):
    return _task_accuracy(results, "AVOM")


def aggregate_AVTM(results):
    return _task_accuracy(results, "AVTM")
