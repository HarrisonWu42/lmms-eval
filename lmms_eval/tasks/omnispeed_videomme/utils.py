"""Video-MME's official subtitle-free prompt and deterministic MCQ scoring."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

try:
    from loguru import logger as eval_logger
except ImportError:
    import logging

    eval_logger = logging.getLogger(__name__)

__all__ = [
    "process_docs", "doc_to_visual", "doc_to_text", "doc_to_messages",
    "parse_answer", "process_results", "compute_breakdowns", "aggregate_accuracy",
    "aggregate_short", "aggregate_medium", "aggregate_long", "aggregate_invalid_rate",
]

TASK_NAME = "Omnispeed-VideoMME"
LETTERS = "ABCD"
DURATIONS = ("short", "medium", "long")
DOMAINS = (
    "Knowledge", "Film & Television", "Sports Competition",
    "Artistic Performance", "Life Record", "Multilingual",
)
SUB_CATEGORIES = (
    "Humanity & History", "Literature & Art", "Biology & Medicine", "Finance & Commerce",
    "Astronomy", "Geography", "Law", "Life Tip", "Technology", "Animation",
    "Movie & TV Show", "Documentary", "News Report", "Esports", "Basketball", "Football",
    "Athletics", "Other Sports", "Stage Play", "Magic Show", "Variety Show", "Acrobatics",
    "Handicraft", "Food", "Fashion", "Daily Life", "Travel", "Pet & Animal", "Exercise",
    "Multilingual",
)
TASK_TYPES = (
    "Temporal Perception", "Spatial Perception", "Attribute Perception",
    "Action Recognition", "Object Recognition", "OCR Problems", "Counting Problem",
    "Temporal Reasoning", "Spatial Reasoning", "Action Reasoning", "Object Reasoning",
    "Information Synopsis",
)
DIMENSIONS = ("duration", "domain", "sub_category", "task_type")
PROMPT = (
    "Select the best answer to the following multiple-choice question based on the video. "
    "Respond with only the letter (A, B, C, or D) of the correct option."
)
_LABEL = r"(?:\(([A-Z])\)|\[([A-Z])\]|([A-Z]))"
_ANSWER_MARKER = re.compile(
    r"\b(?:(?:the\s+)?(?:(?:final|correct|best)\s+)?(?:answer|option|choice)"
    r"(?:\s+is\s*:?\s*|\s*[:：=]\s*)(?:(?:option|choice)\s+)?"
    r"|(?:i\s+)?(?:choose|select|pick)\s*:?\s+(?:(?:option|choice)\s+)?)",
    re.IGNORECASE,
)
_CHOICE_LIST = re.compile(
    r"(?:or|and)\b|[/,]|(?:\([A-Z]\)|\[[A-Z]\])(?:\s|[.,/]|$)"
    r"|[A-Z](?:[.)。:,/]|$|\s+(?:or|and)\b)|(?-i:[B-HJ-Z]\s)",
    re.IGNORECASE,
)


def _local_path(value):
    expanded = os.path.expandvars(os.fspath(value))
    if not expanded.strip() or "$" in expanded or "://" in expanded:
        raise ValueError("Set OMNISPEED_DATA_ROOT / dataset_kwargs.data_dir to a prepared local directory")
    return Path(expanded).expanduser().resolve()


def process_docs(dataset, dataset_kwargs=None):
    """Attach the resolved root without filtering, reordering, or changing labels."""
    root = _local_path((dataset_kwargs or {}).get("data_dir", "${OMNISPEED_DATA_ROOT}/Video-MME"))
    # Dataset.map is sufficient; importing datasets here would hinder CPU-only tests.
    return dataset.map(lambda doc: {"media_root": str(root)})


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    video_id = doc["videoID"]
    if not isinstance(video_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", video_id):
        raise ValueError(f"Invalid Video-MME videoID: {video_id!r}")
    override = os.environ.get("VIDEOMME_VIDEO_DIR")
    root = _local_path(override if override is not None else doc["media_root"])
    candidates = [
        root / directory / f"{video_id}{suffix}"
        for directory in ("data", "video", "videomme/data", "")
        for suffix in (".mp4", ".MP4", ".mkv")
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size:
            return [str(path)]
    raise FileNotFoundError(
        f"Video-MME video {video_id!r} not found; searched: "
        + ", ".join(str(path) for path in candidates)
        + ". Prepare local media or set VIDEOMME_VIDEO_DIR; media is never downloaded."
    )


def doc_to_text(doc, lmms_eval_specific_kwargs=None):
    # Options already carry the official A./B./C./D. labels. Ignore prompt overrides.
    return PROMPT + "\n" + doc["question"] + "\n" + "\n".join(doc["options"]) + "\nThe best answer is:"


def doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    return [{"role": "user", "content": [
        {"type": "video", "url": doc_to_visual(doc)[0]},
        {"type": "text", "text": doc_to_text(doc)},
    ]}]


def _normalized(text):
    return " ".join(text.split()).casefold().rstrip(".!。")


def _labelled_answer(text, choices):
    text = re.sub(r"^(?:option|choice|answer)\s+(?=[A-Z](?:[.!。]?$))", "", text, flags=re.IGNORECASE)
    bare = re.fullmatch(_LABEL + r"[.!。]?", text, re.IGNORECASE)
    if bare:
        return next(label.upper() for label in bare.groups() if label)
    match = re.match(
        r"^(?:\(([A-Z])\)[.)。:]?|\[([A-Z])\][.)。:]?|([A-Z])[.)。:]|([A-Z])(?=\s+\())\s+(.+)$",
        text, re.IGNORECASE,
    )
    if not match:
        return ""
    label = next(value.upper() for value in match.groups()[:4] if value)
    tail = match.group(5).strip()
    # A truncated option echo must identify its own option uniquely. Otherwise
    # a punctuation-delimited explanation is an explicit labelled answer.
    normalized = _normalized(tail)
    exact = [key for key, body in choices.items() if normalized == _normalized(body)]
    if exact:
        return label if label in exact else ""
    prefixes = [key for key, body in choices.items() if _normalized(body).startswith(normalized)]
    if prefixes:
        return label if len(normalized) >= 12 and prefixes == [label] else ""
    # Exact/prefix option echoes take precedence; prose articles A/a and the
    # pronoun I must not be mistaken for a second answer letter.
    # Explicit option references outrank the English article A. Copular and
    # alternative constructions ("A is", "A or") refer to a choice, not a noun.
    references = list(re.finditer(
        r"\b(?i:option|choice)\s*\(?([A-D])\)?|\(([A-D])\)|\b([A-D])\b", tail,
    ))
    choice_tail = tail
    for reference in reversed(references):
        other = next(value for value in reference.groups() if value)
        suffix = tail[reference.end():]
        article = reference.group(3) == "A" and re.match(
            r"\s+(?!(?:is|was|are|were|be|or|and|versus|vs)\b)[a-z]", suffix,
        )
        negated = re.match(r"\.?\s+is\s+(?:not\b|wrong\b|incorrect\b|false\b|invalid\b)", suffix, re.IGNORECASE) or re.search(
            r"\bnot\s+$", tail[:reference.start()], re.IGNORECASE,
        )
        if other != label and not article and not negated:
            return ""
        if article or negated:
            # Keep the leading-choice-list check without treating a negated
            # parenthesized choice as an alternative answer.
            choice_tail = choice_tail[:reference.start()] + "the alternative" + choice_tail[reference.end():]
    if _CHOICE_LIST.match(choice_tail) or re.search(r"/\s*[A-D][.)]?\b", tail):
        return ""
    return label


def parse_answer(response, options=()):
    """Prefer final explicit answers, with no prose-letter search or judge.

    Unclosed reasoning, ambiguous choices and invalid letters remain invalid.
    Labelled explanations and unique option echoes are accepted deterministically.
    """
    if not isinstance(response, str) or not response.strip():
        return ""
    choices = {
        letter: re.sub(rf"^\s*(?:{letter}[.)]|\({letter}\))\s*", "", option, flags=re.IGNORECASE)
        for letter, option in zip(LETTERS, options)
    }
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE).strip()
    if re.search(r"</?think\b", text, re.IGNORECASE):
        return ""
    tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        text = tagged[-1]
    if re.search(r"</?answer\b", text, re.IGNORECASE):
        return ""
    fenced = re.fullmatch(r"```(?:text)?\s*\n?(.*?)\n?```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1)
    text = re.sub(r"\\boxed\{\s*(?:\\text\{\s*([A-Za-z])[.!]?\s*\}|([A-Za-z])[.!]?)\s*\}",
                  lambda match: match.group(1) or match.group(2), text)
    text = re.sub(r"[*`$]", "", text).strip()
    if not text:
        return ""
    bare = re.fullmatch(_LABEL + r"[.!。]?", text.splitlines()[-1].strip(), re.IGNORECASE)
    if bare:
        label = next(label.upper() for label in bare.groups() if label)
        return label if label in LETTERS else ""
    markers = list(_ANSWER_MARKER.finditer(text))
    indices = sorted(range(len(markers)), key=lambda i: (bool(re.search(r"\bfinal\b", markers[i].group(), re.IGNORECASE)), i), reverse=True)
    for index in indices:
        marker = markers[index]
        stop = markers[index + 1].start() if index + 1 < len(markers) else len(text)
        for tail in (text[marker.end():stop], text[marker.end():]):
            tail = tail.strip()
            label = _labelled_answer(tail, choices)
            if not label:
                explanation = re.match(
                    r"^([A-D])\s+(?:because|since|as|for|is|was|are|shows|depicts|matches|corresponds)\b(.*)",
                    tail,
                )
                if explanation and not re.search(r"\b[A-D]\b", explanation.group(2)):
                    label = explanation.group(1)
            if label:
                return label if label in LETTERS else ""
    normalized = _normalized(text)
    matches = [label for label, body in choices.items() if normalized in {
        _normalized(value) for value in (body, f"{label}. {body}", f"{label}) {body}", f"({label}) {body}")
    }]
    if matches:
        return matches[0] if len(matches) == 1 else ""
    label = _labelled_answer(text, choices)
    return label if label in LETTERS and label else ""


def process_results(doc, results):
    if doc["duration"] not in DURATIONS:
        raise ValueError(f"Invalid Video-MME duration: {doc['duration']!r}")
    prediction = parse_answer(results[0] if results else None, doc["options"])
    gold = doc["answer"].strip().upper()
    if gold not in LETTERS or len(gold) != 1:
        raise ValueError(f"Invalid Video-MME ground truth: {doc['answer']!r}")
    record = {
        **{field: doc[field] for field in DIMENSIONS},
        "question_id": doc["question_id"], "videoID": doc["videoID"],
        "pred_answer": prediction, "answer": gold,
        "score": int(prediction == gold), "invalid": int(not prediction),
    }
    return {"accuracy": record, doc["duration"]: record,
            "invalid_response_rate": {"score": record["invalid"], "videoID": record["videoID"]}}


def _percentage(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else 0.0


def compute_breakdowns(results):
    """Aggregate exact four-field tuples, then project onto each named dimension."""
    groups = defaultdict(lambda: [0, 0])
    for row in results:
        counts = groups[tuple(row[field] for field in DIMENSIONS)]
        counts[0] += row["score"]
        counts[1] += 1
    breakdowns = {}
    for index, (field, labels) in enumerate(zip(DIMENSIONS, (DURATIONS, DOMAINS, SUB_CATEGORIES, TASK_TYPES))):
        counts = {label: [0, 0] for label in labels}
        for group, (correct, total) in groups.items():
            bucket = counts.setdefault(group[index], [0, 0])
            bucket[0] += correct
            bucket[1] += total
        breakdowns[field] = {
            label: {"correct": correct, "total": total, "accuracy": _percentage(correct, total)}
            for label, (correct, total) in counts.items()
        }
    return breakdowns


def aggregate_accuracy(results):
    for field, groups in compute_breakdowns(results).items():
        for label, stats in groups.items():
            eval_logger.info(
                f"{TASK_NAME} {field}={label}: {stats['accuracy']:.2f}% "
                f"({stats['correct']}/{stats['total']})"
            )
    score = _percentage(sum(row["score"] for row in results), len(results))
    eval_logger.info(f"{TASK_NAME} accuracy: {score:.4f}% ({len(results)} questions)")
    return score


def _duration_accuracy(results, duration):
    rows = [row for row in results if row["duration"] == duration]
    return _percentage(sum(row["score"] for row in rows), len(rows))


def aggregate_short(results):
    return _duration_accuracy(results, "short")


def aggregate_medium(results):
    return _duration_accuracy(results, "medium")


def aggregate_long(results):
    return _duration_accuracy(results, "long")


def aggregate_invalid_rate(results):
    return _percentage(sum(item["score"] if isinstance(item, dict) else item for item in results), len(results))
