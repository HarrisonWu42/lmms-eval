"""OmniSpeed MMAU protocol: Parquet Mini, answer tags, bounded prefix/order scoring."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from loguru import logger as eval_logger
from lmms_eval.tasks._task_utils.file_utils import generate_submission_file

AUDIO_MCQ_SYSTEM_PROMPT = (
    "You are an audio understanding model that answers multiple choice "
    "questions based on audio content."
)
_ANSWER_TAG_RE = re.compile(r"<answer\b[^>]*>(.*?)</answer\s*>", re.IGNORECASE | re.DOTALL)
_WORD_TOKEN_RE = re.compile(r"\b\w+\b")
EXPECTED_ROW_COUNT = 1_000
REQUIRED_COLUMNS = {"answer", "audio_id", "choices", "id", "question"}


def _format_audio_mcq_prompt(question: Any, choices: Sequence[Any]) -> str:
    question_text = str(question).strip()
    option_list = "[" + ", ".join(repr(str(choice).strip()) for choice in choices) + "]"
    return (
        f"{question_text} Please choose the answer from the following options: "
        f"{option_list}. Output the final answer in <answer> </answer>."
    )

def _build_audio_mcq_messages(
    audio_items: Sequence[Mapping[str, Any]], prompt: str
) -> list[dict[str, Any]]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": AUDIO_MCQ_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                *[dict(item) for item in audio_items],
                {"type": "text", "text": prompt},
            ],
        },
    ]

def _extract_final_answer(raw_response: Any) -> str:
    text = "" if raw_response is None else str(raw_response)
    tagged = _ANSWER_TAG_RE.findall(text)
    return tagged[-1].strip() if tagged else text.strip()

def _official_string_match(
    answer: Any, prediction: Any, choices: Sequence[Any]
) -> bool:
    """Exact copy of the token-set rule in AudioMCQ ``evaluation.py``."""

    def tokenize(value: Any) -> set[str]:
        text = "" if value is None else str(value)
        return set(_WORD_TOKEN_RE.findall(text.lower()))

    prediction_tokens = tokenize(prediction)
    answer_tokens = tokenize(answer)
    if not prediction_tokens:
        return False

    incorrect_tokens: set[str] = set()
    for choice in choices:
        choice_tokens = tokenize(choice)
        if choice_tokens != answer_tokens:
            incorrect_tokens.update(choice_tokens - answer_tokens)

    return answer_tokens.issubset(prediction_tokens) and prediction_tokens.isdisjoint(
        incorrect_tokens
    )

def _dataset_root(lmms_eval_specific_kwargs=None) -> Path | None:
    kwargs = lmms_eval_specific_kwargs or {}
    configured = kwargs.get("dataset_path")
    if not configured:
        return None
    return Path(str(configured)).expanduser()

def _full_test_audio_path(doc, lmms_eval_specific_kwargs=None) -> Path:
    audio_id = str(doc.get("audio_id", "")).strip()
    if not audio_id:
        raise ValueError(f"MMAU sample {doc.get('id')} has no audio or audio_id")

    audio_path = Path(audio_id).expanduser()
    if audio_path.is_absolute():
        candidates = [audio_path]
    else:
        root = _dataset_root(lmms_eval_specific_kwargs)
        if root is None:
            raise ValueError(
                "Relative MMAU audio_id requires dataset_path in "
                "lmms_eval_specific_kwargs"
            )
        candidates = [root / audio_path, root / "test" / audio_path]

    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.resolve()
    checked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"MMAU audio for sample {doc.get('id')} was not found; checked: {checked}"
    )

def _choices(doc):
    choices = doc.get("choices", [])
    if isinstance(choices, str):
        choices = json.loads(choices)
    clean_choices = [str(choice).strip() for choice in choices if str(choice).strip()]
    if not clean_choices:
        raise ValueError(f"MMAU sample {doc.get('id')} has no non-empty choices")
    return clean_choices

def _answer_text(doc):
    return str(doc.get("answer", "")).strip()

def mmau_omnispeed_aggregate_results(results):
    if not results:
        return 0.0

    evaluable = [result for result in results if result.get("has_ground_truth", True)]
    if not evaluable:
        eval_logger.warning("MMAU-OmniSpeed has no ground-truth answers; accuracy is unavailable")
        return 0.0

    dimensions = (
        ("Task-wise", "task"),
        ("Difficulty-wise", "difficulty"),
        ("Sub-category-wise", "sub-category"),
    )
    for title, key in dimensions:
        grouped_scores = defaultdict(list)
        for result in evaluable:
            grouped_scores[result.get(key) or "Unknown"].append(
                float(result.get("score", 0.0))
            )
        eval_logger.info(f"MMAU-OmniSpeed {title} Accuracy:")
        for group in sorted(grouped_scores):
            scores = grouped_scores[group]
            eval_logger.info(
                f"  {group}: {sum(scores) * 100.0 / len(scores):.2f}% "
                f"over {len(scores)} samples"
            )

    total = sum(float(result.get("score", 0.0)) for result in evaluable)
    accuracy = total * 100.0 / len(evaluable)
    eval_logger.info(
        f"MMAU-OmniSpeed Total Accuracy: {accuracy:.5f}% over {len(evaluable)} samples"
    )
    return round(accuracy, 5)

def mmau_omnispeed_process_docs(dataset):
    """Validate the official JSON test-mini without changing its records."""

    if len(dataset) != EXPECTED_ROW_COUNT:
        raise ValueError(
            f"MMAU-OmniSpeed row count changed: {len(dataset)} != {EXPECTED_ROW_COUNT}"
        )

    missing = sorted(REQUIRED_COLUMNS - set(dataset.column_names))
    if missing:
        raise ValueError(f"MMAU-OmniSpeed JSON is missing columns: {missing}")
    return dataset

def _configured_path(
    key: str, lmms_eval_specific_kwargs: Mapping[str, Any] | None
) -> Path | None:
    value = (lmms_eval_specific_kwargs or {}).get(key)
    if not value:
        return None
    return Path(str(value)).expanduser()

def _audio_path(doc, lmms_eval_specific_kwargs=None) -> Path:
    audio_id = str(doc.get("audio_id", "")).strip()
    if not audio_id:
        raise ValueError(f"MMAU-OmniSpeed sample {doc.get('id')} has no audio_id")

    source = Path(audio_id).expanduser()
    candidates: list[Path] = []
    if source.is_absolute():
        candidates.append(source)
    else:
        audio_root = _configured_path("audio_root", lmms_eval_specific_kwargs)
        if audio_root is None:
            raise ValueError(
                "Relative MMAU-OmniSpeed test-mini audio_id requires audio_root in "
                "lmms_eval_specific_kwargs"
            )
        candidates.extend(
            [
                audio_root / source,
                audio_root / source.name,
                audio_root / "test-mini-audios" / source.name,
                audio_root / "_audio_cache" / source.name,
            ]
        )

    unique_candidates = list(
        dict.fromkeys(candidate.resolve() for candidate in candidates)
    )
    for candidate in unique_candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    checked = ", ".join(str(candidate) for candidate in unique_candidates)
    raise FileNotFoundError(
        f"MMAU-OmniSpeed audio for sample {doc.get('id')} was not found. "
        f"The JSON was loaded successfully, but inference requires the test-mini WAVs; "
        f"checked: {checked}"
    )


def mmau_omnispeed_doc_to_audio(doc, lmms_eval_specific_kwargs=None):
    path = (
        _audio_path(doc, lmms_eval_specific_kwargs)
        if str(doc.get("split", "")).strip() == "test-mini"
        else _full_test_audio_path(doc, lmms_eval_specific_kwargs)
    )
    return [{"type": "audio", "url": str(path)}]


def mmau_omnispeed_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return _format_audio_mcq_prompt(doc.get("question", ""), _choices(doc))


def mmau_omnispeed_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    return _build_audio_mcq_messages(
        mmau_omnispeed_doc_to_audio(doc, lmms_eval_specific_kwargs),
        mmau_omnispeed_doc_to_text(doc, lmms_eval_specific_kwargs),
    )


def mmau_omnispeed_doc_to_choice(doc):
    return _choices(doc)


def mmau_omnispeed_doc_to_target(doc):
    return _answer_text(doc)


def _words(text):
    return tuple(re.findall(r"\b\w+\b", text.lower()))

def prepare_prediction(raw_response, choices):
    """Remove formatting prefixes without assigning them option semantics."""

    raw_text = "" if raw_response is None else str(raw_response)
    extracted = _extract_final_answer(raw_text)
    output = extracted
    status = "unchanged"
    removed_prefix = ""
    sequences = [_words(choice) for choice in choices]
    output_words = _words(output)
    candidates = [
        sequence
        for sequence in sequences
        if sequence and output_words[:len(sequence)] == sequence
    ]

    # A leading ``A. `` may be either model formatting or real answer text.
    # Remove it only when the original text matches no choice and the stripped
    # body does. This also protects choices such as ``F. Scott Fitzgerald``.
    prefix = re.match(r"^\s*([A-Z])\.\s+(?=\S)", extracted, re.I)
    if not candidates and prefix:
        stripped = extracted[prefix.end():]
        stripped_words = _words(stripped)
        stripped_candidates = [
            sequence
            for sequence in sequences
            if sequence and stripped_words[:len(sequence)] == sequence
        ]
        if stripped_candidates:
            removed_prefix = prefix[1].upper()
            output = stripped
            output_words = stripped_words
            candidates = stripped_candidates
            status = "prefix_removed"

    selected = max(candidates, key=len, default=None)
    order_sensitive = any(
        left != right and set(left) == set(right)
        for index, left in enumerate(sequences)
        for right in sequences[index + 1:]
    )
    return {
        "raw_model_output": raw_text,
        "model_output": output,
        "normalization": status,
        "removed_prefix": removed_prefix,
        "selected_tokens": selected,
        "order_sensitive": order_sensitive,
        "normalization_input": extracted,
        "extracted_answer": extracted,
    }

def evaluate_mmau_omnispeed_prediction(answer, prediction, choices):
    """Return raw, normalized, and narrowly order-corrected scores."""

    clean_choices = [str(choice).strip() for choice in choices]
    ground_truth = "" if answer is None else str(answer).strip()
    has_ground_truth = bool(ground_truth)
    details = prepare_prediction(prediction, clean_choices)

    raw_match = False
    submission_match = False
    corrected_match = False
    if has_ground_truth:
        raw_match = _official_string_match(
            ground_truth, details["raw_model_output"], clean_choices
        )
        submission_match = _official_string_match(
            ground_truth, details["model_output"], clean_choices
        )
        corrected_match = submission_match
        if details["order_sensitive"]:
            corrected_match = (
                corrected_match
                and details["selected_tokens"] == _words(ground_truth)
            )

    return {
        **details,
        "score": float(corrected_match),
        "official_raw_score": float(raw_match),
        "submission_score": float(submission_match),
        "match_method": (
            "bounded_prefix_and_order"
            if has_ground_truth
            else "ground_truth_unavailable"
        ),
        "has_ground_truth": has_ground_truth,
        "prediction_text": details["model_output"],
        "ground_truth_text": ground_truth,
        # Keep the historical sample-log field bounded as the original adapter does.
        "raw_response": details["raw_model_output"][:500],
    }

def _with_score(payload, score_field):
    result = dict(payload)
    result["score"] = float(payload[score_field])
    return result

def mmau_omnispeed_process_results(doc, results):
    raw_response = results[0] if results else ""
    choices = _choices(doc)
    payload = evaluate_mmau_omnispeed_prediction(
        _answer_text(doc), raw_response, choices
    )
    payload.update(
        {
            "id": str(doc.get("id", "")),
            "task": str(doc.get("task", "")),
            "difficulty": str(doc.get("difficulty", "")),
            "sub-category": str(doc.get("sub-category", "")),
        }
    )

    submission = dict(doc)
    submission["model_output"] = payload["model_output"]
    submission["model_prediction"] = payload["model_output"]
    return {
        "mmau_omnispeed_accuracy": payload,
        "mmau_omnispeed_official_raw_accuracy": _with_score(
            payload, "official_raw_score"
        ),
        "mmau_omnispeed_submission_accuracy": _with_score(
            payload, "submission_score"
        ),
        "mmau_omnispeed_submission": submission,
    }

def mmau_omnispeed_aggregate_submission(results, args):
    is_test_mini = bool(results) and all(
        str(result.get("split", "")).strip() == "test-mini"
        for result in results
    )
    filename = (
        "mmau_omnispeed_test_mini_results.json"
        if is_test_mini
        else "mmau_omnispeed_submission.json"
    )
    path = generate_submission_file(filename, args)
    keys_to_keep = [
        "id",
        "audio_id",
        "question",
        "choices",
        "answer",
        "model_output",
        "model_prediction",
        "dataset",
        "task",
        "split",
        "category",
        "sub-category",
        "difficulty",
    ]
    filtered_results = [
        {key: result[key] for key in keys_to_keep if key in result}
        for result in results
    ]
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(filtered_results, handle, ensure_ascii=False, indent=2)
    eval_logger.info(f"MMAU-OmniSpeed submission saved to {path}")
