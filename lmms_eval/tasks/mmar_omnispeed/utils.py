"""Bowen MMAR data with an independently owned letter-answer protocol."""

from pathlib import Path
from string import ascii_uppercase

import pyarrow.parquet as pq

from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from loguru import logger as eval_logger

DEFAULT_PRE_PROMPT = ""
DEFAULT_POST_PROMPT = "The best answer is:"


def _letter_doc_to_text(doc: Dict[str, Any], lmms_eval_specific_kwargs: Optional[Dict[str, Any]] = None) -> str:
    """
    Build the prompt for MMAR audio reasoning.

    Args:
        doc: Single dataset example with 'question' and 'choices'.
        lmms_eval_specific_kwargs: Model-specific prompt configuration.

    Returns:
        Formatted prompt string.
    """
    pre_prompt = DEFAULT_PRE_PROMPT
    post_prompt = DEFAULT_POST_PROMPT
    if lmms_eval_specific_kwargs:
        pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", pre_prompt)
        post_prompt = lmms_eval_specific_kwargs.get("post_prompt", post_prompt)

    # Build the instruction
    labels = get_multi_choice_info(doc["choices"])[1]
    option_range = " or ".join(labels) if len(labels) <= 2 else ", ".join(labels[:-1]) + ", or " + labels[-1]
    instruction = (
        "Listen to the audio and answer the following multiple-choice question. "
        f"Respond with only the letter ({option_range}) of the correct option.\n"
    )

    # Get question and choices
    question = doc["question"]
    choices = doc["choices"]  # Already formatted as ["A. choice1", "B. choice2", ...]

    # Build prompt
    prompt_parts = [
        pre_prompt,
        instruction,
        question,
        "\n",
        "\n".join(choices),
        "\n",
        post_prompt,
    ]
    return "".join(prompt_parts).strip()


def _letter_doc_to_target(doc: Dict[str, Any]) -> str:
    """
    Extract the ground truth answer letter.

    Args:
        doc: Single dataset example.

    Returns:
        Answer letter (A, B, C, or D).
    """
    return str(doc["answer"]).strip().upper()


def get_multi_choice_info(choices: List[str]) -> Tuple[Dict[str, str], List[str]]:
    """
    Extract choice letters and build index2ans mapping from formatted choices.

    Args:
        choices: List of choices formatted as ["A. option1", "B. option2", ...]

    Returns:
        Tuple of (index2ans dict, all_choices list)
    """
    index2ans = {}
    all_choices = []
    for choice in choices:
        # Extract letter and content from "A. option" format
        if len(choice) >= 2 and choice[1] in [".", ")", ":"]:
            letter = choice[0].upper()
            content = choice[2:].strip()
        else:
            # Fallback: use first character as letter
            letter = choice[0].upper() if choice else "A"
            content = choice
        index2ans[letter] = content
        all_choices.append(letter)
    return index2ans, all_choices


def parse_multi_choice_response(response: str, all_choices: List[str], index2ans: Dict[str, str]) -> str:
    """
    Parse the prediction from the generated response.
    Return the predicted index e.g., A, B, C, D.

    Adapted from MMMU evaluation utils:
    https://github.com/MMMU-Benchmark/MMMU/blob/main/eval/eval_utils.py

    Args:
        response: Raw model output string.
        all_choices: Valid choice labels, e.g., ["A", "B", "C", "D"].
        index2ans: Mapping from choice letter to answer content.

    Returns:
        Parsed answer letter (uppercased), or an empty string if no valid
        answer can be found.
    """
    response = response or ""

    # Strip common punctuation from ends
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # add space to avoid partial match

    index_ans = True
    ans_with_brack = False
    candidates = []

    # Pattern 1: Check for (A), (B), (C), (D)
    for choice in all_choices:
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    # Pattern 2: Check for "A ", "B ", etc.
    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice} " in response:
                candidates.append(choice)

    # Pattern 3: Check for "A.", "B.", etc.
    if len(candidates) == 0:
        for choice in all_choices:
            if f"{choice}." in response:
                candidates.append(choice)

    # Pattern 4: If response is long, check if answer content appears
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # it's content answer

    # Determine final answer
    if len(candidates) == 0:
        # No match found: keep the prediction invalid instead of guessing
        pred_index = ""
    elif len(candidates) > 1:
        # Multiple candidates: take the LAST occurrence
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    index = response.rfind(f"({can})")
                    start_indexes.append(index)
            else:
                for can in candidates:
                    index = response.rfind(f" {can} ")
                    start_indexes.append(index)
        else:
            for can in candidates:
                index = response.lower().rfind(index2ans[can].lower())
                start_indexes.append(index)
        pred_index = candidates[np.argmax(start_indexes)]
    else:
        # Single candidate
        pred_index = candidates[0]

    return pred_index


def _letter_process_results(doc: Dict[str, Any], results: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Process model results and compare with ground truth.

    Args:
        doc: Single dataset example.
        results: List containing the model's response.

    Returns:
        Dict with metric results including score and metadata.
    """
    pred = results[0] if results else ""

    # Get choices and build index2ans mapping
    choices = doc.get("choices", ["A. ", "B. ", "C. ", "D. "])
    index2ans, all_choices = get_multi_choice_info(choices)

    # Parse model response using MMMU-style parsing
    parsed_answer = parse_multi_choice_response(pred, all_choices, index2ans)
    gt_answer = _letter_doc_to_target(doc)

    # Calculate score
    score = 1.0 if parsed_answer and parsed_answer == gt_answer else 0.0

    return {
        "mmar_accuracy": {
            "id": doc.get("id", ""),
            "category": doc.get("category", ""),
            "subcategory": doc.get("subcategory", ""),
            "modality": doc.get("modality", ""),
            "prediction": parsed_answer,
            "ground_truth": gt_answer,
            "raw_response": pred[:200] if pred else "",  # Truncate for logging
            "score": score,
        }
    }


def mmar_omnispeed_aggregate_results(results: List[Dict[str, Any]]) -> float:
    """
    Aggregate results and compute overall accuracy.

    Also logs per-category and per-modality breakdowns.

    Args:
        results: List of result dicts from process_results.

    Returns:
        Overall accuracy as a percentage (0-100).
    """
    if not results:
        eval_logger.warning("No results to aggregate")
        return 0.0

    # Aggregate by category
    category_scores = defaultdict(list)
    modality_scores = defaultdict(list)
    total_score = 0.0

    for result in results:
        score = float(result.get("score", 0.0))
        category = result.get("category", "Unknown")
        modality = result.get("modality", "Unknown")

        category_scores[category].append(score)
        modality_scores[modality].append(score)
        total_score += score

    # Calculate overall accuracy
    overall_accuracy = (total_score / len(results)) * 100.0

    # Log category breakdown
    eval_logger.info("=" * 50)
    eval_logger.info("MMAR Results by Category:")
    for category in sorted(category_scores.keys()):
        scores = category_scores[category]
        cat_accuracy = (sum(scores) / len(scores)) * 100.0
        eval_logger.info(f"  {category}: {cat_accuracy:.2f}% ({len(scores)} samples)")

    # Log modality breakdown
    eval_logger.info("-" * 50)
    eval_logger.info("MMAR Results by Modality:")
    for modality in sorted(modality_scores.keys()):
        scores = modality_scores[modality]
        mod_accuracy = (sum(scores) / len(scores)) * 100.0
        eval_logger.info(f"  {modality}: {mod_accuracy:.2f}% ({len(scores)} samples)")

    eval_logger.info("=" * 50)
    eval_logger.info(f"MMAR Overall Accuracy: {overall_accuracy:.2f}% ({len(results)} samples)")
    eval_logger.info("=" * 50)

    return overall_accuracy


def _dataset_dir(dataset_kwargs):
    """Use the same resolved data directory as the task's JSONL loader."""
    return Path(dataset_kwargs["data_dir"]).expanduser()


def _legacy_doc(doc):
    """Adapt fields without changing choice order, padding or answer text."""
    sample_id = doc.get("id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("MMAR OmniSpeed sample must have a non-empty string id")
    choices = doc.get("multi_choice")
    if not isinstance(choices, list) or not 2 <= len(choices) <= len(ascii_uppercase):
        raise ValueError(f"MMAR OmniSpeed sample {sample_id}: expected 2-26 choices")
    if not all(isinstance(choice, str) for choice in choices):
        raise ValueError(f"MMAR OmniSpeed sample {sample_id}: choices must be strings")
    answer = doc.get("answer")
    if not isinstance(answer, str) or not answer.strip() or answer not in choices:
        raise ValueError(f"MMAR OmniSpeed sample {sample_id}: answer is absent from choices")
    if not isinstance(doc.get("question_text"), str) or not doc["question_text"].strip():
        raise ValueError(f"MMAR OmniSpeed sample {sample_id}: question_text is empty")
    category = doc.get("question_type")
    if not isinstance(category, str) or not category.strip():
        raise ValueError(f"MMAR OmniSpeed sample {sample_id}: question_type is empty")

    return {
        **doc,
        "question": doc["question_text"],
        "choices": [f"{ascii_uppercase[i]}. {choice}" for i, choice in enumerate(choices)],
        "answer": ascii_uppercase[choices.index(answer)],
        "category": category,
    }


def mmar_omnispeed_process_docs(dataset, *, dataset_kwargs):
    """Join only breakdown metadata; JSONL remains the question/answer source."""
    parquet_files = sorted((_dataset_dir(dataset_kwargs) / "data").glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"MMAR OmniSpeed metadata Parquet not found in {_dataset_dir(dataset_kwargs) / 'data'}")
    metadata = {}
    for path in parquet_files:
        for row in pq.read_table(path, columns=["id", "modality", "subcategory"]).to_pylist():
            sample_id = row.pop("id")
            if sample_id in metadata:
                raise ValueError(f"MMAR OmniSpeed duplicate Parquet id: {sample_id}")
            metadata[sample_id] = row

    seen = set()

    def enrich(doc):
        _legacy_doc(doc)
        sample_id = doc["id"]
        if sample_id in seen:
            raise ValueError(f"MMAR OmniSpeed duplicate JSONL id: {sample_id}")
        seen.add(sample_id)
        if sample_id not in metadata:
            raise ValueError(f"MMAR OmniSpeed sample {sample_id}: missing Parquet metadata")
        return metadata[sample_id]

    # The external metadata is read on every load, not cached with stale labels.
    return dataset.map(enrich, load_from_cache_file=False)


def mmar_omnispeed_doc_to_audio(doc, lmms_eval_specific_kwargs=None, *, dataset_kwargs):
    kwargs = lmms_eval_specific_kwargs or {}
    cache_dir = Path(kwargs.get("audio_cache_dir", _dataset_dir(dataset_kwargs) / "_audio_cache")).expanduser()
    source_path = doc.get("audio_path")
    if not isinstance(source_path, str) or not source_path.strip() or not Path(source_path).name:
        raise ValueError(f"MMAR OmniSpeed sample {doc.get('id')}: audio_path is empty")
    audio_path = cache_dir / Path(source_path).name
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise FileNotFoundError(f"MMAR OmniSpeed sample {doc.get('id')}: missing or empty audio {audio_path}")
    return [{"type": "audio", "url": str(audio_path)}]


def mmar_omnispeed_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    return _letter_doc_to_text(_legacy_doc(doc), lmms_eval_specific_kwargs)


def mmar_omnispeed_doc_to_target(doc):
    return _letter_doc_to_target(_legacy_doc(doc))


def mmar_omnispeed_process_results(doc, results):
    return _letter_process_results(_legacy_doc(doc), results)
