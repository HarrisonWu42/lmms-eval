"""AudioMCQ MMSU data with the self-contained OmniSpeed letter-scoring protocol."""

from collections import defaultdict
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from string import ascii_uppercase

import librosa
import pyarrow.parquet as pq

import numpy as np
import soundfile as sf
from loguru import logger as eval_logger

DEFAULT_AUDIO_CACHE_DIR = Path("/tmp/lmms_eval_audio_cache/mmsu_omnispeed")
DEFAULT_AUDIO_CACHE_SUBDIR = "_audio_cache"


def _audio_cache_dir(lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    configured_cache_dir = kwargs.get("audio_cache_dir")
    if configured_cache_dir:
        return Path(configured_cache_dir).expanduser()

    dataset_path = kwargs.get("dataset_path")
    if dataset_path:
        dataset_dir = Path(dataset_path).expanduser()
        if dataset_dir.is_absolute() or dataset_dir.exists():
            return dataset_dir / kwargs.get("audio_cache_subdir", DEFAULT_AUDIO_CACHE_SUBDIR)

    return DEFAULT_AUDIO_CACHE_DIR


def _audio_cache_file(audio, doc, lmms_eval_specific_kwargs=None):
    cache_dir = _audio_cache_dir(lmms_eval_specific_kwargs)
    filename = Path(audio.get("path") or f"{doc.get('id', 'sample')}.wav").name
    output_path = cache_dir / filename
    if output_path.suffix.lower() != ".wav":
        output_path = output_path.with_suffix(".wav")
    if not output_path.exists() or output_path.stat().st_size == 0:
        cache_dir.mkdir(parents=True, exist_ok=True)
        sf.write(output_path, np.asarray(audio["array"]), audio["sampling_rate"])
    return str(output_path)


def _letter_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    """Generate prompt for the audio model.

    Constructs a multiple-choice question prompt from the document.

    Args:
        doc: Document dictionary with question and choices.
        lmms_eval_specific_kwargs: Optional kwargs with pre/post prompts.

    Returns:
        Formatted prompt string.
    """
    if lmms_eval_specific_kwargs is None:
        lmms_eval_specific_kwargs = {}

    pre_prompt = lmms_eval_specific_kwargs.get("pre_prompt", "")
    post_prompt = lmms_eval_specific_kwargs.get("post_prompt", "")

    question = doc.get("question", "")
    choice_a = doc.get("choice_a", "")
    choice_b = doc.get("choice_b", "")
    choice_c = doc.get("choice_c", "")
    choice_d = doc.get("choice_d", "")

    prompt = f"""{pre_prompt}Listen to the audio and answer the following question.

Question: {question}

A. {choice_a}
B. {choice_b}
C. {choice_c}
D. {choice_d}

Answer with the letter (A, B, C, or D) only.{post_prompt}"""

    return prompt


def get_multi_choice_info(options):
    """Get index to answer mapping and all choices.

    Adapted from MMMU:
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/data_utils.py#L54

    Args:
        options: List of option strings.

    Returns:
        Tuple of (index2ans dict, all_choices list).
    """
    start_chr = "A"
    all_choices = []
    index2ans = {}
    for i, option in enumerate(options):
        index2ans[chr(ord(start_chr) + i)] = option
        all_choices.append(chr(ord(start_chr) + i))
    return index2ans, all_choices


def parse_multi_choice_response(response, all_choices, index2ans):
    """Parse the prediction from the generated response.

    Return the predicted index e.g., A, B, C, D.
    Adapted from MMMU:
    https://github.com/MMMU-Benchmark/MMMU/blob/51ce7f3e829c16bb44bc5445782686b4c3508794/eval/eval_utils.py#L10

    Args:
        response: Model response string.
        all_choices: List of valid choices (e.g., ['A', 'B', 'C', 'D']).
        index2ans: Dict mapping choice to answer text.

    Returns:
        Predicted choice letter, or an empty string if no valid answer can be
        found.
    """
    for char in [",", ".", "!", "?", ";", ":", "'"]:
        response = response.strip(char)
    response = " " + response + " "  # add space to avoid partial match

    index_ans = True
    ans_with_brack = False
    candidates = []
    for choice in all_choices:  # e.g., (A) (B) (C) (D)
        if f"({choice})" in response:
            candidates.append(choice)
            ans_with_brack = True

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A B C D
            if f"{choice} " in response:
                candidates.append(choice)

    if len(candidates) == 0:
        for choice in all_choices:  # e.g., A. B. C. D.
            if f"{choice}." in response:
                candidates.append(choice)

    # if all above doesn't get candidates, check if the content is larger than
    # 5 tokens and try to parse the example
    if len(candidates) == 0 and len(response.split()) > 5:
        for index, ans in index2ans.items():
            if ans.lower() in response.lower():
                candidates.append(index)
                index_ans = False  # it's content ans.

    if len(candidates) == 0:
        pred_index = ""
    elif len(candidates) > 1:
        start_indexes = []
        if index_ans:
            if ans_with_brack:
                for can in candidates:
                    index = response.rfind(f"({can})")
                    start_indexes.append(index)  # -1 will be ignored anyway
            else:
                for can in candidates:
                    index = response.rfind(f" {can} ")
                    start_indexes.append(index)
        else:
            for can in candidates:
                index = response.lower().rfind(index2ans[can].lower())
                start_indexes.append(index)
        # get the last one
        pred_index = candidates[np.argmax(start_indexes)]
    else:  # if only one candidate, use it.
        pred_index = candidates[0]

    return pred_index


def _letter_process_results(doc, results):
    """Process evaluation results for a single sample.

    Args:
        doc: Document dictionary with ground truth.
        results: List of model predictions.

    Returns:
        Dictionary with accuracy score and metadata.
    """
    response = results[0] if results else ""
    if response is None:
        response = ""

    # Build options list from document
    options = [
        doc.get("choice_a", ""),
        doc.get("choice_b", ""),
        doc.get("choice_c", ""),
        doc.get("choice_d", ""),
    ]

    # Get choice info using MMMU pattern
    index2ans, all_choices = get_multi_choice_info(options)

    # Parse response using MMMU pattern
    pred = parse_multi_choice_response(response, all_choices, index2ans)

    ground_truth = doc.get("answer", "A")
    score = 1.0 if pred and pred == ground_truth else 0.0

    return {
        "accuracy": {
            "score": score,
            "category": doc.get("category", "Unknown"),
            "sub_category": doc.get("sub_category", "Unknown"),
            "task_name": doc.get("task_name", "Unknown"),
        },
    }


def mmsu_omnispeed_aggregate_results(results):
    """Aggregate accuracy results across all samples.

    Computes overall accuracy and per-category breakdowns.

    Args:
        results: List of result dictionaries from process_results.

    Returns:
        Overall accuracy as a float (0-100).
    """
    if not results:
        return 0.0

    total_correct = 0
    total_count = len(results)

    # Category-wise tracking
    category_correct = defaultdict(int)
    category_total = defaultdict(int)

    # Sub-category tracking
    subcategory_correct = defaultdict(int)
    subcategory_total = defaultdict(int)

    # Task-wise tracking
    task_correct = defaultdict(int)
    task_total = defaultdict(int)

    for result in results:
        score = result.get("score", 0)
        category = result.get("category", "Unknown")
        sub_category = result.get("sub_category", "Unknown")
        task_name = result.get("task_name", "Unknown")

        total_correct += score

        category_correct[category] += score
        category_total[category] += 1

        subcategory_correct[sub_category] += score
        subcategory_total[sub_category] += 1

        task_correct[task_name] += score
        task_total[task_name] += 1

    overall_accuracy = (total_correct / total_count) * 100 if total_count > 0 else 0.0

    # Log detailed results
    eval_logger.info("=" * 60)
    eval_logger.info(f"MMSU Overall Accuracy: {overall_accuracy:.2f}%")
    eval_logger.info(f"Total samples: {total_count}")
    eval_logger.info("=" * 60)

    eval_logger.info("Category-wise Accuracy:")
    for cat in sorted(category_total.keys()):
        acc = (category_correct[cat] / category_total[cat]) * 100 if category_total[cat] > 0 else 0.0
        eval_logger.info(f"  {cat}: {acc:.2f}% ({int(category_correct[cat])}/{category_total[cat]})")

    eval_logger.info("-" * 60)
    eval_logger.info("Sub-category-wise Accuracy:")
    for subcat in sorted(subcategory_total.keys()):
        acc = (subcategory_correct[subcat] / subcategory_total[subcat]) * 100 if subcategory_total[subcat] > 0 else 0.0
        eval_logger.info(f"  {subcat}: {acc:.2f}% ({int(subcategory_correct[subcat])}/{subcategory_total[subcat]})")

    eval_logger.info("=" * 60)

    return overall_accuracy



def _dataset_dir(dataset_kwargs):
    """Use the same resolved data directory as the task's JSONL loader."""
    return Path(dataset_kwargs["data_dir"]).expanduser()


def _legacy_doc(doc):
    sample_id = doc.get("id")
    if not isinstance(sample_id, str) or not sample_id.strip():
        raise ValueError("MMSU OmniSpeed sample must have a non-empty string id")
    choices = doc.get("multi_choice")
    if not isinstance(choices, list) or not 2 <= len(choices) <= len(ascii_uppercase):
        raise ValueError(f"MMSU OmniSpeed sample {sample_id}: expected 2-26 choices")
    if not all(isinstance(choice, str) for choice in choices):
        raise ValueError(f"MMSU OmniSpeed sample {sample_id}: choices must be strings")
    answer = doc.get("answer")
    if not isinstance(answer, str) or not answer.strip() or answer not in choices:
        raise ValueError(f"MMSU OmniSpeed sample {sample_id}: answer is absent from choices")
    if not isinstance(doc.get("question_text"), str) or not doc["question_text"].strip():
        raise ValueError(f"MMSU OmniSpeed sample {sample_id}: question_text is empty")
    category = doc.get("question_type")
    if not isinstance(category, str) or not category.strip():
        raise ValueError(f"MMSU OmniSpeed sample {sample_id}: question_type is empty")

    # The three repeated-answer rows in this release use the first occurrence
    # in the original MMSU letter labels as well. Do not accept both letters.
    return {
        **doc,
        "question": doc["question_text"],
        **{f"choice_{ascii_uppercase[i].lower()}": choice for i, choice in enumerate(choices)},
        "answer": ascii_uppercase[choices.index(answer)],
        "category": category.capitalize(),
    }


def mmsu_omnispeed_process_docs(dataset, *, dataset_kwargs):
    """Preserve the legacy breakdowns without importing Parquet answer labels."""
    parquet_files = sorted((_dataset_dir(dataset_kwargs) / "data").glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"MMSU OmniSpeed metadata Parquet not found in {_dataset_dir(dataset_kwargs) / 'data'}")
    metadata = {}
    for path in parquet_files:
        for row in pq.read_table(path, columns=["id", "sub_category", "task_name"]).to_pylist():
            sample_id = row.pop("id")
            if sample_id in metadata:
                raise ValueError(f"MMSU OmniSpeed duplicate Parquet id: {sample_id}")
            metadata[sample_id] = row

    seen = set()

    def enrich(doc):
        _legacy_doc(doc)
        sample_id = doc["id"]
        if sample_id in seen:
            raise ValueError(f"MMSU OmniSpeed duplicate JSONL id: {sample_id}")
        seen.add(sample_id)
        if sample_id not in metadata:
            raise ValueError(f"MMSU OmniSpeed sample {sample_id}: missing Parquet metadata")
        return metadata[sample_id]

    return dataset.map(enrich, load_from_cache_file=False)


@lru_cache(maxsize=1)
def _parquet_audio_index(dataset_dir):
    """Locate embedded audio by id without loading all audio into memory."""
    index = {}
    for path in sorted((Path(dataset_dir) / "data").glob("*.parquet")):
        parquet = pq.ParquetFile(path)
        for group in range(parquet.num_row_groups):
            ids = parquet.read_row_group(group, columns=["id"]).column("id").to_pylist()
            for row, sample_id in enumerate(ids):
                index[sample_id] = (str(path), group, row)
    return index


@lru_cache(maxsize=1)
def _parquet_audio_group(path, group):
    # Reuse the current group so consecutive cache misses do not reread it.
    return pq.ParquetFile(path).read_row_group(group, columns=["audio"]).column("audio")


def mmsu_omnispeed_doc_to_audio(doc, lmms_eval_specific_kwargs=None, *, dataset_kwargs):
    kwargs = lmms_eval_specific_kwargs or {}
    cache_dir = Path(kwargs.get("audio_cache_dir", _dataset_dir(dataset_kwargs) / "_audio_cache")).expanduser()
    source_path = doc.get("audio_path")
    if not isinstance(source_path, str) or not source_path.strip() or not Path(source_path).name:
        raise ValueError(f"MMSU OmniSpeed sample {doc.get('id')}: audio_path is empty")
    audio_path = cache_dir / Path(source_path).name
    if audio_path.suffix.lower() != ".wav":
        audio_path = audio_path.with_suffix(".wav")
    audio = {"path": source_path}
    if not audio_path.exists() or audio_path.stat().st_size == 0:
        path, group, row = _parquet_audio_index(str(_dataset_dir(dataset_kwargs)))[doc["id"]]
        encoded = _parquet_audio_group(path, group)[row].as_py()
        # Match the original MMSU Audio(sampling_rate=16000) mono decoding.
        audio["array"], audio["sampling_rate"] = librosa.load(BytesIO(encoded["bytes"]), sr=16000)
    output_path = _audio_cache_file(audio, doc, {**kwargs, "audio_cache_dir": str(cache_dir)})
    return [{"type": "audio", "url": output_path}]


def mmsu_omnispeed_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    adapted = _legacy_doc(doc)
    choices = doc["multi_choice"]
    if len(choices) == 4:
        return _letter_doc_to_text(adapted, lmms_eval_specific_kwargs)

    kwargs = lmms_eval_specific_kwargs or {}
    letters = ascii_uppercase[:len(choices)]
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(letters, choices))
    letter_list = " or ".join(letters) if len(letters) == 2 else ", ".join(letters[:-1]) + f", or {letters[-1]}"
    return (
        f"{kwargs.get('pre_prompt', '')}Listen to the audio and answer the following question.\n\n"
        f"Question: {adapted['question']}\n\n{options}\n\n"
        f"Answer with the letter ({letter_list}) only.{kwargs.get('post_prompt', '')}"
    )


def mmsu_omnispeed_doc_to_target(doc):
    return _legacy_doc(doc)["answer"]


def mmsu_omnispeed_process_results(doc, results):
    adapted = _legacy_doc(doc)
    if len(doc["multi_choice"]) == 4:
        return _letter_process_results(adapted, results)

    response = results[0] if results else ""
    index2ans, all_choices = get_multi_choice_info(doc["multi_choice"])
    prediction = parse_multi_choice_response(response or "", all_choices, index2ans)
    return {
        "accuracy": {
            "score": float(bool(prediction) and prediction == adapted["answer"]),
            "category": adapted["category"],
            "sub_category": adapted.get("sub_category", "Unknown"),
            "task_name": adapted.get("task_name", "Unknown"),
        }
    }
