"""Offline AV-SpeakerBench with the Figure 7 prompt and no answer fallback."""

import ast
import os
import re
from pathlib import Path

from loguru import logger as eval_logger

TASK_NAME = "Omnispeed-AV-SpeakerBench"
CATEGORY_METRICS = {
    "Speaker-centric": "Speaker_centric",
    "Visual-centric": "Visual_centric",
    "Audio-centric": "Audio_centric",
}
TASK_METRICS = {name: name.replace(" ", "_") for name in (
    "Speaker Detection", "Speaker Recognition", "Speaker Counting",
    "Attribute Recognition", "Activity Recognition", "Visual Counting",
    "Speech Recognition", "Speech Duration", "Speech Pitch", "Speech Rate",
    "Speech Intensity", "Speech Counting",
)}
_ANSWER_MARKER = re.compile(
    r"\b(?:(?:the\s+)?(?:(?:final|best|correct)\s+)?(?:answer|option|choice)"
    r"\s*(?:is\s*:?[ \t]*(?:(?:option|choice)\s+)?|[:：=]\s*)|I\s+(?:choose|select|pick)\s*:?[ \t]*)",
    re.IGNORECASE,
)
_BARE_OPTION = re.compile(r"(?:([A-D])|\(([A-D])\)|\[([A-D])\])[.!。]?", re.IGNORECASE)

__all__ = [
    "TASK_NAME", "CATEGORY_METRICS", "TASK_METRICS", "process_docs", "parse_choices",
    "doc_to_audiovisual", "doc_to_visual", "doc_to_audio", "doc_to_messages_av",
    "doc_to_messages_audio", "doc_to_messages_visual", "doc_to_text_av",
    "doc_to_text_audio", "doc_to_text_visual", "doc_to_target", "parse_answer",
    "process_results", "aggregate_accuracy", "aggregate_invalid_rate",
    "aggregate_speaker_centric", "aggregate_visual_centric", "aggregate_audio_centric",
    *["aggregate_" + key.lower() for key in TASK_METRICS.values()],
]


def process_docs(dataset, dataset_kwargs=None):
    """Attach the local root without dropping or reordering CSV questions."""
    root = os.path.expandvars(str((dataset_kwargs or {}).get("data_dir", "${OMNISPEED_DATA_ROOT}/AV-SpeakerBench")))
    if not root.strip() or "${" in root:
        raise ValueError("Set OMNISPEED_DATA_ROOT or dataset_kwargs.data_dir for AV-SpeakerBench")
    root = str(Path(root).expanduser().resolve())
    return dataset.map(lambda doc: {"media_root": root})


def _media_path(doc, field):
    root = os.environ.get("AV_SPEAKERBENCH_DATA_DIR") or doc["media_root"]
    root = os.path.expandvars(str(root))
    if not root.strip() or "${" in root:
        raise ValueError("Unresolved AV-SpeakerBench media root")
    path = (Path(root).expanduser() / doc[field]).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty AV-SpeakerBench {field}: {path}")
    return str(path)


def doc_to_audiovisual(doc, lmms_eval_specific_kwargs=None):
    return [_media_path(doc, "audio_visual_path")]


def doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    return [_media_path(doc, "visual_path")]


def doc_to_audio(doc, lmms_eval_specific_kwargs=None):
    path = _media_path(doc, "audio_path")
    import librosa
    import numpy as np

    audio, sampling_rate = librosa.load(path, sr=None, mono=True)
    return [{"array": audio.astype(np.float32), "sampling_rate": sampling_rate}]


def parse_choices(choices):
    """Accept the release's Python list literal, validating A through D order."""
    if isinstance(choices, str):
        try:
            choices = ast.literal_eval(choices)
        except (ValueError, SyntaxError) as exc:
            raise ValueError("AV-SpeakerBench choices must be a four-option list") from exc
    if not isinstance(choices, (list, tuple)) or len(choices) != 4:
        raise ValueError("AV-SpeakerBench requires four choices A through D")
    normalized, mapping = [], {}
    for letter, choice in zip("ABCD", choices):
        match = re.fullmatch(rf"{letter}\.\s*(.+)", choice.strip(), re.DOTALL) if isinstance(choice, str) else None
        if match is None or not match.group(1).strip():
            raise ValueError(f"Invalid AV-SpeakerBench option {letter}: {choice!r}")
        mapping[letter] = match.group(1).strip()
        normalized.append(f"{letter}. {mapping[letter]}")
    return normalized, mapping


def _prompt(doc, modality):
    choices, _ = parse_choices(doc["choices"])
    choices_str = "\n".join(choices)
    return (
        f"Select the best answer to the following multiple-choice question based on the {modality}. "
        "Respond with only the letter (A, B, C, or D) of the correct option.\n"
        f"{doc['question']}\n{choices_str}\nThe best answer is:"
    )


def doc_to_text_av(doc, lmms_eval_specific_kwargs=None):
    return _prompt(doc, "video")


def doc_to_text_audio(doc, lmms_eval_specific_kwargs=None):
    return _prompt(doc, "audio clip")


def doc_to_text_visual(doc, lmms_eval_specific_kwargs=None):
    return _prompt(doc, "silent visual clip")


def _messages(path, media_type, prompt):
    return [{"role": "user", "content": [
        {"type": media_type, "url": path}, {"type": "text", "text": prompt},
    ]}]


def doc_to_messages_av(doc, lmms_eval_specific_kwargs=None):
    return _messages(_media_path(doc, "audio_visual_path"), "video", doc_to_text_av(doc))


def doc_to_messages_audio(doc, lmms_eval_specific_kwargs=None):
    return _messages(_media_path(doc, "audio_path"), "audio", doc_to_text_audio(doc))


def doc_to_messages_visual(doc, lmms_eval_specific_kwargs=None):
    return _messages(_media_path(doc, "visual_path"), "video", doc_to_text_visual(doc))


def doc_to_target(doc):
    answer = str(doc["answer"]).strip().upper()
    if answer not in "ABCD" or len(answer) != 1:
        raise ValueError(f"Invalid AV-SpeakerBench gold answer: {answer!r}")
    return answer


def _clean(text):
    text = re.sub(r"\\boxed\{\s*\\text\{\s*([A-Da-d])\s*\}\s*\}", r"\1", text)
    text = re.sub(r"\\boxed\{\s*([A-Da-d])\s*\}", r"\1", text)
    return re.sub(r"[*`$]", "", text).strip()


def _bare_option(text):
    match = _BARE_OPTION.fullmatch(text.strip())
    return next(group.upper() for group in match.groups() if group) if match else ""


def _normalize(text):
    return " ".join(text.casefold().split()).rstrip(".。!")


def _exact_option(text, choices_map):
    normalized = _normalize(text)
    matches = [letter for letter, body in choices_map.items()
               if normalized in tuple(_normalize(candidate) for candidate in (
                   body, f"{letter}. {body}", f"({letter}) {body}",
                   f"[{letter}] {body}", f"{letter}) {body}", f"{letter}: {body}",
               ))]
    return matches[0] if len(matches) == 1 else ""


def parse_answer(response, choices_map):
    """Parse explicit final answers only; never guess A from empty text or prose."""
    if not isinstance(response, str) or not response.strip():
        return ""
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"<\s*/?\s*think\b", text, re.IGNORECASE):
        return ""
    tagged = re.findall(r"<answer>(.*?)</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        text = tagged[-1]
    if re.search(r"<\s*/?\s*answer\b", text, re.IGNORECASE):
        return ""
    text = _clean(text)
    if not text:
        return ""
    bare = _bare_option(text) or _bare_option(text.splitlines()[-1])
    if bare:
        return bare if bare in choices_map else ""
    markers = list(_ANSWER_MARKER.finditer(text))
    if markers:
        payload = text[markers[-1].end():].strip()
        answer = _bare_option(payload) or _exact_option(payload, choices_map)
        if answer:
            return answer if answer in choices_map else ""
        # Permit an explicit answer sentence followed by prose, but no competing
        # option labels, leading alternatives, or a different option's body.
        match = re.match(r"([A-D])[.!:]\s+(.+)$", payload, re.DOTALL)
        if match:
            letter, explanation = match.groups()
            other = _exact_option(explanation, choices_map)
            if other and other != letter:
                return ""
            competing = re.sub(r"(?<!\w)A(?=\s+(?!(?:or|and)\b)[a-z])", "", explanation)
            if re.search(r"\b(?:option|choice)\s+A\b", explanation, re.IGNORECASE):
                return ""
            if not re.search(r"\b[A-D]\b|/", competing) and not re.match(r"\s*(?:or|and)\b", explanation, re.IGNORECASE):
                return letter if letter in choices_map else ""
        return ""
    return _exact_option(text, choices_map)


def process_results(doc, results):
    _, choices = parse_choices(doc["choices"])
    prediction = parse_answer(results[0] if results else None, choices)
    task = doc.get("task_id") or doc.get("sub_category")
    if task == "Activity Recogntion":
        task = "Activity Recognition"
    gold = doc_to_target(doc)
    record = {
        "question_id": doc.get("question_id"), "category": doc.get("category"),
        "audio_visual_path": doc.get("audio_visual_path"),
        "audio_path": doc.get("audio_path"), "visual_path": doc.get("visual_path"),
        "task_id": task, "prediction": prediction, "answer": gold,
        "score": int(prediction == gold), "invalid": int(not prediction),
    }
    metrics = {"accuracy": record, "invalid_response_rate": {"score": record["invalid"], **{key: record[key] for key in ("audio_visual_path", "audio_path", "visual_path") if record[key]}}}
    for key in (CATEGORY_METRICS.get(record["category"]), TASK_METRICS.get(task)):
        if key:
            metrics[key] = record
    return metrics


def _accuracy(rows):
    return 100.0 * sum(row["score"] for row in rows) / len(rows) if rows else 0.0


def _group_accuracy(results, field, value):
    return _accuracy([row for row in results if row[field] == value])


def aggregate_accuracy(results):
    for field, groups in (("category", CATEGORY_METRICS), ("task_id", TASK_METRICS)):
        for group in groups:
            rows = [row for row in results if row[field] == group]
            eval_logger.info("{} {}={}: {:.2f}% ({})", TASK_NAME, field, group, _accuracy(rows), len(rows))
    return _accuracy(results)


def aggregate_invalid_rate(results):
    return 100.0 * sum(item["score"] if isinstance(item, dict) else item for item in results) / len(results) if results else 0.0


def aggregate_speaker_centric(results):
    return _group_accuracy(results, "category", "Speaker-centric")


def aggregate_visual_centric(results):
    return _group_accuracy(results, "category", "Visual-centric")


def aggregate_audio_centric(results):
    return _group_accuracy(results, "category", "Audio-centric")


def aggregate_speaker_detection(results):
    return _group_accuracy(results, "task_id", "Speaker Detection")


def aggregate_speaker_recognition(results):
    return _group_accuracy(results, "task_id", "Speaker Recognition")


def aggregate_speaker_counting(results):
    return _group_accuracy(results, "task_id", "Speaker Counting")


def aggregate_attribute_recognition(results):
    return _group_accuracy(results, "task_id", "Attribute Recognition")


def aggregate_activity_recognition(results):
    return _group_accuracy(results, "task_id", "Activity Recognition")


def aggregate_visual_counting(results):
    return _group_accuracy(results, "task_id", "Visual Counting")


def aggregate_speech_recognition(results):
    return _group_accuracy(results, "task_id", "Speech Recognition")


def aggregate_speech_duration(results):
    return _group_accuracy(results, "task_id", "Speech Duration")


def aggregate_speech_pitch(results):
    return _group_accuracy(results, "task_id", "Speech Pitch")


def aggregate_speech_rate(results):
    return _group_accuracy(results, "task_id", "Speech Rate")


def aggregate_speech_intensity(results):
    return _group_accuracy(results, "task_id", "Speech Intensity")


def aggregate_speech_counting(results):
    return _group_accuracy(results, "task_id", "Speech Counting")
