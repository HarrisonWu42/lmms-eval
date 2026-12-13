"""WorldSense AV protocol adapted from VLMEvalKit, with deterministic scoring.

See README.md for provenance and deliberate differences from upstream.
All media is read in memory; this task never creates audio/frame sidecars.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from loguru import logger as eval_logger

__all__ = [
    "flatten_annotations", "worldsense_process_docs", "sample_frame_indices", "video_has_audio",
    "worldsense_doc_to_visual", "worldsense_doc_to_text", "worldsense_doc_to_messages",
    "parse_answer", "worldsense_process_results", "dimension_scores",
    "worldsense_aggregate_results", "aggregate_invalid_rate",
]

TASK_NAME = "Omnispeed-VLMEvalKit-WorldSense"
SYSTEM_PROMPT = (
    "Carefully watch this video and pay attention to every detail. "
    "Based on your observations, select the best option that accurately addresses the question."
)
DIMENSIONS = ("domain", "sub_category", "task_domain", "task_type", "audio_class")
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


def _options(doc):
    choices = doc["candidates"]
    if not isinstance(choices, list) or len(choices) not in (3, 4):
        raise ValueError("WorldSense requires three or four candidates")
    result = {}
    for label, choice in zip("ABCD", choices):
        if not isinstance(choice, str) or not choice.startswith(f"{label}. ") or not choice[3:].strip():
            raise ValueError(f"Invalid WorldSense candidate: {choice!r}")
        result[label] = choice[3:].strip()
    if doc["answer"] not in result:
        raise ValueError(f"Answer {doc['answer']!r} is not a candidate")
    return result


def flatten_annotations(data, media_root):
    """Preserve the official JSON insertion order and sequential question index."""
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected the original nonempty video-ID-keyed WorldSense JSON")
    root = str(Path(media_root).expanduser().resolve())
    rows = []
    for video_id, video in data.items():
        if not re.fullmatch(r"[\w-]+", video_id, flags=re.ASCII) or video["video_id"] != video_id:
            raise ValueError(f"Invalid or mismatched video ID: {video_id!r}")
        tasks = [key for key in video if re.fullmatch(r"task\d+", key)]
        if not tasks:
            raise ValueError(f"No questions for video {video_id}")
        for task_key in tasks:
            question = video[task_key]
            _options(question)
            if not isinstance(question["question"], str) or not question["question"].strip():
                raise ValueError(f"Empty question: {video_id}/{task_key}")
            audio_class = video["audio_class"]
            # The released data has one video (three questions) without audio labels.
            # Empty labels do not imply a missing audio track or justify dropping it.
            if not isinstance(audio_class, list) or not all(isinstance(x, str) and x for x in audio_class):
                raise ValueError(f"Invalid audio_class for {video_id}")
            rows.append({
                "index": len(rows), "question_id": f"{video_id}/{task_key}", "video": video_id,
                "video_path": f"videos/{video_id}.mp4", "media_root": root,
                "duration": video["duration"], "domain": video["domain"],
                "sub_category": video["sub_category"], "audio_class": list(audio_class),
                "task_domain": question["task_domain"], "task_type": question["task_type"],
                "question": question["question"], "candidates": list(question["candidates"]),
                "answer": question["answer"],
            })
    return rows


def worldsense_process_docs(dataset, dataset_kwargs=None):
    from datasets import Dataset

    kwargs = dataset_kwargs or {}
    root = os.path.expandvars(str(kwargs.get("data_dir", "")))
    if not root or "${" in root:
        raise ValueError("Set dataset_kwargs.data_dir to the WorldSense data directory")
    if len(dataset) != 1 or "text" not in dataset.column_names:
        raise ValueError("Load worldsense_qa.json with dataset_path=text and sample_by=document")
    data = json.loads(dataset[0]["text"])
    return Dataset.from_list(flatten_annotations(data, root))


def sample_frame_indices(total_frames, frame_num=32):
    """VLMEvalKit's nframe policy, including repeated indices for short clips."""
    if isinstance(frame_num, bool) or not isinstance(frame_num, int) or frame_num <= 0:
        raise ValueError("frame_num must be a positive integer")
    if total_frames <= 0:
        raise ValueError("Video contains no frames")
    step = total_frames / (frame_num + 1)
    return [int(i * step) for i in range(1, frame_num + 1)]


def _video_path(doc):
    path = Path(doc["media_root"]) / doc["video_path"]
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty WorldSense video: {path}")
    return path


def _read_frames(path, frame_num):
    from PIL import Image

    try:
        from decord import VideoReader
    except ImportError:
        pass  # OpenCV supports installations without a compatible decord wheel.
    else:
        reader = VideoReader(str(path))
        indices = sample_frame_indices(len(reader), frame_num)
        return [Image.fromarray(frame) for frame in reader.get_batch(indices).asnumpy()]

    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        indices = sample_frame_indices(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), frame_num)
        frames = []
        for index in indices:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise RuntimeError(f"Cannot seek frame {index} in {path}")
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {index} in {path}")
            frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        return frames
    finally:
        capture.release()


def _read_audio(path):
    """Decode the full first audio track as 16 kHz mono float32, without files."""
    import numpy as np

    try:
        result = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
             "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"],
            check=True, capture_output=True, timeout=180,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("WorldSense AV evaluation requires ffmpeg on PATH") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Cannot decode WorldSense audio: {path}: {exc.stderr.decode(errors='replace')}") from exc
    audio = np.frombuffer(result.stdout, dtype="<f4").copy()
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError(f"Empty or invalid audio track: {path}")
    return audio


@lru_cache(maxsize=4096)
def _probe_audio(path, size, mtime_ns):
    """Cache by file identity so replacing a clip cannot preserve a stale result."""
    executable = shutil.which("ffprobe")
    if executable:
        try:
            result = subprocess.run(
                [executable, "-v", "error", "-select_streams", "a", "-show_entries", "stream=index", "-of", "json", path],
                check=True, capture_output=True, text=True, timeout=30,
            )
            return bool(json.loads(result.stdout)["streams"])
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
            eval_logger.warning("WorldSense ffprobe failed for {}: {}; trying PyAV", path, exc)
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("WorldSense requires ffprobe or PyAV to verify video audio") from exc
    with av.open(path) as container:
        return bool(container.streams.audio)


def video_has_audio(path):
    path = Path(path).resolve()
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty WorldSense video: {path}")
    stat = path.stat()
    return _probe_audio(str(path), stat.st_size, stat.st_mtime_ns)


def _media_mode(kwargs):
    mode = (kwargs or {}).get("media_mode", "video")
    if mode not in ("video", "frames_audio"):
        raise ValueError(f"Invalid WorldSense media_mode: {mode!r}")
    return mode


def _validated_video(doc):
    path = _video_path(doc)
    if not video_has_audio(path):
        raise RuntimeError(f"WorldSense requires an audio track: {path}")
    return path


def worldsense_doc_to_visual(doc, lmms_eval_specific_kwargs=None):
    if _media_mode(lmms_eval_specific_kwargs) == "frames_audio":
        raise RuntimeError(
            "WorldSense frames_audio requires a chat-style AV model consuming doc_to_messages "
            "(--model qwen2_5_omni, batch_size=1); the simple interface can drop paired media."
        )
    return [str(_validated_video(doc))]


def worldsense_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    keys = list(_options(doc))
    letters = ", ".join(keys[:-1]) + f", or {keys[-1]}"
    return (
        f"{SYSTEM_PROMPT}\n"
        "These are the frames of a video and the corresponding audio. "
        "Select the best answer to the following multiple-choice question based on the video. "
        f"Respond with only the letter ({letters}) of the correct option.\n"
        f"Question: {doc['question']}\n" + "\n".join(doc["candidates"]) + "\nAnswer: "
    )


def worldsense_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    kwargs = lmms_eval_specific_kwargs or {}
    prompt = worldsense_doc_to_text(doc, kwargs)
    mode = _media_mode(kwargs)
    path = _validated_video(doc)
    content = [{"type": "text", "text": SYSTEM_PROMPT}]
    if mode == "video":
        content.append({"type": "video", "url": str(path)})
    else:
        content.extend({"type": "image", "url": frame} for frame in _read_frames(path, kwargs.get("frame_num", 32)))
        content.append({"type": "audio", "url": _read_audio(path)})
    content.append({"type": "text", "text": prompt[len(SYSTEM_PROMPT) + 1:]})
    return [{"role": "user", "content": content}]


def _clean_answer(text):
    text = re.sub(r"\\boxed\{\s*(?:\\text\{\s*([A-Za-z])[.!]?\s*\}|([A-Za-z])[.!]?)\s*\}",
                  lambda match: match.group(1) or match.group(2), text)
    return re.sub(r"[*`$]", "", text).strip()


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
        return None
    label = next(label.upper() for label in match.groups()[:4] if label)
    tail = match.group(5).strip()
    if label in choices and tail.casefold().rstrip(".!。") == choices[label].casefold().rstrip(".!。"):
        return label
    # A punctuation-delimited explanation is valid; a list of answers is not.
    # Articles/pronouns A/a/I and parenthesized prose are not choice letters.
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
            return None
        if article or negated:
            # Keep the leading-choice-list check without treating a negated
            # parenthesized choice as an alternative answer.
            choice_tail = choice_tail[:reference.start()] + "the alternative" + choice_tail[reference.end():]
    if _CHOICE_LIST.match(choice_tail) or re.search(r"/\s*[A-D][.)]?\b", tail):
        return None
    return label


def parse_answer(response, choices):
    """Prefer final explicit answers; ambiguous/malformed outputs return None.

    Unlike upstream's WorldSense regex, never search arbitrary words for A-D.
    Never consult the gold label, guess, or invoke an external judge.
    """
    if not isinstance(response, str) or not response.strip():
        return None
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL | re.IGNORECASE)
    if re.search(r"</?think\b", text, re.IGNORECASE):
        return None
    tagged = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.DOTALL | re.IGNORECASE)
    if tagged:
        text = tagged[-1]
    if re.search(r"</?answer\b", text, re.IGNORECASE):
        return None
    text = _clean_answer(text)
    if not text:
        return None
    # A bare final line is a stronger signal than letters mentioned in reasoning.
    last_line = text.splitlines()[-1].strip()
    bare = re.fullmatch(_LABEL + r"[.!。]?", last_line, re.IGNORECASE)
    if bare:
        label = next(label.upper() for label in bare.groups() if label)
        return label if label in choices else None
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
                return label if label in choices else None
    # Exact answer text is accepted only if it identifies exactly one option.
    normalized = text.casefold().strip().rstrip(".!。")
    matches = [label for label, answer in choices.items()
               if normalized in {value.casefold().rstrip(".!。") for value in
                                 (answer, f"{label}. {answer}", f"{label}) {answer}", f"({label}) {answer}")}]
    if matches:
        return matches[0] if len(matches) == 1 else None
    label = _labelled_answer(text, choices)
    return label if label in choices else None


def worldsense_process_results(doc, results):
    choices = _options(doc)
    pred = parse_answer(results[0] if results else None, choices)
    record = {key: doc[key] for key in ("question_id", "video", "duration", *DIMENSIONS)}
    record.update(score=int(pred == doc["answer"]), invalid=int(pred is None), pred_answer=pred or "", answer=doc["answer"])
    return {"accuracy": record, "invalid_response_rate": {"score": record["invalid"], "video": record["video"]}}


def dimension_scores(results):
    """Question-weighted accuracy (%), with failures kept in every denominator."""
    groups = defaultdict(list)
    for result in results:
        for duration in ("overall", result["duration"]):
            groups[(duration, "overall", "all")].append(result)
            for dimension in DIMENSIONS:
                values = result[dimension] if dimension == "audio_class" else [result[dimension]]
                for value in dict.fromkeys(values):
                    groups[(duration, dimension, value)].append(result)
    report = {}
    for (duration, dimension, label), rows in groups.items():
        stats = {"accuracy": 100.0 * sum(row["score"] for row in rows) / len(rows),
                 "count": len(rows), "invalid": sum(row["invalid"] for row in rows)}
        report.setdefault(duration, {}).setdefault(dimension, {})[label] = stats
    return report


def worldsense_aggregate_results(results):
    if not results:
        return 0.0
    report = dimension_scores(results)
    eval_logger.info("WorldSense dimension scores: {}", json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report["overall"]["overall"]["all"]["accuracy"]


def aggregate_invalid_rate(results):
    return 100.0 * sum(item["score"] if isinstance(item, dict) else item for item in results) / len(results) if results else 0.0
