# AudioMarathon OmniSpeed

`audiomarathon_omnispeed` replaces the former `audiomarathon` task. It uses ten
subtasks and 5,774 evaluation records, preserving the prompts, generation
settings, and scoring implementation. TAU uses `manifests/tau_corrected.jsonl`.

Multiple-choice scoring counts empty or unparseable answers as wrong.
LibriSpeech-long reports word accuracy as 100 minus mean per-record WER,
with empty predictions assigned 100% WER. The overall score weights each
subtask by its evaluated record count. `audiomarathon_acc` is a ratio and
`audiomarathon_score` is its percentage equivalent.
Word accuracy is not clipped: insertions can make it negative. The overall
score combines classification accuracy and ASR word accuracy; it is not the
original benchmark's mean F1 or a binary correct-answer rate over all records.

Use `--tasks audiomarathon_omnispeed`. Set `OMNISPEED_DATA_ROOT` to the dataset
parent directory; each subtask uses `${OMNISPEED_DATA_ROOT}/AudioMarathon`.
The task reads
the questions, answers, and reference transcripts from `manifests/*.jsonl`.
Audio is located by joining the same directory with each record's relative
`audio_path`. A YAML anchor passes the directory to the audio loader, so only
one shared environment variable configures all subtasks. Keep `dataset_path: json` unchanged and
preserve the original audio subdirectories. `AUDIOMARATHON_ROOT` is no longer used.

[EIT-NLP/Audiomarathon](https://huggingface.co/datasets/EIT-NLP/Audiomarathon)
is the companion dataset repository. As of 2026-11-22 it contains only README
and `.gitattributes`; the data files are not yet published. Use an existing
complete local dataset until they are available.

The dataset directory is `${OMNISPEED_DATA_ROOT}/AudioMarathon`.
The reorganized HAD manifest has 630 records, with 105 different audio samples
from the previous LMU evaluation. The other nine manifests are unchanged.
Keep historical results and manifests separate: previous HAD and overall
scores are not results for this new sample set. Metric keys remain unchanged
for result readers, but group/subtask names use the new prefix.

Keep the original audio subdirectories (`DESED/`, `GTZAN/`, `HAD/`,
`librispeech-long/`, `race_audio/`, `SLUE/`, `TAU/`, `VESUS/`, `VoxCeleb/`).
Data-root setup is covered in [audio data preparation](../../../docs/omnispeed_audio_data.zh.md).
