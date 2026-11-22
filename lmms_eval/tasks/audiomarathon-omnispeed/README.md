# AudioMarathon OmniSpeed

`audiomarathon-omnispeed` uses the ten subtasks, their
5,774 evaluation records, and the same prompts, generation settings, and
scoring. TAU uses `manifests/tau_corrected.jsonl`.

Multiple-choice scoring counts empty or unparseable answers as wrong.
LibriSpeech-long reports word accuracy as 100 minus mean per-record WER,
with empty predictions assigned 100% WER. The overall score weights each
subtask by its evaluated record count. `audiomarathon_acc` is a ratio and
`audiomarathon_score` is its percentage equivalent.

Use `--tasks audiomarathon-omnispeed`. Set `dataset_kwargs.data_dir` directly
in each subtask YAML to the external AudioMarathon directory. The task reads
the questions, answers, and reference transcripts from `manifests/*.jsonl`.
Audio is located by joining the same directory with each record's relative
`audio_path`. Keep the original audio subdirectories in your data copy.
[EIT-NLP/Audiomarathon](https://huggingface.co/datasets/EIT-NLP/Audiomarathon)
