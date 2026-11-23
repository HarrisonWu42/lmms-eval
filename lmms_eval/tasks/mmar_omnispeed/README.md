# MMAR OmniSpeed

The JSONL labels contributed by Bowen Lu, choice order (including four padded empty options),
letter parsing and percentage scoring are preserved. All helpers are owned here.
Unparseable responses are wrong; all samples remain in the denominator.

Version 2 changes the instruction to list the actual option labels, including E/F.
Four-choice prompts are unchanged; other option counts differ from historical runs.
Generation is greedy, at most 128 tokens, stopping on double newline.
Set `dataset_kwargs.data_dir` directly in `mmar_omnispeed.yaml` to your local
`mmar` directory. This single setting locates `MMAR.jsonl`, `data/*.parquet`
and `_audio_cache/`; no environment variable is required. Download the dataset from
[EIT-NLP/MMAR](https://huggingface.co/datasets/EIT-NLP/MMAR) into `mmar` and run
`python materialize_wav_cache.py --dataset mmar` inside it before evaluation.
The YAML also documents the online JSONL URL; local audio and Parquet metadata
are still required when that URL is used.
Missing/empty audio files fail; this task does not regenerate cached audio.

The effective `dataset_kwargs.data_dir` is passed by the task loader to both
metadata processing and audio loading. It can also contain `${VARIABLE}`;
set that variable before loading the task. Different task instances keep their
own directories. Standalone calls to `*_process_docs` and `*_doc_to_audio`
must pass `dataset_kwargs={"data_dir": "/absolute/path/to/dataset"}` explicitly.
