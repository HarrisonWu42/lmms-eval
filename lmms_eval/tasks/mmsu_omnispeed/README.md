# MMSU OmniSpeed

This task preserves the JSONL labels and letter-answer protocol contributed by
Bowen Lu. The 5,000 records include four E answers; repeated answer text uses its
first exact matching option. Unparseable responses count as wrong, and accuracy
is reported in percent over all samples. Decoding is greedy, at most 256 tokens,
with the protocol's double-newline stop.

All prompt, parser, aggregation and audio helpers belong to this directory.
Set `dataset_kwargs.data_dir` directly in `mmsu_omnispeed.yaml` to your local
`mmsu` directory. This single setting locates `MMSU.jsonl`, `data/*.parquet`
and `_audio_cache/`; no environment variable is required. Download
[EIT-NLP/MMSU](https://huggingface.co/datasets/EIT-NLP/MMSU) into `mmsu` and run
`python materialize_wav_cache.py` inside it to prepare all audio in advance.
The YAML also documents the online JSONL URL; local audio/Parquet files are
still needed when that URL is used.
Audio is decoded at 16 kHz mono; existing nonempty WAV files are reused.

The effective `dataset_kwargs.data_dir` is passed by the task loader to both
metadata processing and audio loading. It can also contain `${VARIABLE}`;
set that variable before loading the task. Different task instances keep their
own directories. Standalone calls to `*_process_docs` and `*_doc_to_audio`
must pass `dataset_kwargs={"data_dir": "/absolute/path/to/dataset"}` explicitly.
The retired `MMSU_OMNISPEED_DATASET_DIR` override is no longer read; configure
`dataset_kwargs.data_dir` to select annotations, metadata and audio together.
