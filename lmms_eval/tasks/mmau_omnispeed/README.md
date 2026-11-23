# MMAU OmniSpeed

## Upstream and OmniSpeed variants

| Task group | Protocol |
| --- | --- |
| `mmau` | [Pinned upstream](../mmau/UPSTREAM.md): HF data, letter prompts, original parser including random choice on parse failure. |
| `mmau_omnispeed` | Prepared local data, answer-tag prompts, answer normalization and option-order checks described below. |

Both groups contain Mini and Test; their scores are not interchangeable.
The raw/submission comparison metrics below reuse the official token-set rule on
existing responses; they are not separate model runs using official prompts.
`mmau_pro` owns its own audio and MCQ helpers and does not depend on these variants.
Historical task names and results remain unchanged.

This task preserves the evaluation protocol contributed by Bowen Lu. Its
helpers are self-contained; retired task directories are not needed.

`mmau_omnispeed` runs two subtasks:

- `mmau_omnispeed_test_mini`: Parquet prepared from the 1,000-row MMAU-v05.15.25 JSON, with external WAVs.
- `mmau_omnispeed_test`: the 9,000-row Parquet and external WAVs; submission only.

Set `OMNISPEED_DATA_ROOT` before loading these tasks. Mini uses
`${OMNISPEED_DATA_ROOT}/mmau_omnispeed/test-mini`; Test uses
`${OMNISPEED_DATA_ROOT}/mmau_omnispeed`, containing `test/`.
YAML anchors keep audio paths aligned with these directories; no YAML edit is needed.
See [audio data preparation](../../../docs/omnispeed_audio_data.zh.md) for downloads and WAV extraction.

## Prepare Mini

After downloading the dataset from [EIT-NLP/MMAU](https://huggingface.co/datasets/EIT-NLP/MMAU),
run from the lmms-eval repository root:

```bash
python lmms_eval/tasks/mmau_omnispeed/prepare_test_mini.py /absolute/path/to/test-mini/mmau-test-mini.json
```

The command requires PyArrow and writes `mmau-test-mini.parquet` beside the
source JSON. It normalizes `category` from strings or singleton lists to
strings, preserves all other fields and row order, and rejects duplicate or
empty IDs and invalid category values. The raw JSON is retained. The task uses
the built-in Parquet loader, including with Datasets 4.x; no dataset script runs.
Prepare the external WAVs as well: the Mini directory must contain
`test-mini-audios/`, matching each JSON `audio_id`. Generating Parquet alone does
not extract audio. Full Test does not require this conversion.

Mini choices and answers retain the raw JSON text, without the parenthesized
labels in the alternate mini Parquet supplied for audio extraction.

## Prompt and scoring

The question displays an unnumbered option list and requests `<answer>...</answer>`.
Generation is deterministic, limited to 256 new tokens, and explicitly stops at
`\n\n`, preserving the contributed protocol. Both text and chat adapters are retained;
the platform configuration selects the model adapter explicitly.

Mini exports three separate percentage metrics:

| Metric | Prediction and scoring |
| --- | --- |
| `mmau_omnispeed_official_raw_accuracy` | Original task-received output, official token-set matcher |
| `mmau_omnispeed_submission_accuracy` | Last answer-tag extraction and bounded prefix removal, official matcher |
| `mmau_omnispeed_accuracy` | Submission score plus the existing option-order check |

The last metric is a local corrected protocol, not the official leaderboard
score. Bare letters are not mapped to options. Prefix normalization has no
access to the reference answer and does not treat the prefix as an option index.

Mini exports `mmau_omnispeed_test_mini_results.json`; full test exports
`mmau_omnispeed_submission.json`. Normalized text is saved in both `model_output`
and `model_prediction`; sample logs retain raw output and the three scores.
Full test has hidden answers and cannot produce a local accuracy. Do not pool
mini and test into a 10,000-question local score.
