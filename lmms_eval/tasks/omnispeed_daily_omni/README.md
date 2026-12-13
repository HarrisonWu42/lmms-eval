# Omnispeed-Daily-Omni

This replaces the former `dailyomni` task. It adapts the author's **Qwen2.5-Omni
Transformers, `input_mode=all`** evaluation to lmms-eval. The reference is
[`testmodel.py` at c60a4a1](https://github.com/Lliar-liar/Daily-Omni/blob/c60a4a1fb0ddb04accf2a6373b8f9492c1eb5314/test_model/Qwen2.5-Omni/testmodel.py).

## Data and execution

Use the official `qa.json` and extracted `Videos/` from
[liarliar/Daily-Omni](https://huggingface.co/datasets/liarliar/Daily-Omni):

```text
${OMNISPEED_DATA_ROOT}/Daily-Omni/
  qa.json
  Videos/<video_id>/<video_id>_video.mp4
  Videos/<video_id>/<video_id>_audio.wav
```

Run from the lmms-eval root:

```bash
export OMNISPEED_DATA_ROOT=/home/WuHao/datasets/lmms_eval_datasets
python -m lmms_eval.tasks.omnispeed_daily_omni.run \
  --model qwen2_5_omni \
  --model_args pretrained=/path/to/Qwen2.5-Omni-7B,attn_implementation=flash_attention_2 \
  --tasks Omnispeed-Daily-Omni \
  --batch_size 1 \
  --log_samples \
  --output_path ./results/Omnispeed-Daily-Omni
```

`DAILYOMNI_VIDEO_DIR`, if set, must point directly to `Videos/` (equivalent to
the author's `--video_base_dir`). The task never downloads or extracts media.
The runner supports `qwen2_5_omni`, `qwen2_5_omni_chat`, `qwen3_omni`, and
`qwen3_omni_chat` through the framework model loader. Qwen3 uses the official
single user turn, without a system turn or leading newline, and the corresponding
`thinker_*` greedy generation arguments (including the tokenizer's EOS ID).
Qwen2.5 retains the author's system turn and leading newline. The runner rejects
`fps`, `max_image_size`, `max_num_frames`, `max_pixels` and `min_pixels` overrides
for these official wrappers, which use default media preprocessing.
It delegates `omnispeed` and `omnispeed_vlm`, including their nested `base_model`
lookup, to the original model loader, preserving batching and recipe settings.
The failure-aware Qwen wrappers require batch size 1. The OmniSpeed passthrough
has no task-local batch-size limit; use batch size 1 with shared chat adapters
until their multi-request batching support is verified.

Standard lmms-eval and OmniSpeed plain-string responses are also supported:

```bash
python -m lmms_eval \
  --model omnispeed \
  --model_args base_model=qwen2_5_omni,pretrained=/path/to/Qwen2.5-Omni-7B,recipe=/path/to/recipe.yaml,use_audio_in_video=False \
  --tasks Omnispeed-Daily-Omni --batch_size 1 --log_samples \
  --output_path ./results/Omnispeed-Daily-Omni
```

Use `--model qwen2_5_omni` or `--model qwen3_omni` for the standard chat adapters,
or select the corresponding `base_model` with `--model omnispeed`. The canonical
media interface is `doc_to_messages`: it supplies the separate `.mp4` and `.wav`
in `[video, audio, text]` order. `doc_to_visual` is a legacy video-only hook;
do not force a simple adapter that only consumes it for full audiovisual scoring.
Pass `use_audio_in_video=False` because the separate WAV is the audio input and
the MP4 can also contain an embedded audio track.

The optional task-local Qwen runner records JSON envelopes with raw output and
failure status, preserving missing-field, missing-media and inference-exception
coverage through filtering, sample logs and caches. Standard plain responses
are treated as successful inference; empty or non-string outputs count as wrong,
invalid answers, since a plain response cannot identify a swallowed exception.
Set `DAILYOMNI_REQUIRE_ENVELOPE=1` only for strict failure-aware runner checks;
it rejects plain responses, including those from OmniSpeed passthrough.

## Protocol

- Exact official system/user prompts, including list representation of `Choice`.
- Separate video and WAV inputs; `use_audio_in_video=False` for media processing,
  processor input and generation, so audio is not supplied twice.
- No framework chat 16-frame cap: use `qwen_omni_utils` defaults, as the official
  Transformers branch does. Pin that package and the video decoding backend when
  comparing runs.
- Default `max_new_tokens=10`, `num_beams=1`, `do_sample=False`, `return_audio=False`.
  Qwen2.5 receives both `max_new_tokens=10` and `thinker_max_new_tokens=10`, plus
  `thinker_do_sample=False`: Transformers 4.57.3 otherwise shadows the unprefixed
  token limit with its 1024-token thinker default.
  Floating inputs use the model dtype; token IDs remain integers. Decode only
  generated tokens, matching the official script.
- Official case-sensitive answer extraction is preserved **including its quirks**:
  `Answer: C` -> `A`; `Final answer: C` -> `C`; lowercase `c` -> no answer.
- With failure envelopes, missing required fields, missing video/WAV and inference exceptions are excluded
  from the accuracy denominator. A successful empty/unparseable answer is wrong
  and **remains** in the denominator.
- `dailyomni_score` is a percentage over successfully processed questions;
  category logs use the same denominator rule. `evaluated_count` and `failed_count`
  expose the actual coverage. If all questions fail, accuracy is `NaN`, representing
  the author's `0/0 = N/A`, rather than a measured zero.
- Structured JSON metrics include `invalid_response_rate`, `dur_30s`, `dur_60s`,
  `AV_Event_Alignment`, `Comparative`, `Context_understanding`, `Event_Sequence`,
  `Inference`, and `Reasoning`, alongside `dailyomni_score`, `evaluated_count`,
  and `failed_count`. All accuracy and invalid-rate metrics are percentages over
  non-failed rows, with `NaN` for an empty valid denominator. Invalid outputs stay
  in that denominator. Subset metrics are emitted only on matching rows so their
  bootstrap standard errors use only that subset. Video-category breakdowns
  remain in the logs. `cluster_key: video_id` enables media reuse across questions.

The framework still loads weights and manages distributed execution. Matching
this protocol does not by itself reproduce a published score: model weights,
precision, attention implementation, dependency versions and media decoding must
also match. A complete GPU run is separate from the contract checks below.

## Verification

```bash
pytest -q lmms_eval/tasks/omnispeed_daily_omni/test_daily_omni.py
```

For differential checks against a local copy of the pinned official script:

```bash
DAILY_OMNI_OFFICIAL_SCRIPT=/path/to/testmodel.py \
pytest -q lmms_eval/tasks/omnispeed_daily_omni/test_daily_omni.py
```

The optional oracle checks compare prompts/parsing, the Transformers generation
call (allowing the explicit thinker safety arguments) and the official evaluation
loop's failure/denominator behavior. Regressions also execute the installed
Transformers argument dispatcher and the real OmniSpeed constructor with a fake
backend, and check Qwen3's exact single-user prompt. Tests use small synthetic
media and fake model outputs; they do not download model weights.
