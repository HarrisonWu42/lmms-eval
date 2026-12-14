# Omnispeed-OmniVideoBench

This replaces `omnivideobench` with the official **Qwen2.5-Omni** evaluation
protocol at revision
[`fb7a5603bad0c08e28754a670001f04b45983ce3`](https://github.com/NJU-LINK/OmniVideoBench/tree/fb7a5603bad0c08e28754a670001f04b45983ce3).
It uses a task-local loader and runner; other tasks and shared adapters are unchanged.

## Qwen2.5-Omni settings and reference

The [bundled reader](official/vision_process.py) uses the [pinned upstream
video settings](https://github.com/NJU-LINK/OmniVideoBench/blob/fb7a5603bad0c08e28754a670001f04b45983ce3/utils/vision_process.py#L26-L41).
The [task adapter](model.py) forwards the measured FPS by default. Leave
`FPS_MAX_FRAMES` and `VIDEO_MAX_PIXELS` unset to reproduce the values below.

| Parameter | Local setting | How it applies |
| --- | --- | --- |
| Sampling | `fps=2`, `FPS_MAX_FRAMES=120` | Matches the active official reader. After about 60 s, sample across the full clip at a lower effective FPS. |
| Dynamic resolution | `min_pixels=100352`, `max_pixels=602112` | The reader aligns width and height to 28 pixels. |
| Video budget | `total_pixels=90316800` | This reader uses `VIDEO_MAX_PIXELS` to override the **whole-clip** target of 115,200 × 28². At 120 frames, 60 temporal grids × 768 visual tokens can already reach 46,080. |
| Audio and timing | `use_audio_in_video=True,forward_video_fps=True` | Keep the full audio track. The 120-frame limit changes sampling density, while TMRoPE uses actual FPS. |
| [Generation](omnispeed_omnivideobench.yaml) | `max_new_tokens=1024`, sampling at temperature 0.7 | Seed 42, `strict_rng=True`, `disable_talker=False`. Use one process and batch size 1. |
| Thinker input budget | **31,744 tokens** | Reserve 1,024 of 32,768 for generation. This includes text, media and special tokens. The runner warns on overflow without trimming the prompt. |

## Data and invocation

```text
${OMNISPEED_DATA_ROOT}/OmniVideoBench/
  data.parquet
  videos/video_1.mp4
  ...
```

The task reads already prepared local data. It accepts both the released flat
Parquet (1,000 questions) and nested per-video `questions` rows, preserving question
order and option strings. `videos/` prefixes and existing `.mp4` suffixes are
normalized for the released filenames. It never downloads or extracts media.

```bash
export OMNISPEED_DATA_ROOT=/home/WuHao/datasets/lmms_eval_datasets
python -m lmms_eval.tasks.omnispeed_omnivideobench.run \
  --model qwen2_5_omni \
  --model_args pretrained=/path/to/Qwen2.5-Omni-7B \
  --tasks Omnispeed-OmniVideoBench \
  --batch_size 1 --log_samples \
  --output_path ./results/Omnispeed-OmniVideoBench
```

`OMNIVIDEOBENCH_VIDEO_DIR` optionally points directly to the directory containing
the MP4 files, equivalent to the author's `--video_dir`. The duration filter is
strictly `duration < 6000` seconds; `OMNIVIDEOBENCH_MAX_DURATION` corresponds to
the author's `--max_duration` override.

Use one evaluation process and batch size 1, retaining the author's question
order and RNG stream. `device_map=auto` can shard the model across visible GPUs.
The loader defaults to bfloat16 and FlashAttention 2, exactly like the reference.
Placement/attention overrides must be reported when comparing results.

**Use the task-local entrypoint.** The runner preserves the author's sampling
and talker settings and supports explicit compression ablations. It returns a JSON envelope carrying the
official model answer and raw response; the task rejects ordinary unmarked outputs
so a different adapter cannot silently produce an apparently official score.

## Official protocol retained

- Exact system prompt and user prompt, including the required-choice instructions.
- Seed 42 before loading the model; Python, NumPy, Torch/CUDA and cuDNN flags match
  the author's `set_seed()`.
- `max_new_tokens=1024`, `temperature=0.7`, `do_sample=True`,
  `use_audio_in_video=True`. No `thinker_do_sample` override.
- The talker stays enabled. The official generation returns `(text_ids, audio)`;
  retaining speech generation also preserves its consumption of random numbers
  between sampled questions. The opt-in `disable_talker=true` calls
  `disable_talker()` and passes `return_audio=False`; it changes the official RNG
  history and is intended for separately reported Thinker-only ablations.
- Decode the full text sequence and apply the author's `extract_model_answer()`
  and `clean_text()` unchanged. For example, `C`, `C. explanation`, and `\boxed{C}`
  can match C; `Answer: C` does not. No generic answer-letter parser is used.
- Exclude answers beginning with `Video file not found` or `Error:` exactly as
  the author's `valid_results` filter does. This includes both runtime failures and
  those literal prefixes produced by a model. Other empty/unparseable answers
  remain incorrect samples in the denominator.
- Report `omnivideobench_perception_score` as percent over valid results, together
  with the three audio slices (`audio_speech`, `audio_sound`, `audio_music`),
  four duration slices (`dur_0_1m`, `dur_1_5m`, `dur_5_10m`, `dur_10_30m`),
  `evaluated_count` and `excluded_count`. Duration boundaries are <=60, <=300,
  <=600 and >600 seconds, using the paper's final `(10,30]min` label even for
  videos exceeding 30 minutes. Logs also report every question type and video
  type. Each sample emits only its matching slice keys so slice standard errors
  use the same population as the slice score. No valid results gives `NaN`,
  representing the author's "No questions were processed", not measured zero.

## Video and audio preprocessing

`official/vision_process.py` and `official/audio_process.py` are **byte-for-byte
copies** from the pinned revision. Source paths and SHA-256 hashes are recorded
in `official/UPSTREAM.json`.

The official vision module defines `fetch_video` twice. Python uses the **second**
definition. Its active path uses `smart_nframes`: by default 2 FPS, a maximum of
120 frames and a minimum of 4 (bounded by actual frame count and rounded to the
frame factor). For example, 300 frames at 30 FPS yields **20**, not 120, sampled
frames. The earlier hard-coded "over 240 frames -> 120 frames" implementation is
overwritten and must not be used as the reference. Backend selection, resize and
fallback behavior are preserved, including the upstream mapping of its
`torchvision` fallback to the torchcodec reader.

Use the same decord/torchcodec backend and dependency versions for comparisons.
The official audio path requires PyAV, librosa and audioread and loads at 16 kHz.
The local adapter forwards each video's sampled FPS and moves input tensors
individually so `video_second_per_grid` stays in FP32 even with BF16 weights.
The pinned evaluator casts the whole input batch. The differential test checks
these two transfer paths separately and compares generation arguments and seeds.
The original environment overrides `FPS_MAX_FRAMES`, `VIDEO_MAX_PIXELS`,
`FORCE_QWENVL_VIDEO_READER` and `TORCHCODEC_NUM_THREADS` still apply. Leave these
unset to use upstream defaults, or report their values.

## Adaptation boundaries and verification

The scoped runner accepts `omnispeed` and `omnispeed_vlm`, delegating wrapper
loading to the registry while resolving their Qwen2.5 base model to this task's
adapter. For example:

```bash
python -m lmms_eval.tasks.omnispeed_omnivideobench.run \
  --model omnispeed \
  --model_args base_model=qwen2_5_omni,recipe=/path/to/recipe.yaml,pretrained=/path/to/weights,disable_talker=true \
  --tasks Omnispeed-OmniVideoBench --batch_size 1
```

`strict_rng=true` is the default and requires `WORLD_SIZE=1`. Explicit
`strict_rng=false` enables Accelerator data parallelism with a separate model
on each process's device. Both opt-ins accept boolean strings and log a warning
that the official sequential RNG parity no longer applies. They do not alter
the sampled-generation defaults. Options may be native lists or stringified
lists; their text and order are preserved.

The framework handles local Parquet, nested/flat conversion, logging and metric
aggregation. The author's JSON loader only handles nested records and appends an
extension unconditionally; this task adapts storage layout without changing the
questions, choices or labels. Malformed required fields stop with a clear error;
the author's invalid-row path would leave `model_answer=None` and later crash
at `.startswith()`. Fresh full evaluations are the parity target; existing-results
JSON resume logic is not copied, and response caching/subsets can change the RNG
history of a sampled run.

```bash
pytest -q lmms_eval/tasks/omnispeed_omnivideobench/test_omnivideobench.py
```

Optional differential tests execute the original official functions:

```bash
OMNIVIDEOBENCH_OFFICIAL_DIR=/path/to/official/OmniVideoBench \
pytest -q lmms_eval/tasks/omnispeed_omnivideobench/test_omnivideobench.py
```

Tests cover prompts, extraction/normalization, duration boundaries, failure
denominators, frame sampling, audio reading, generation arguments, model loading
and real framework evaluation with fake outputs. Full GPU inference and a
published-score reproduction require a separate run with matching weights,
hardware and dependencies.
