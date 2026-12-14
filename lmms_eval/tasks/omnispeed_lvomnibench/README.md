# Omnispeed-LVOmniBench

Task-local Qwen2.5-Omni and Qwen3-Omni evaluation follows
[KD-TAO/LVOmniBench at 68d5e3d](https://github.com/KD-TAO/LVOmniBench/tree/68d5e3db2f9762b29f90c585fb59fd27f6607a68).

## Qwen2.5-Omni settings and reference

[Section 4.1 of the paper](https://arxiv.org/pdf/2603.19217#page=9) specifies
**768 input frames** for Qwen Omni. The [task adapter](model.py) uses the
[qwen-omni-utils 0.0.9](https://pypi.org/project/qwen-omni-utils/0.0.9/) default
cap of 768. Pixel targets below assume `MODEL_SEQ_LEN=128000`. The paper specifies
the frame count and leaves the pixel budget to preprocessing.

| Parameter | Local setting | How it applies |
| --- | --- | --- |
| Sampling | `fps=2`, `max_frames=768` | Sample uniformly across the full video. A 30-minute video gives 768 / 1,800 ≈ 0.427 FPS and 4.6875 seconds per temporal grid for TMRoPE. |
| Dynamic resolution | `min_pixels=100352`, `max_pixels=602112` | Width and height are aligned to 28 pixels. The per-frame target decreases for long sequences. |
| Video budget | `total_pixels=90316800` | At 768 frames, the utility targets up to 115,200 / 384 = 300 visual tokens per two-frame grid before rounding. |
| Audio | `use_audio_in_video=True` when a track exists | Retain the entire track. The frame cap does not shorten the audio. |
| [Generation](omnispeed_lvomnibench.yaml) | Greedy, `thinker_max_new_tokens=100` | Text only, talker disabled. |
| Thinker input budget | **32,668 tokens** | Reserve 100 of 32,768 for generation. Text, media and special tokens share the remainder. By default, overflow triggers a warning without trimming. |

**Long-context risk is high even at the paper's frame count.** At about 25 audio
tokens per second, a 30-minute track alone needs roughly 45,000 tokens.
Report `evaluated_count` and `excluded_count` alongside accuracy, including any
runs with reduced sampling or compression.

## Data and execution

The prepared official dataset is read locally.

```text
${OMNISPEED_DATA_ROOT}/LVOmniBench/
  data.json
  videos/video_0.mp4 ... videos/video_274.mp4
```

Use the scoped runner so audio and the official long-video preprocessing are
preserved. Plain shared-adapter outputs are rejected by the result-envelope
check. The task accepts official `correct_option` plus native option lists and
mirror-style `answer` plus stringified option lists. Both `MM:SS` and `HH:MM:SS`
durations are supported; no rows are dropped. An unresolved data-root variable
fails explicitly. `LVOMNIBENCH_VIDEO_DIR` can point to a video directory or a
root containing `videos/`; the ordinary dataset root also supports flat MP4s.

```bash
export OMNISPEED_DATA_ROOT=/path/to/prepared/datasets
python -m lmms_eval.tasks.omnispeed_lvomnibench.run \
  --model qwen2_5_omni --model_args pretrained=/path/to/Qwen2.5-Omni-7B \
  --tasks Omnispeed-LVOmniBench --batch_size 1 --log_samples

python -m lmms_eval.tasks.omnispeed_lvomnibench.run \
  --model omnispeed \
  --model_args base_model=qwen3_omni,recipe=/path/to/recipe.yaml,pretrained=/path/to/Qwen3-Omni \
  --tasks Omnispeed-LVOmniBench --batch_size 1 --log_samples
```

The runner supports `qwen2_5_omni`, `qwen2_5_omni_chat`, `qwen3_omni`,
`qwen3_omni_chat`, and `omnispeed`/`omnispeed_vlm` wrappers. Accelerator supports
independent rank-local inference under a multiprocess launch. Models expose
their model, tokenizer, rank and world size to OmniSpeed. Batch size is one.

The system prompt and user prompt match the pinned executable evaluator,
including the task-specific system suffix and blank line following the options.
The standard `qwen_omni_utils` preprocessing supplies the official 2 FPS / 768
maximum-frame default. Install that dependency alongside compatible Transformers,
Accelerate and PyAV. No chat-adapter frame cap is applied. `max_num_frames` and
`fps` add video overrides only when explicitly supplied; report such ablations
separately and keep upstream preprocessing defaults for reference comparisons.

Audio tracks are detected once per video with PyAV and the container always
closes. The resulting `has_audio` flag reaches preprocessing, the processor and
generation. Qwen2.5 disables its talker to save memory. Both families generate
text only with `return_audio=False`, `thinker_do_sample=False` and
`thinker_max_new_tokens=100`. In Transformers 4.57.3, both Qwen Omni wrappers
pre-populate the thinker's token limit from `thinker_max_new_tokens` (default
1024), which takes precedence over unprefixed `max_new_tokens`. The runner maps
`--gen_kwargs max_new_tokens=N` to `thinker_max_new_tokens=N` to preserve overrides.
Zero temperature is omitted from the generate call because decoding is greedy.
Qwen3 also sets `thinker.nframes`, `speaker="Ethan"` and
`thinker_return_dict_in_generate=True`. Only generated tokens are decoded.

Accuracy, invalid-response rate and every slice are percentages. The 14 metrics
include overall accuracy, three difficulty tiers, four paper super-categories,
three duration ranges (`10-25min`: <=1500 seconds; `25-40min`: <=2400 seconds;
`>40min`: >2400 seconds), invalid-response rate, evaluated count and excluded
count. Logs also include all nine question types, three audio types, six video
categories and 21 subcategories present in the evaluated data. Samples emit only
their matching slice metrics, preserving the slice population for standard errors.
Empty valid slices return NaN.

Missing video and inference exceptions, including OOM, are marked failed and
excluded. Empty or unparseable model responses stay in the denominator as wrong
answers and increment invalid-response rate. This deliberately differs from the
upstream scorer, which drops unparseable answers. The strict parser also omits
upstream's isolated-letter and first-character guesses, which can turn “Because”
or “A man walked” into a fabricated option. It accepts explicit A–D answers,
declarations such as “The answer is C”, boxed/markdown/XML answers and unique
exact option bodies; it strips complete think blocks, rejects unclosed blocks
and rejects ambiguous choices. These scoring adaptations should be disclosed
when comparing with published results.

```bash
python -m pytest -q -p no:cacheprovider lmms_eval/tasks/omnispeed_lvomnibench/test_lvomnibench.py
```

Tests exercise local JSON loading, schema normalization, prompts, parser,
failure denominators, all metric slices, audio-resource cleanup, generation
arguments, Qwen3 handling, wrapper dispatch, rank-local loading and an actual
framework evaluation with mocked model output. GPU inference and published-score
reproduction require the dataset, model weights and matching runtime dependencies.
