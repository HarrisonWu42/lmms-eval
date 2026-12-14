# Omnispeed-AV-SpeakerBench

Offline adapters for [AV-SpeakerBench](https://github.com/plnguyen2908/AV-SpeakerBench/tree/533d8a3749035f3f0448170cfe7fd220f523de82),
pinned to revision `533d8a3749035f3f0448170cfe7fd220f523de82`.
The main task uses the exact Paper Figure 7 / `model/__init__.py:131` prompt.
Upstream `av_speakerbench` tasks remain separate.

## Qwen2.5-Omni settings and reference

The [task runner](run.py) follows [paper §4.1 and Table 5](https://arxiv.org/abs/2512.02231)
for the **1 FPS** sampling rate. The paper leaves the Qwen frame cap and pixel
budget unspecified. The main AV task inherits the following defaults from
[qwen-omni-utils 0.0.9](https://pypi.org/project/qwen-omni-utils/0.0.9/)
when `MODEL_SEQ_LEN=128000` and no media overrides are supplied.

| Parameter | Local setting | How it applies |
| --- | --- | --- |
| Sampling | `fps=1`, `max_frames=768` | The runner sets 1 FPS. The utility caps the number of frames across the full clip and returns the actual FPS for TMRoPE. |
| Dynamic resolution | `min_pixels=100352`, `max_pixels=602112` | Single-frame area targets with width and height aligned to 28 pixels. |
| Video budget | `total_pixels=90316800` | The utility derives 115,200 × 28² for resizing. To change this target, pass `total_pixels` explicitly. Version 0.0.9 ignores `VIDEO_MAX_PIXELS` on this path. |
| Audio | `use_audio_in_video=True` | Retain the embedded track for the main task. The audio-only variant skips video sampling. |
| [Generation](omnispeed_av_speakerbench.yaml) | Greedy, `max_new_tokens=1024` | The local limit follows the upstream Qwen3 example and applies to Qwen2.5 here too. |
| Input budget | **31,744 tokens** | Reserve 1,024 of 32,768 for generation. Text, media and special tokens share the remainder. By default, overflow triggers a warning without automatic trimming. |

## Local data

Extract the official [dataset release](https://huggingface.co/datasets/plnguyen2908/AV-SpeakerBench)
without changing the paths in `test.csv`:

```text
${OMNISPEED_DATA_ROOT}/AV-SpeakerBench/
  test.csv
  audiovisual/<clip>.mp4
  visual_only/<clip>.mp4
  audio_only/<clip>.wav
```

The CSV loader attaches `media_root` without dropping or reordering rows.
Unresolved `${...}` data directories fail immediately. Set
`AV_SPEAKERBENCH_DATA_DIR` to override the media root at call time; CSV loading
still uses `dataset_kwargs.data_dir`. Missing and zero-byte media raise
`FileNotFoundError`. These adapters never download or extract media.

## Tasks and execution

| Task | Media | Embedded audio | Cluster key |
| --- | --- | --- | --- |
| `Omnispeed-AV-SpeakerBench` | Muxed `audio_visual_path` MP4 | Enabled | `audio_visual_path` |
| `Omnispeed-AV-SpeakerBench-Audio` | `audio_path` WAV | Disabled | `audio_path` |
| `Omnispeed-AV-SpeakerBench-Visual` | Silent `visual_path` MP4 | Disabled | `visual_path` |

Each task provides simple and chat media interfaces. Chat messages contain one
media entry followed by text. The simple audio interface decodes mono float32
audio with `librosa` at the original sample rate.

From an environment with OmniSpeed's model registration loaded:

```bash
export OMNISPEED_DATA_ROOT=/path/to/datasets
python -m lmms_eval.tasks.omnispeed_av_speakerbench.run \
  --model omnispeed \
  --model_args base_model=qwen2_5_omni,pretrained=/path/to/Qwen2.5-Omni-7B,recipe=/path/to/recipe.yaml,use_audio_in_video=True,fps=1 \
  --tasks Omnispeed-AV-SpeakerBench --batch_size 1 --log_samples \
  --output_path ./results/Omnispeed-AV-SpeakerBench
```

The task-local `run.py` supports `qwen2_5_omni`, `qwen3_omni`, their `_chat`
aliases, `omnispeed` and `omnispeed_vlm`. OmniSpeed's nested model lookup uses the
original loader, and guards apply to its actual inner backend. The runner defaults
to `fps=1.0`, matching Paper Sec. 4.1 and Table 5, while preserving an explicit
`fps` override. It rejects `max_frames` or `max_num_frames` caps of 16 or fewer,
including caps inherited from a backend. Audio-only inputs do not use FPS.

For the main AV task, omitted `use_audio_in_video` becomes `True` during inference.
Explicit `False` or `0` fails before inference unless `ALLOW_VISUAL_ONLY=1` enables
an intentional ablation. For `-Visual` and `-Audio`, the runner always uses
`use_audio_in_video=False`, including when an AV command supplied `True`; muted
clips are never sent through embedded-audio extraction. Mixed-modality request
groups receive their own policy, and the original backend setting is restored
after each call. All three YAML files identify this runner in their metadata.
Invoking ordinary `python -m lmms_eval` bypasses these task-local guards, so pass
the correct audio policy and `fps=1` explicitly on that path.

Generation is greedy with `max_new_tokens=1024`, `temperature=0`, `top_p=1.0`,
`num_beams=1`, `do_sample=False`, no few-shot examples and `reasoning_tags="none"`.
The 1024-token default matches the official Qwen3 inference script and accommodates
both non-thinking and thinking models (use `--gen_kwargs max_new_tokens=32` if you
want a tighter non-thinking MCQA cap). Strict parsing is an explicit adaptation, so
results should identify the protocol `official_paper_fig7_strict_no_fallback_v1`.

## Scoring

The parser strips complete think blocks, rejects incomplete or stray think tags,
uses the last answer-tag payload, and handles boxed letters and Markdown.
It accepts a bare final letter, the last explicit answer marker, or a unique
exact normalized option body / labeled option. Ambiguous `A or B` and `A/B`
responses are invalid. Ordinary prose such as `It is a woman...` and
`A dog is barking` cannot produce an article-based `A` guess. Empty and invalid
outputs receive score 0 and remain in the denominator; there is no fallback.

All metrics are question-weighted percentages:

- Overall `accuracy` and `invalid_response_rate`.
- Level 1: `Speaker_centric`, `Visual_centric`, `Audio_centric`.
- Level 3: `Speaker_Detection`, `Speaker_Recognition`, `Speaker_Counting`,
  `Attribute_Recognition`, `Activity_Recognition`, `Visual_Counting`,
  `Speech_Recognition`, `Speech_Duration`, `Speech_Pitch`, `Speech_Rate`,
  `Speech_Intensity`, `Speech_Counting`.

The official CSV typo `Activity Recogntion` is normalized to `Activity Recognition`.
Each sample emits only its matching category and task metrics, keeping subset
standard errors restricted to those rows. The overall aggregator logs all three
categories and twelve tasks, including counts; empty aggregations return 0.0.

## Verification

```bash
python -m pytest -q -p no:cacheprovider \
  lmms_eval/tasks/omnispeed_av_speakerbench/test_av_speakerbench.py
```

CPU tests cover all task registrations, local CSV loading, prompt fidelity,
strict parser regressions, missing/empty media, waveform decoding, message
conversion, the official typo, subset-only metrics, runner sampling/audio guards,
and nested OmniSpeed construction. They do not run model inference or establish
a published benchmark score.
