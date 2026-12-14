# lmms-eval for OmniSpeed

This branch provides the evaluation adapters used by [OmniSpeed](https://github.com/EIT-NLP/OmniSpeed).
It is based on upstream **lmms-eval v0.7.2**. The `wh/omnispeed` branch contains
the OmniSpeed adaptations; for reproducible runs, use the exact submodule commit
pinned by your OmniSpeed checkout.

## What this fork adds

- Audio evaluation tasks with explicit local dataset configuration and documented
  prompts and scoring protocols.
- Image and video dataset adapters, including HallusionBench offline scoring and
  lazy initialization of the MMMU judge.
- Dataset path expansion through environment variables, Qwen2.5-Omni model
  adapters, and evaluation integration with OmniSpeed.

| Audio benchmark | Task or task group | Configuration and protocol |
| --- | --- | --- |
| MMAU | `mmau_omnispeed`, `mmau_omnispeed_test`, `mmau_omnispeed_test_mini` | [Task guide](lmms_eval/tasks/mmau_omnispeed/README.md) |
| MMAU-Pro | `mmau_pro`, `mmau_pro_test_mini` | [Task guide](lmms_eval/tasks/mmau_pro/README.md) |
| MMAR | `mmar_omnispeed` | [Task guide](lmms_eval/tasks/mmar_omnispeed/README.md) |
| MMSU | `mmsu_omnispeed` | [Task guide](lmms_eval/tasks/mmsu_omnispeed/README.md) |
| AudioMarathon | `audiomarathon_omnispeed` | [Task guide](lmms_eval/tasks/audiomarathon_omnispeed/README.md) |

### Omni 8-Benchmark Audio-Video Suite

Each offline audio-video benchmark has an independent `Omnispeed-*` task and a scoped `run.py` entrypoint. Use the runner in the table to apply the task's media, generation and scoring rules. The upstream tasks remain available separately.

| # | Omni benchmark | Task(s) | Scoped runner (`python -m ...`) | Scale (default) | Guide & protocol |
| :---: | --- | --- | --- | --- | --- |
| 1 | WorldSense | `Omnispeed-VLMEvalKit-WorldSense` | `lmms_eval.tasks.omnispeed_vlmevalkit_worldsense.run` | 1,662 videos / 3,172 QAs | [Task guide](lmms_eval/tasks/omnispeed_vlmevalkit_worldsense/README.md) |
| 2 | Video-MME *(w/ Audio, w/o Subs)* | `Omnispeed-VideoMME` | `lmms_eval.tasks.omnispeed_videomme.run` | 900 videos / 2,700 QAs | [Task guide](lmms_eval/tasks/omnispeed_videomme/README.md) |
| 3 | Daily-Omni | `Omnispeed-Daily-Omni` | `lmms_eval.tasks.omnispeed_daily_omni.run` | 684 videos / 1,197 QAs | [Task guide](lmms_eval/tasks/omnispeed_daily_omni/README.md) |
| 4 | AV-SpeakerBench | `Omnispeed-AV-SpeakerBench` *(+`-Audio`, `-Visual`)* | `lmms_eval.tasks.omnispeed_av_speakerbench.run` | 2,053 clips / 3,212 QAs | [Task guide](lmms_eval/tasks/omnispeed_av_speakerbench/README.md) |
| 5 | AVUTBench | `Omnispeed-AVUTBench` *(+`-Gemini`, `-Full`)* | `lmms_eval.tasks.omnispeed_avutbench.run` | 691 videos / 1,734 QAs | [Task guide](lmms_eval/tasks/omnispeed_avutbench/README.md) |
| 6 | Video-Holmes (V1) | `Omnispeed-VideoHolmes` | `lmms_eval.tasks.omnispeed_video_holmes.run` | 270 videos / 1,837 QAs | [Task guide](lmms_eval/tasks/omnispeed_video_holmes/README.md) |
| 7 | OmniVideoBench | `Omnispeed-OmniVideoBench` | `lmms_eval.tasks.omnispeed_omnivideobench.run` | 628 videos / 1,000 QAs | [Task guide](lmms_eval/tasks/omnispeed_omnivideobench/README.md) |
| 8 | LVOmniBench | `Omnispeed-LVOmniBench` | `lmms_eval.tasks.omnispeed_lvomnibench.run` | 275 videos / 1,014 QAs | [Task guide](lmms_eval/tasks/omnispeed_lvomnibench/README.md) |

#### Qwen2.5-Omni reference settings

These are the uncompressed audio-video runs in the task guides. FPS is the target sampling rate.
The frame cap applies across the full clip. The processor uses the actual sampled FPS for timing.
Each guide links to the paper or implementation and lists the exact pixel arguments.

| Benchmark | Paper or implementation | Local settings (target FPS / frame cap / max new tokens) | Comparison |
| --- | --- | --- | --- |
| WorldSense | VLMEvalKit 7B ForVideo, 24,576 × 28² total pixels | 2 / 768 / 32 | The [example](lmms_eval/tasks/omnispeed_vlmevalkit_worldsense/README.md) passes `total_pixels=19267584` explicitly. Omitting it gives a larger default. |
| Video-MME | SEATS `full_tokens`, 144 × 28² per-frame ceiling | 2 / 768 / **16** | Matches the SEATS video settings and [generation limit](https://github.com/xxayt/SEATS/blob/1e881a937ab2ca3eeed5b01caeef24b4db84d4d8/lmms-eval/lmms_eval/tasks/videomme/videomme.yaml#L14-L19). Local scoring is retained. |
| Daily-Omni | Authors' Transformers `all` mode | 2 / 768 / 10 | Same sampling defaults and separate WAV. |
| AV-SpeakerBench | Paper §4.1, 1 FPS | 1 / 768 / 1,024 | Matches the paper's rate. The utility supplies the cap. |
| AVUTBench (AV-Human) | SEATS `full_tokens`, 128 frames | 2 / 128 / 32 | Matches SEATS video settings for AV-Human only. |
| Video-Holmes | Paper Table 2, 32 frames | 2 / 768 / 1,024 | Different sampling protocol. A five-minute clip yields about 600 frames locally. |
| OmniVideoBench | Authors' bundled reader, 2 FPS up to 120 frames | 2 / 120 / 1,024 | Matches the active sampling path. |
| LVOmniBench | Paper §4.1, 768 frames | 2 / 768 / 100 | Matches the long-video frame count. Full audio alone can exceed the context window. |

With [qwen-omni-utils 0.0.9](https://pypi.org/project/qwen-omni-utils/0.0.9/) and the default `MODEL_SEQ_LEN=128000`,
the native video path derives a resize target of 115,200 × 28² pixels per clip.
Video-MME and AV-Human pass `min_pixels=100352,max_pixels=112896,total_pixels=19267584` per clip.
OmniVideoBench uses its own reader. Pixel budgets guide dynamic resizing, and minimum area and grid rounding can raise the actual token count.
For [3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/main/config.json) and [7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B/blob/main/config.json),
budget 32,768 tokens for text, audio, video, special tokens and generation combined.
The default context check warns on overflow and leaves the input intact.

For download, audio extraction, and directory setup, see the
[audio data preparation guide](docs/omnispeed_audio_data.zh.md) (Chinese).

### Qwen Omni batch inference

For text answers, both `simple` and `chat` support `--batch_size 2` or higher
with `qwen2_5_omni` and `qwen3_omni`. The adapters process each conversation
at its own sampled video FPS, left-pad text, right-pad audio frames and
call `generate()` once per compatible group. The batch size is an upper bound.
Generation settings and embedded-audio modes must match. Only out-of-memory errors, incompatible batches and incorrect answer counts
trigger bisection. Unclassified model failures fall back to one call per prepared row. Use `--batch_size 1` for single-request latency comparisons.

For Qwen3-Omni, use FlashAttention 2 on the audio tower to batch audio inputs.
With Transformers 4.57.3, eager and SDPA can mix packed audio across examples.
The adapter isolates audio requests on other or unknown backends. This guard
does not prevent batching silent video, images or text. Each video keeps its sampled FPS, including multiple videos
in one conversation. Audio is not truncated unless `max_audio_seconds` is set.
The default `context_policy=warn` reports expanded prompt plus generation budget
overflow. The shared Qwen adapters accept `context_policy=error` for a strict check before generation.
Daily-Omni, OmniVideoBench and LVOmniBench use their own generation paths with warnings. Task-specific single-item requirements
remain in force for WorldSense, Video-MME, Daily-Omni, OmniVideoBench and
LVOmniBench.

## Use with OmniSpeed

Install from the **OmniSpeed repository root**, using its pinned submodule commits
and dependency versions. The supported installation profile is Linux x86_64 with
Conda available. Follow the [OmniSpeed installation guide](https://github.com/EIT-NLP/OmniSpeed/blob/main/docs/guides/installation.md)
for the full environment requirements:

```bash
git submodule update --init --recursive
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed
```

`OmniSpeed` is the environment name passed to the installer. The installer
also installs this fork from `third_party/frameworks/lmms-eval`. Installing the
upstream PyPI package with `pip install lmms-eval` does not provide these
OmniSpeed adaptations. Use the main OmniSpeed repository's evaluation examples
with the task names above.

## Configure local data and judge models

For the OmniSpeed audio tasks, set the parent directory containing your datasets:

```bash
export OMNISPEED_DATA_ROOT=/absolute/path/to/datasets
```

Task configurations expand `${OMNISPEED_DATA_ROOT}` into the dataset directories
documented in the task guides. Listing tasks does not require this variable;
loading tasks that use it does. This setting configures data locations without
changing prompts, generation parameters, or scoring rules.

MMAU-Pro also requires existing local judge checkpoints:

```bash
export MMAU_PRO_QWEN_JUDGE_MODEL=/absolute/path/to/Qwen2.5-7B-Instruct
export MMAU_PRO_NVEMBED_MODEL=/absolute/path/to/NV-Embed-v2
export MMAU_PRO_EVALUATOR_LOCAL_FILES_ONLY=true
```

With local-only loading enabled, missing judge checkpoints cause an error rather
than an automatic download. See the [MMAU-Pro guide](lmms_eval/tasks/mmau_pro/README.md)
for model requirements and licensing, and the [AudioMarathon guide](lmms_eval/tasks/audiomarathon_omnispeed/README.md)
for dataset availability and manifest requirements.

## Upstream documentation

The original README is retained below, including upstream authorship,
acknowledgements, and citations. The upstream [license](LICENSE) is retained.
The badges, release notes, repository links, and installation examples below
describe upstream lmms-eval. For OmniSpeed's environment and task configuration,
follow the instructions above.

---

<p align="center" width="70%">
<img src="https://i.postimg.cc/KvkLzbF9/WX20241212-014400-2x.png">
</p>

# LMMs-Eval: Probing Intelligence in the Real World

[![PyPI](https://img.shields.io/pypi/v/lmms-eval)](https://pypi.org/project/lmms-eval)
![PyPI - Downloads](https://img.shields.io/pypi/dm/lmms-eval)
[![GitHub contributors](https://img.shields.io/github/contributors/EvolvingLMMs-Lab/lmms-eval)](https://github.com/EvolvingLMMs-Lab/lmms-eval/graphs/contributors)
[![issue resolution](https://img.shields.io/github/issues-closed-raw/EvolvingLMMs-Lab/lmms-eval)](https://github.com/EvolvingLMMs-Lab/lmms-eval/issues)
[![open issues](https://img.shields.io/github/issues-raw/EvolvingLMMs-Lab/lmms-eval)](https://github.com/EvolvingLMMs-Lab/lmms-eval/issues)

> We are building the unified evaluation toolkit for frontier models and probing the abilities in real world, shape what we build next.

<details>
<summary>🌐 Available in 17 languages</summary>

[简体中文](docs/i18n/README_zh-CN.md) | [繁體中文](docs/i18n/README_zh-TW.md) | [日本語](docs/i18n/README_ja.md) | [한국어](docs/i18n/README_ko.md) | [Español](docs/i18n/README_es.md) | [Français](docs/i18n/README_fr.md) | [Deutsch](docs/i18n/README_de.md) | [Português](docs/i18n/README_pt-BR.md) | [Русский](docs/i18n/README_ru.md) | [Italiano](docs/i18n/README_it.md) | [Nederlands](docs/i18n/README_nl.md) | [Polski](docs/i18n/README_pl.md) | [Türkçe](docs/i18n/README_tr.md) | [العربية](docs/i18n/README_ar.md) | [हिन्दी](docs/i18n/README_hi.md) | [Tiếng Việt](docs/i18n/README_vi.md) | [Indonesia](docs/i18n/README_id.md)

</details>

📚 [Documentation](docs/README.md) | 📖 [100+ Tasks](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/docs/advanced/current_tasks.md) | 🌟 [30+ Models](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/models) | ⚡ [Quickstart](docs/getting-started/quickstart.md)

🏠 [Homepage](https://www.lmms-lab.com/) | 💬 [Discord](https://discord.gg/8xTM6jWnXa) | 🤝 [Contributing](CONTRIBUTING.md)

---

## Why `lmms-eval`?

Benchmarks decide what gets built next. A model team that trusts its eval numbers can focus on real improvements instead of chasing noise. But the multimodal evaluation ecosystem is fragmented - scattered datasets, inconsistent post-processing, and single-number accuracy scores that hide whether a gain is real or random. Two teams evaluating the same model on the same benchmark routinely report different results.

We believe [better evals lead to better models](https://arxiv.org/pdf/2211.09110). Good evaluation maps the border of what models can do and shapes what we build next.

We are building `lmms-eval` and focusing on three core principles:

- **Reproducible** - One pipeline, deterministic results. Same model, same benchmark, same numbers, every time.
- **Efficient** - Evaluation should not be the bottleneck, even at large scale. Async serving, adaptive batching, and video I/O optimizations keep your GPUs saturated end to end.
- **Trustworthy** - Not just accuracy. Confidence intervals, clustered standard errors, paired comparisons, and ongoing research into evaluation methodology. Results you can trust enough to act on.

For how the pipeline works and the concrete mechanisms behind these principles, see [How the Evaluation Pipeline Works](docs/README.md#how-the-evaluation-pipeline-works) and [Why it's Efficient and Trustworthy](docs/README.md#why-its-efficient-and-trustworthy).

## What's New

**v0.7** (Feb 2026) - Operational simplicity and pipeline maturity. 25+ new tasks across 8 domains, 2 new model backends, agentic task evaluation (`generate_until_agentic`), video I/O overhaul with TorchCodec (up to 3.58x faster), Lance-backed video distribution on Hugging Face, safety/red-teaming baselines, efficiency metrics (per-sample token counts, run-level throughput), and streamlined flattened JSONL log output for cleaner post-analysis. [Release notes](docs/releases/lmms-eval-0.7.md) | [Changelog](docs/releases/CHANGELOG.md).

**v0.6** (Feb 2026) - Evaluation as a service. Standalone HTTP eval server, ~7.5x throughput over v0.5, statistically grounded results (CI, paired t-test), 50+ new tasks. [Release notes](docs/releases/lmms-eval-0.6.md) | [Changelog](docs/releases/CHANGELOG.md).

**v0.5** (Oct 2025) - Audio expansion. Comprehensive audio evaluation, response caching, 50+ benchmark variants across audio, vision, and reasoning. [Release notes](docs/releases/lmms-eval-0.5.md).

<details>
<summary>Older updates</summary>

- [2025-01] [Video-MMMU](https://arxiv.org/abs/2501.13826) - Knowledge acquisition from multi-discipline professional videos.
- [2024-12] [MME-Survey](https://arxiv.org/pdf/2411.15296) - Comprehensive survey on evaluation of multimodal LLMs.
- [2024-11] **v0.3** - Audio evaluation support (Qwen2-Audio, Gemini-Audio). [Release notes](docs/releases/lmms-eval-0.3.md).
- [2024-06] **v0.2** - Video evaluation (LLaVA-NeXT Video, Gemini 1.5 Pro, VideoMME, EgoSchema). [Blog](https://lmms-lab.github.io/posts/lmms-eval-0.2/).
- [2024-03] **v0.1** - First release. [Blog](https://lmms-lab.github.io/posts/lmms-eval-0.1/).

</details>

## Quickstart

Install and run your first evaluation in under 5 minutes:

```bash
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval.git
cd lmms-eval && uv pip install -e ".[all]"

# Run a quick evaluation (Qwen2.5-VL on MME, 8 samples)
python -m lmms_eval \
  --model qwen2_5_vl \
  --model_args pretrained=Qwen/Qwen2.5-VL-3B-Instruct \
  --tasks mme \
  --batch_size 1 \
  --limit 8
```

If it prints metrics, your environment is ready. For the full guide, see [`docs/getting-started/quickstart.md`](docs/getting-started/quickstart.md).

## Installation

### Using `uv` (Recommended for consistent environments)

We use `uv` for package management to ensure all developers use exactly the same package versions. First, install uv:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

For development with consistent environment:
```bash
git clone https://github.com/EvolvingLMMs-Lab/lmms-eval
cd lmms-eval
# Recommend
uv pip install -e ".[all]"
# If you want to use uv sync
# uv sync  # This creates/updates your environment from uv.lock
```

To run commands:
```bash
uv run python -m lmms_eval --help  # Run any command with uv run
```

To add new dependencies:
```bash
uv add <package>  # Updates both pyproject.toml and uv.lock
```

### Alternative Installation

For direct usage from Git:
```bash
uv venv eval
uv venv --python 3.12
source eval/bin/activate
# You might need to add and include your own task yaml if using this installation
uv pip install git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git
```

<details>
<summary>Reproduction of LLaVA-1.5's paper results</summary>

You can check the [torch environment info](miscs/repr_torch_envs.txt) and [results check](miscs/llava_result_check.md) to **reproduce LLaVA-1.5's paper results**. We found torch/cuda versions difference would cause small variations in the results.

</details>

If you want to test on caption dataset such as `coco`, `refcoco`, and `nocaps`, you will need to have `java==1.8.0` to let pycocoeval api to work. If you don't have it, you can install by using conda
```
conda install openjdk=8
```
you can then check your java version by `java -version`


<details>
<summary>Comprehensive Evaluation Results of LLaVA Family Models</summary>
<br>

As demonstrated by the extensive table below, we aim to provide detailed information for readers to understand the datasets included in lmms-eval and some specific details about these datasets (we remain grateful for any corrections readers may have during our evaluation process).

We provide a Google Sheet for the detailed results of the LLaVA series models on different datasets. You can access the sheet [here](https://docs.google.com/spreadsheets/d/1a5ImfdKATDI8T7Cwh6eH-bEsnQFzanFraFUgcS9KHWc/edit?usp=sharing). It's a live sheet, and we are updating it with new results.

<p align="center" width="100%">
<img src="https://i.postimg.cc/jdw497NS/WX20240307-162526-2x.png"  width="100%" height="80%">
</p>

We also provide the raw data exported from Weights & Biases for the detailed results of the LLaVA series models on different datasets. You can access the raw data [here](https://docs.google.com/spreadsheets/d/1AvaEmuG4csSmXaHjgu4ei1KBMmNNW8wflOD_kkTDdv8/edit?usp=sharing).

</details>
<br>

If you want to test [VILA](https://github.com/NVlabs/VILA), you should install the following dependencies:

```bash
pip install s2wrapper@git+https://github.com/bfshi/scaling_on_scales
```

Our Development will be continuing on the main branch, and we encourage you to give us feedback on what features are desired and how to improve the library further, or ask questions, either in issues or PRs on GitHub.

## Usage Examples

> More examples can be found in [examples/models](examples/models)

### Evaluation with vLLM

**Qwen2.5-VL:**
```bash
bash examples/models/vllm_qwen2vl.sh
```

**Qwen3-VL:**
```bash
bash examples/models/vllm_qwen3vl.sh
```

**Qwen3.5:**
```bash
bash examples/models/vllm_qwen35.sh
```

### Evaluation with SGLang

```bash
bash examples/models/sglang.sh
```

**Qwen3.5:**
```bash
bash examples/models/sglang_qwen35.sh
```

### Evaluation of OpenAI-Compatible Model

```bash
bash examples/models/openai_compatible.sh
```

### Evaluation of Qwen2.5-VL

```bash
bash examples/models/qwen25vl.sh
```

### Evaluation of Qwen3-VL

```bash
bash examples/models/qwen3vl.sh
```

**More Parameters**

```bash
python3 -m lmms_eval --help
```

**Environmental Variables**

Before running experiments and evaluations, we recommend you to export following environment variables to your environment. Some are necessary for certain tasks to run.

```bash
export OPENAI_API_KEY="<YOUR_API_KEY>"
export HF_HOME="<Path to HF cache>"
export HF_TOKEN="<YOUR_API_KEY>"
export HF_HUB_ENABLE_HF_TRANSFER="1"
export REKA_API_KEY="<YOUR_API_KEY>"
# Other possible environment variables include
# ANTHROPIC_API_KEY,DASHSCOPE_API_KEY etc.
```

**Common Environment Issues**

Sometimes you might encounter some common issues for example error related to httpx or protobuf. To solve these issues, you can first try

```bash
python3 -m pip install httpx==0.23.3;
python3 -m pip install protobuf==3.20;
# If you are using numpy==2.x, sometimes may causing errors
python3 -m pip install numpy==1.26;
# Someties sentencepiece are required for tokenizer to work
python3 -m pip install sentencepiece;
```

## Custom Model Integration

`lmms-eval` supports two types of models: **Chat (recommended)** and **Simple (legacy)**.

### Chat Models (Recommended) 🌟

- Location: `lmms_eval/models/chat/`
- Use: `doc_to_messages` function from task
- Input: Structured `ChatMessages` with roles (`user`, `system`, `assistant`) and content types (`text`, `image`, `video`, `audio`)
- Supports: Interleaved multimodal content
- Uses: Model's `apply_chat_template()` method
- Reference: `lmms_eval/models/chat/qwen2_5_vl.py` or `lmms_eval/models/chat/qwen3_vl.py`

**Example input format:**
```python
[
    {"role": "user", "content": [
        {"type": "image", "url": <image>},
        {"type": "text", "text": "What's in this image?"}
    ]}
]
```

### Simple Models (Legacy)

- Location: `lmms_eval/models/simple/`
- Use: `doc_to_visual` + `doc_to_text` functions from task
- Input: Plain text with `<image>` placeholders + separate visual list
- Supports: Limited (mainly images)
- Manual processing: No chat template support
- Reference: `lmms_eval/models/simple/instructblip.py`

**Example input format:**
```python
# Separate visual and text
doc_to_visual -> [PIL.Image]
doc_to_text -> "What's in this image?"
```

### Key Differences

| Aspect | Chat Models | Simple Models |
|--------|-------------|---------------|
| File location | `models/chat/` | `models/simple/` |
| Input method | `doc_to_messages` | `doc_to_visual` + `doc_to_text` |
| Message format | Structured (roles + content types) | Plain text with placeholders |
| Interleaved support | ✅ Yes | ❌ Limited |
| Chat template | ✅ Built-in | ❌ Manual/None |
| Recommendation | **Use this** | Legacy only |

### Why Use Chat Models?

- ✅ Built-in chat template support
- ✅ Interleaved multimodal content
- ✅ Structured message protocol
- ✅ Better video/audio support
- ✅ Consistent with modern LLM APIs

### Chat Model Implementation Example

```python
from lmms_eval.api.registry import register_model
from lmms_eval.api.model import lmms
from lmms_eval.protocol import ChatMessages

@register_model("my_chat_model")
class MyChatModel(lmms):
    is_simple = False  # Use chat interface

    def generate_until(self, requests):
        for request in requests:
            # 5 elements for chat models
            doc_to_messages, gen_kwargs, doc_id, task, split = request.args

            # Get structured messages
            raw_messages = doc_to_messages(self.task_dict[task][split][doc_id])
            messages = ChatMessages(messages=raw_messages)

            # Extract media and apply chat template
            images, videos, audios = messages.extract_media()
            hf_messages = messages.to_hf_messages()
            text = self.processor.apply_chat_template(hf_messages)

            # Generate...
```

For more details, see the [Model Guide](docs/guides/model_guide.md).

## Custom Dataset Integration

### Task Configuration with `doc_to_messages`

Implement `doc_to_messages` to transform dataset documents into structured chat messages:

```python
def my_doc_to_messages(doc, lmms_eval_specific_kwargs=None):
    # Extract visuals and text from doc
    visuals = my_doc_to_visual(doc)
    text = my_doc_to_text(doc, lmms_eval_specific_kwargs)

    # Build structured messages
    messages = [{"role": "user", "content": []}]

    # Add visuals first
    for visual in visuals:
        messages[0]["content"].append({"type": "image", "url": visual})

    # Add text
    messages[0]["content"].append({"type": "text", "text": text})

    return messages
```

### YAML Configuration

```yaml
task: "my_benchmark"
dataset_path: "my-org/my-dataset"
test_split: test
output_type: generate_until

# For chat models (recommended)
doc_to_messages: !function utils.my_doc_to_messages

# OR legacy approach:
doc_to_visual: !function utils.my_doc_to_visual
doc_to_text: !function utils.my_doc_to_text

process_results: !function utils.my_process_results
metric_list:
  - metric: acc
```

### Key Features

#### `doc_to_messages`

- Transforms dataset document into structured chat messages
- Returns: List of message dicts with `role` and `content`
- Content supports: `text`, `image`, `video`, `audio` types
- Protocol: Defined in `lmms_eval/protocol.py` (`ChatMessages` class)
- Auto-fallback: If not provided, uses `doc_to_visual` + `doc_to_text`


For more details, see the [Task Guide](docs/guides/task_guide.md).

## Web UI

LMMS-Eval includes an optional Web UI for interactive evaluation configuration.

### Requirements

- Node.js 18+ (for building the frontend, auto-built on first run)

### Usage

```bash
# Start the Web UI (opens browser automatically)
uv run lmms-eval-ui

# Custom port
LMMS_SERVER_PORT=3000 uv run lmms-eval-ui
```

The web UI provides:
- Model selection from all available models
- Task selection with search/filter
- Real-time command preview
- Live evaluation output streaming
- Start/Stop evaluation controls
- Log Viewer for browsing saved evaluation results and samples

For more details, see [Web UI README](lmms_eval/tui/README.md).

## HTTP Evaluation Server

LMMS-Eval includes a production-ready HTTP server for remote evaluation workflows.

### Why Use Eval Server?

- **Decoupled evaluation**: Run evaluations on dedicated GPU nodes while training continues
- **Async workflow**: Submit jobs without blocking training loops
- **Queue management**: Sequential job processing with automatic resource management
- **Remote access**: Evaluate models from any machine

### Start Server

```python
from lmms_eval.entrypoints import ServerArgs, launch_server

# Configure server
args = ServerArgs(
    host="0.0.0.0",
    port=8000,
    max_completed_jobs=200,
    temp_dir_prefix="lmms_eval_"
)

# Launch server
launch_server(args)
```

Server runs at `http://host:port` with auto-generated API docs at `/docs`

### Client Usage

**Sync Client:**
```python
from lmms_eval.entrypoints import EvalClient

client = EvalClient("http://eval-server:8000")

# Submit evaluation (non-blocking)
job = client.evaluate(
    model="qwen2_5_vl",
    tasks=["mmmu_val", "mme"],
    model_args={"pretrained": "Qwen/Qwen2.5-VL-7B-Instruct"},
    num_fewshot=0,
    batch_size=1,
    device="cuda:0",
)

# Continue training...
# Later, retrieve results
result = client.wait_for_job(job["job_id"])
print(result["result"])
```

**Async Client:**
```python
from lmms_eval.entrypoints import AsyncEvalClient

async with AsyncEvalClient("http://eval-server:8000") as client:
    job = await client.evaluate(
        model="qwen3_vl",
        tasks=["mmmu_val"],
        model_args={"pretrained": "Qwen/Qwen3-VL-4B-Instruct"},
    )
    result = await client.wait_for_job(job["job_id"])
```

### Server API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server health check |
| `/evaluate` | POST | Submit evaluation job |
| `/jobs/{job_id}` | GET | Get job status and results |
| `/queue` | GET | View queue status |
| `/tasks` | GET | List available tasks |
| `/models` | GET | List available models |
| `/jobs/{job_id}` | DELETE | Cancel queued job |
| `/merge` | POST | Merge FSDP2 sharded checkpoints |

### Example Workflow

```python
# Training loop pseudocode
for epoch in range(num_epochs):
    train_one_epoch()

    # After every N epochs, evaluate checkpoint
    if epoch % 5 == 0:
        checkpoint_path = f"checkpoints/epoch_{epoch}"

        # Submit async evaluation (non-blocking)
        eval_job = client.evaluate(
            model="vllm",
            model_args={"model": checkpoint_path},
            tasks=["mmmu_val", "mathvista"],
        )

        # Training continues immediately
        print(f"Evaluation job submitted: {eval_job['job_id']}")

# After training completes, retrieve all results
results = []
for job_id in eval_jobs:
    result = client.wait_for_job(job_id)
    results.append(result)
```

### Security Note

⚠️ **This server is intended for trusted environments only**. Do NOT expose to untrusted networks without additional security layers (authentication, rate limiting, network isolation).

For more details, see the [v0.6 release notes](docs/releases/lmms-eval-0.6.md).

## Frequently Asked Questions

<details>
<summary><strong>What models does lmms-eval support?</strong></summary>

We support 30+ model families out of the box, including Qwen2.5-VL, Qwen3-VL, LLaVA-OneVision, InternVL-2, VILA, and more. Any OpenAI-compatible API endpoint is also supported. See the full list in [`lmms_eval/models/`](lmms_eval/models/).

Qwen3.5 is supported through existing runtime backends (`--model vllm` and `--model sglang`) by setting `model=Qwen/Qwen3.5-397B-A17B` in `--model_args`.

The Qwen3.5 example scripts align with official runtime references (for example, `max_model_len/context_length=262144` and `reasoning_parser=qwen3`).

If a new model family is already fully supported by vLLM or SGLang at runtime, we generally only need documentation and examples instead of adding a dedicated model wrapper.

</details>

<details>
<summary><strong>What benchmarks and tasks are available?</strong></summary>

Over 100 evaluation tasks across image, video, and audio modalities, including MMMU, MME, MMBench, MathVista, VideoMME, EgoSchema, and many more. Check [`docs/advanced/current_tasks.md`](docs/advanced/current_tasks.md) for the full list.

</details>

<details>
<summary><strong>How do I add my own benchmark?</strong></summary>

Create a YAML config under `lmms_eval/tasks/` with dataset path, splits, and a `doc_to_messages` function. See [`docs/guides/task_guide.md`](docs/guides/task_guide.md) for a step-by-step guide.

</details>

<details>
<summary><strong>Can I evaluate a model behind an API (e.g., GPT-4o, Claude)?</strong></summary>

Yes. Use `--model openai` with `--model_args model=gpt-4o` and set `OPENAI_API_KEY`. Any OpenAI-compatible endpoint works, including local vLLM/SGLang servers.

</details>

<details>
<summary><strong>How do I run evaluations on multiple GPUs?</strong></summary>

Use `accelerate launch` or pass `--device cuda` with tensor parallelism via vLLM/SGLang backends. See [`docs/getting-started/commands.md`](docs/getting-started/commands.md) for multi-GPU flags.

</details>

<details>
<summary><strong>How do I cite lmms-eval?</strong></summary>

Use the BibTeX entries below, or click the "Cite this repository" button in the GitHub sidebar (powered by our [`CITATION.cff`](CITATION.cff)).

</details>

## Acknowledgement

lmms_eval is a fork of [lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness). We recommend you to read through the [docs of lm-eval-harness](https://github.com/EleutherAI/lm-evaluation-harness/tree/main/docs) for relevant information.

---

Below are the changes we made to the original API:
- Build context now only pass in idx and process image and doc during the model responding phase. This is due to the fact that dataset now contains lots of images and we can't store them in the doc like the original lm-eval-harness otherwise the cpu memory would explode.
- Instance.args (lmms_eval/api/instance.py) now contains a list of images to be inputted to lmms.
- lm-eval-harness supports all HF language models as single model class. Currently this is not possible of lmms because the input/output format of lmms in HF are not yet unified. Therefore, we have to create a new class for each lmms model. This is not ideal and we will try to unify them in the future.

---

## Citations

```bibtex
@misc{zhang2024lmmsevalrealitycheckevaluation,
      title={LMMs-Eval: Reality Check on the Evaluation of Large Multimodal Models},
      author={Kaichen Zhang and Bo Li and Peiyuan Zhang and Fanyi Pu and Joshua Adrian Cahyono and Kairui Hu and Shuai Liu and Yuanhan Zhang and Jingkang Yang and Chunyuan Li and Ziwei Liu},
      year={2024},
      eprint={2407.12772},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2407.12772},
}

@misc{lmms_eval2024,
    title={LMMs-Eval: Accelerating the Development of Large Multimoal Models},
    url={https://github.com/EvolvingLMMs-Lab/lmms-eval},
    author={Bo Li*, Peiyuan Zhang*, Kaichen Zhang*, Fanyi Pu*, Xinrun Du, Yuhao Dong, Haotian Liu, Yuanhan Zhang, Ge Zhang, Chunyuan Li and Ziwei Liu},
    publisher    = {Zenodo},
    version      = {v0.1.0},
    month={March},
    year={2024}
}
```
