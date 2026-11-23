# OmniSpeed 音频数据准备

命令从 lmms-eval 仓库根目录执行。依赖沿用所在项目的安装环境。

首次使用：**设置 `OMNISPEED_DATA_ROOT` → 下载我们的 HF 数据仓库 → 提取/解包音频 → 运行评测**。
本版使用手动下载与本地加载。HF Repo ID 用于下载；不要将它直接填入下面 JSON 或自定义加载器的 `dataset_path`。

MMAU Mini 原始 JSON 的 `category` 存在字符串和单元素列表两种表示。
准备阶段运行下方转换命令，将其规范化为字符串并生成 Parquet；评测使用 Datasets 内置
Parquet 加载器，兼容项目固定的 `datasets==4.4.1`。原始 JSON、样本顺序、提示词与评分保持不变。

协议区别见 [MMAU](../lmms_eval/tasks/mmau_omnispeed/README.md)、[MMSU](../lmms_eval/tasks/mmsu_omnispeed/README.md)、[MMAR](../lmms_eval/tasks/mmar_omnispeed/README.md)。

| 数据仓库 | 本文采用的本地目录 | 正式评测任务 |
| --- | --- | --- |
| [EIT-NLP/MMAR](https://huggingface.co/datasets/EIT-NLP/MMAR) | `mmar/` | `mmar_omnispeed` |
| [EIT-NLP/MMSU](https://huggingface.co/datasets/EIT-NLP/MMSU) | `mmsu/` | `mmsu_omnispeed` |
| [EIT-NLP/MMAU](https://huggingface.co/datasets/EIT-NLP/MMAU) | `mmau_omnispeed/` | `mmau_omnispeed`（Mini 和 Test） |

先完成下方的下载和音频准备，保持运行评测时的环境变量指向同一目录。只下载 JSON/JSONL 不足以评测。

## 在 task 中配置目录

`lmms_eval/tasks/` 下的 task YAML 使用 `${OMNISPEED_DATA_ROOT}/<子目录>`，加载任务时展开为本机路径：

| task YAML | 路径字段（由环境变量展开） | 目录内容 |
| --- | --- | --- |
| [mmar_omnispeed.yaml](../lmms_eval/tasks/mmar_omnispeed/mmar_omnispeed.yaml) | `dataset_kwargs.data_dir` | `MMAR.jsonl`、`data/`、`_audio_cache/` |
| [mmsu_omnispeed.yaml](../lmms_eval/tasks/mmsu_omnispeed/mmsu_omnispeed.yaml) | `dataset_kwargs.data_dir` | `MMSU.jsonl`、`data/`、`_audio_cache/` |
| [mmau_omnispeed_test_mini.yaml](../lmms_eval/tasks/mmau_omnispeed/mmau_omnispeed_test_mini.yaml) | `dataset_kwargs.data_dir` | `mmau-test-mini.parquet`、`test-mini-audios/` |
| [mmau_omnispeed_test.yaml](../lmms_eval/tasks/mmau_omnispeed/mmau_omnispeed_test.yaml) | `dataset_path` | `test/test.parquet`、`test/test-audios/` |
| [audiomarathon_omnispeed/](../lmms_eval/tasks/audiomarathon_omnispeed) 下十个子任务 YAML | `dataset_kwargs.data_dir` | `manifests/*.jsonl` 和原始音频子目录 |

例如 MMAR 的标注、分组元数据和音频自动使用同一目录：

```yaml
dataset_path: json
dataset_kwargs:
  data_dir: ${OMNISPEED_DATA_ROOT}/mmar
  data_files:
    test: MMAR.jsonl
```

MMAU 的 YAML anchor 会让音频路径跟随同一处目录配置。
设置 `OMNISPEED_DATA_ROOT` 后，默认 YAML 无需逐个编辑。未设置变量时仍可构建任务索引；加载这些任务时会报错并提示 `OMNISPEED_DATA_ROOT`。
MMAR、MMSU 的 `dataset_path: json` 和 MMAU Mini 的 `dataset_path: parquet` 保持原值，
个人绝对路径保存在当前机器的本地配置中，不写回受 Git 跟踪的 task YAML。

## 从 Hugging Face 获取数据

以下下载/转换步骤需要 huggingface_hub、pyarrow、librosa、soundfile；音频提取还需要 FFmpeg。
下面的变量同时用于下载、解包与默认 task YAML 的路径展开：

```bash
export OMNISPEED_DATA_ROOT=/absolute/path/to/lmms_lab_dataset
```

```bash
python - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(os.environ["OMNISPEED_DATA_ROOT"]).expanduser()
for repo, directory in [("MMAR", "mmar"), ("MMSU", "mmsu"), ("MMAU", "mmau_omnispeed")]:
    snapshot_download(repo_id=f"EIT-NLP/{repo}", repo_type="dataset", local_dir=str(root / directory))
PY
```

上述命令下载三个完整仓库；仅评测 MMAU Mini 时，可以只下载 MMAU 仓库中的
`test-mini/*`（`snapshot_download` 的 `allow_patterns` 参数）。

先在仓库根目录生成规范化的 MMAU Mini 标注（完整 Test 不需要这一步）：

```bash
python lmms_eval/tasks/mmau_omnispeed/prepare_test_mini.py \
  "$OMNISPEED_DATA_ROOT/mmau_omnispeed/test-mini/mmau-test-mini.json"
```

转换器保留原 JSON，生成同目录的 `mmau-test-mini.parquet`，并拒绝重复 ID 或无效 category。

在数据目录生成音频缓存。MMAU 提取脚本还需要系统安装 FFmpeg：

```bash
(cd "$OMNISPEED_DATA_ROOT/mmar" && python materialize_wav_cache.py --dataset mmar)
(cd "$OMNISPEED_DATA_ROOT/mmsu" && python materialize_wav_cache.py)
(cd "$OMNISPEED_DATA_ROOT/mmau_omnispeed" && python test-mini/extract_test_mini_wavs.py \
  --parquet test-mini/test_mini.parquet \
  --json test-mini/mmau-test-mini.json \
  --output-dir test-mini/test-mini-audios)
tar -xzf "$OMNISPEED_DATA_ROOT/mmau_omnispeed/test/test-audios.tar.gz" \
  -C "$OMNISPEED_DATA_ROOT/mmau_omnispeed/test"
```

只运行 Mini 时不需要下载或解包 Test 音频。已有完整音频的目录无需重新执行下载和提取。

准备后的目录如下：

```text
lmms_lab_dataset/
├── mmar/
│   ├── MMAR.jsonl
│   ├── data/*.parquet
│   └── _audio_cache/*.wav
├── mmsu/
│   ├── MMSU.jsonl
│   ├── data/*.parquet
│   └── _audio_cache/*.wav
└── mmau_omnispeed/
    ├── test/
    │   ├── test.parquet
    │   └── test-audios/*.wav
    └── test-mini/
        ├── mmau-test-mini.json
        ├── mmau-test-mini.parquet
        ├── test_mini.parquet
        └── test-mini-audios/*.wav
```

## 加载和评分

MMAR、MMSU 的 `dataset_path: json` 指定 JSON 加载器；任务 YAML 的
`data_files` 相对于 `dataset_kwargs.data_dir` 读取 JSONL，Parquet 只补充分组信息和提供音频。
任务配置保留 HF 仓库链接及 JSONL 下载地址，在线标注也可通过 `data_files`
读取，但运行时仍需要本地音频和分组元数据。

MMAU Mini 在准备阶段规范化 `category`，评测直接读取 `mmau-test-mini.parquet`。
音频根目录是 `mmau_omnispeed/test-mini`，
JSON 中的 `audio_id` 自带 `test-mini-audios/` 前缀。
MMAU Test 读取 `test/test.parquet`，音频位于 `test/test-audios`。

默认 YAML 已使用 `${OMNISPEED_DATA_ROOT}/mmar` 等表达式；自行配置的绝对路径不会被环境变量覆盖。
三个版本的题目、选项顺序、提示词、生成设置和评分协议保持原有定义。

## 其他音频任务

- [AudioMarathon](../lmms_eval/tasks/audiomarathon_omnispeed/README.md)：目录、数据发布状态、清单差异和评分定义。
- [MMAU-Pro](../lmms_eval/tasks/mmau_pro/README.md)：独立数据集、Mini/Full 路径、本地裁判模型和许可要求；不包含在上面的三个下载仓库中。

数据分散存放时，可在本机数据根目录创建指向已有数据的同名符号链接，先核对目标并保留已有文件。
路径配置和数据准备不代表已完成模型质量或速度验证。
