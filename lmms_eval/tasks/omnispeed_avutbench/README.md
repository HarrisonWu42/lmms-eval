# Omnispeed-AVUTBench

默认主榜任务 `Omnispeed-AVUTBench` 只读取官方 `AV_Human_data.json`：**1,734 道人工标注 MCQs、691 个视频**，覆盖 AIE、ACC、AEL、AVCM、AVOM、AVTM 六类。
人工数据用于主榜，避免默认分数被占合并题数 85.1% 的 Gemini 合成问题主导。
`Omnispeed-AVUTBench-Gemini` 单独读取 `AV_Gemini_data.json`（9,874 题、1,964 个视频）；
`Omnispeed-AVUTBench-Full` 是显式可选的两者合并组，按题数加权汇总 accuracy（11,608 题）。

依据：[AVUT 论文](https://arxiv.org/abs/2503.19951) Appendix I Algorithm 1、
[官方数据 tsinghua-ee/AVUTBenchmark](https://huggingface.co/datasets/tsinghua-ee/AVUTBenchmark)、
[官方仓库 lark-png/AVUT](https://github.com/lark-png/AVUT)。提示词逐字采用 Algorithm 1，
无条件添加 A.–D. 标签，包括 `B. D. Ferguson and Bristol` 等姓名首字母。

## Qwen2.5-Omni 参数与依据

原论文未规定 Qwen2.5-Omni 的抽帧和像素参数。[本地入口](run.py) 仅在 **AV-Human** 上采用
[SEATS full_tokens 的抽帧脚本](https://github.com/xxayt/SEATS/blob/1e881a937ab2ca3eeed5b01caeef24b4db84d4d8/scripts/base/eval_qwen2_5_omni_zip.sh#L64-L96)和[像素配置](https://github.com/xxayt/SEATS/blob/1e881a937ab2ca3eeed5b01caeef24b4db84d4d8/lmms-eval/lmms_eval/models/simple/qwen2_5_omni_zip.py#L55-L59)。

| 参数 | 当前主榜设置 | 对照与影响 |
| --- | --- | --- |
| 抽帧 | `fps=2,max_num_frames=128` | 与 SEATS 一致。超过约 64 秒后全片均匀取帧，TMRoPE 使用实际 FPS |
| 动态分辨率 | `min_pixels=100352,max_pixels=112896` | 单帧目标范围为 128–144 × 28²，宽高按 28 对齐 |
| 整段视觉预算 | `total_pixels=19267584` | 每条视频传入 24,576 × 28²。按 128 帧和每两帧 144 个 token 估算，视觉部分约 9,216 个 token |
| 音频 | `use_audio_in_video=True` | 保留完整音轨，帧数上限只控制视频采样密度 |
| [生成](omnispeed_avutbench.yaml) | `max_new_tokens=32`，贪心，单 beam | 本地 MCQA 协议，温度 0、top-p 1、关闭采样 |
| 输入预算 | **32,736** 个 token | 32,768 减去 32，含文本、音视频及特殊标记。长音轨仍可能超限，默认只告警 |

命令行 `--model_args` 的五个视频参数逐项优先。直接调用和经 OmniSpeed 包装的 Qwen2.5-Omni 均适用。
AV-Gemini 和 Qwen3-Omni 沿用各自默认值。Full 仅在处理 AV-Human 时自动应用这组设置。

## 为什么不包含 AVDiar / AVSM

按 2026-12-10 官方发布审计，`tsinghua-ee/AVUTBenchmark` 和 `lark-png/AVUT` 均未发布
**AVDiar** 的标注／提示及 **AVSM** 的数据划分／乱序音频生成与评估脚本，不能据已有 MCQ 文件补造。
两者都是 **Open-Ended、非 MCQA**：AVDiar 涉及 260 个多说话人视频，要求转写指定视觉人物的讲话，
指标为 **DWER ↓**；AVSM 要恢复四段乱序音频的时间顺序，指标为 **Pair / Full ↑**。
这些指标不能混入本任务的四选一准确率；公开的人类 MCQA 子集即上述 1,734 题。

## 本地数据与运行

```text
${OMNISPEED_DATA_ROOT}/AVUTBenchmark/
├── AV_Human_data.json
├── AV_Gemini_data.json       # 仅可选 Gemini / Full 需要
├── <id>.mp4                 # HF 根目录中的 AV-Human 视频
└── <domain>/<id>.mp4         # AV-Gemini 视频
```

AV-Human JSON 的 `video_path` 是 `data/<id>.mp4`，但 HF 视频实际位于根目录。
解析顺序固定为 `root/relative`、`root/basename`、`root/videos/relative`、
`root/videos/basename`、`root/data/basename`。`AVUTBENCH_VIDEO_DIR` 可覆盖媒体根目录，
标注仍从 data_dir 读取。缺失／空视频抛异常，由运行入口保留题目、记录空回答并计错。
不会自动下载、跳题或退化为纯文本输入。

```bash
export OMNISPEED_DATA_ROOT=/path/to/lmms_eval_datasets
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -m lmms_eval.tasks.omnispeed_avutbench.run \
  --model qwen2_5_omni \
  --model_args pretrained=/path/to/Qwen2.5-Omni-7B,use_audio_in_video=True \
  --tasks Omnispeed-AVUTBench \
  --batch_size 1 --log_samples \
  --output_path ./outputs/omnispeed_avutbench
```

运行入口支持 `qwen2_5_omni` / `qwen3_omni` 及各自 `_chat` 名称；`omnispeed` 和
`omnispeed_vlm` 仍经原注册工厂加载，保留 `base_model`、`recipe` 等插件参数。
具有 `use_audio_in_video` 属性的后端默认启用音频，包括 OmniSpeed 内层模型；显式 False
会报错，只有 `ALLOW_VISUAL_ONLY=1` 才允许单独的视觉消融。音频是主榜协议要求，论文 §5.1
明确给音视频模型输入带音频的视频。入口检查 Omni 的 `video_kwargs.max_frames` 和
`max_num_frames`，拒绝不超过 16 帧的截断。

### 音轨与子集处理

2026-12-10 对 Pro6000x2 官方原始数据的逐视频音轨检查确认：`AV_Human` 的 **691/691** 个视频均带音频；
`AV_Gemini_data.json` 的 1,964 个视频中，1,962 个带音频，以下两个有效视频没有音轨，共涉及 **10 题**：

- `meeting/VdbfIqFo1UY_430s_492s.mp4`：4 题。
- `meeting/12ldE_DDDoE_3906s_4015s.mp4`：6 题。

启用音频的共享 Omni 适配器遇到无音轨容器时，会记录警告并自动以视觉输入推理该样本，
无需设置 `ALLOW_VISUAL_ONLY=1`；所有带音轨视频仍强制使用 `use_audio_in_video=True`。
这两段静音视频按原始 `meeting/<id>.mp4` 路径读取，不删题、不改变 Gemini／Full 的分母，
也不影响全部带音频的 AV-Human 主榜子集。

入口先完整提交请求列表，保留聚类、批处理和前缀 KV 复用；整批抛出普通异常时才逐题隔离，
失败输出 `""` 并尝试写入响应缓存。Ctrl-C / SystemExit 仍会退出。
YAML 的 `cluster_key: video_path` 用于同视频分组。要获得上述策略，使用本目录 `run.py`；
单独加载 YAML 不会自动执行 metadata 中的 runner。

## 计分与验证

严格解析完整字母、答案标签、boxed、Markdown、明确答案前缀或唯一的完整选项文本，
不会从 `A dog is barking`、`a cat`、`A or B` 或 `C/D` 猜字母。
完整 think 块忽略；未闭合 think 无效。空白选项 `QA_id=455 option_C=" "` 原样保留，
只有明确选择 C 才可能计对，空回答不能匹配此选项。
AV-Gemini 原始第 3632 行（从 0 计数）`QA_id=4357` 的 `question=" "` 也原样保留，
保持 9,874 题分母；该例外仅匹配此 ID、`Audio Character Matching` 类型及
`education/gNHwa4Gbtno.mp4` 路径，其余空白问题仍被拒绝，不补写或推测缺失题干。
金标单独归一化：去除两端空白；`QA_id=11151 answer="1"` 匹配 option_A；
Gemini 的 `A、C、D`、`best help`、`27` 三个不可恢复金标保留分母、计零分并记 invalid_gold。

结构化指标包括 accuracy、invalid_response_rate 及六类准确率，均为 0–100%。
每题仅向所属任务指标发射记录，使该指标的 bootstrap stderr 只使用该类样本；
总准确率另记录每种 task_code、video_type 的准确率与无效金标数。

```bash
python -m pytest -q -p no:cacheprovider lmms_eval/tasks/omnispeed_avutbench/test_avutbench.py
# 可选：检查官方全部 11,608 条标注（目录内含两个原始 JSON）
AVUT_OFFICIAL_DATA_DIR=/path/to/AVUTBenchmark \
  python -m pytest -q -p no:cacheprovider lmms_eval/tasks/omnispeed_avutbench/test_avutbench.py
```

测试覆盖官方异常标注、媒体查找优先级、TaskManager 实际加载、分组注册、指标隔离、
音频策略、OmniSpeed 工厂透传、16 帧保护、批处理和失败分母；不加载模型权重或验证 GPU 分数。
两个静音 AV-Gemini 路径分别验证 `doc_to_visual`／`doc_to_messages` 的媒体解析，
全量标注检查确认其 4／6 题计数；这些路径测试不解码音轨，视觉回退行为由共享适配器测试覆盖。
