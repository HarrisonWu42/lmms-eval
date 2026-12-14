# Omnispeed-VideoMME

本任务评测 Video-MME 的 **w/ Audio, w/o Subtitles** 设置：本地 test split、零样本、原生视频和音轨、无字幕。
提示词采用 [官方 Video-MME](https://github.com/BradyFU/Video-MME) 的无字幕模板，
最后一行固定为 `The best answer is:`，不会读取 `.srt` 或注入字幕字段。

## Qwen2.5-Omni 参数与依据

Video-MME 原论文未给出 Qwen2.5-Omni 的视频参数。[本地入口](run.py) 默认采用
[SEATS full_tokens 的抽帧脚本](https://github.com/xxayt/SEATS/blob/1e881a937ab2ca3eeed5b01caeef24b4db84d4d8/scripts/base/eval_qwen2_5_omni_zip.sh#L64-L96)和[像素配置](https://github.com/xxayt/SEATS/blob/1e881a937ab2ca3eeed5b01caeef24b4db84d4d8/lmms-eval/lmms_eval/models/simple/qwen2_5_omni_zip.py#L55-L59)。
[本地 YAML](omnispeed_videomme.yaml) 的生成上限也与 [SEATS Video-MME YAML](https://github.com/xxayt/SEATS/blob/1e881a937ab2ca3eeed5b01caeef24b4db84d4d8/lmms-eval/lmms_eval/tasks/videomme/videomme.yaml#L14-L19) 一致。

| 参数 | 当前设置 | 对照与影响 |
| --- | --- | --- |
| 抽帧 | `fps=2,max_num_frames=768` | 与 SEATS 一致。超过约 384 秒后全片均匀取帧，TMRoPE 使用实际 FPS |
| 动态分辨率 | `min_pixels=100352,max_pixels=112896` | 每帧 128–144 × 28² 的目标范围，宽高按 28 对齐 |
| 整段视觉预算 | `total_pixels=19267584` | 每条视频显式传入 24,576 × 28²，最小面积保护和取整可能使视觉 token 超过 24,576 |
| 音频 | `use_audio_in_video=True` | 保留完整音轨，无字幕。默认动态填充，超过 300 秒仍继续处理 |
| 生成 | 贪心，**`max_new_tokens=16`** | 上限与 SEATS 一致，沿用本地提示词和计分规则 |
| 输入预算 | **32,752** 个 token | 32,768 减去 16，含文本、音视频及特殊标记。默认超限告警，不自动截断 |

[共享适配器](../../models/simple/qwen2_5_omni.py) 将生成上限同步到 `thinker_max_new_tokens`。
即使限制了视频帧数，30 分钟音频仍约占 45,000 个 token。建议分别报告各时长的无效回答率。

## 数据与运行

```text
${OMNISPEED_DATA_ROOT}/Video-MME/
├── videomme/test-*.parquet
└── data/<videoID>.mp4
```

视频还可位于 `video/`、`videomme/data/` 或根目录，支持 `.mp4`、`.MP4`、`.mkv`；
`VIDEOMME_VIDEO_DIR` 可覆盖视频根目录。标注顺序与答案不变，不自动下载媒体。
需要已安装 lmms-eval/Qwen Omni 依赖的 Python 3.10+ 环境，以及 ffprobe 或 PyAV。

必须通过任务 runner 运行，保证使用 chat 适配器与强制音频政策：

```bash
export OMNISPEED_DATA_ROOT=/path/to/lmms_eval_datasets
python -m lmms_eval.tasks.omnispeed_videomme.run \
  --model qwen2_5_omni \
  --model_args pretrained=Qwen/Qwen2.5-Omni-7B,use_audio_in_video=True,fps=2,max_num_frames=768,min_pixels=100352,max_pixels=112896,total_pixels=19267584 \
  --tasks Omnispeed-VideoMME --batch_size 1 \
  --log_samples --output_path ./outputs/videomme
```

先用 `--limit 2` 检查真实推理。也支持 `qwen3_omni` 与两种 Qwen 名称的 `_chat` 别名。
`--model omnispeed` / `omnispeed_vlm` 透传原注册器，模型参数指定
`base_model=qwen2_5_omni,pretrained=Qwen/Qwen2.5-Omni-7B,use_audio_in_video=True` 后，
OmniSpeed 内部的 Qwen 模型仍使用此任务的设置。

runner 强制 `use_audio_in_video=True`，拒绝显式 False/0/no 和 `use_custom_video_loader=True`，
要求 `batch_size=1`。每个视频先通过缓存 ffprobe 验证音轨，必要时用自动关闭容器的 PyAV 回退。
缺音轨会记录明确错误并将该题记为 `""`，不会静默关闭音频。
Qwen 原生路径保留音视频 TMRoPE；不继承 ChatMixin 的 16 帧、384×384 或 512×512 限制。

命令为便于记录显式列出五个视频参数。省略它们时 Qwen2.5-Omni 专用入口会补齐同样的值。
显式传入的值逐项优先。Qwen3-Omni 不自动采用这组视频参数，切换模型时请移除这些 Qwen2.5 参数。

## 计分与协议差异

默认使用 `temperature=0, top_p=1.0, num_beams=1, do_sample=False`。
解析接受唯一字母、boxed/Markdown、answer 标签、明确答案标记、带标签解释和完整选项文本；
截断选项前缀至少 12 字符且只能匹配该选项。普通单词中的 A–D、多选与未闭合思考标签均不计为答案。
`reasoning_tags: "none"` 保证解析器看到原始回复，不使用外部 LLM judge。

与参考 `eval_your_results.py` 的宽泛字母搜索和跳过空解析不同，本实现把空输出、无效输出、
解码/OOM 等普通逐题错误均计错并留在分母，报告 `invalid_response_rate`；KeyboardInterrupt/SystemExit 仍传播。
总分与 short/medium/long 均为按题数加权的百分比；每题只发出所属时长的指标，
因此每个时长的 CLT/聚类标准误只使用自己的题目，`cluster_key: videoID` 保留三题一视频的相关性。
只跑少量题时不会给未评测时长制造 0 分。日志另外给出精确 domain/sub_category/task_type 统计。

此音视频设置与 Qwen README 中纯视频、无字幕的基线不是同一输入模态，应明确标注。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
  lmms_eval/tasks/omnispeed_videomme/test_videomme.py
```

测试覆盖官方完整提示词、解析正反例、S/M/L 指标与真实框架标准误隔离、分类统计、音频探测与资源释放、
runner 媒体预算/错误政策/OmniSpeed 透传，以及真实 TaskManager、本地 parquet 与合成 MP4。
不下载权重，不修改原始数据；CPU 测试通过不等于已完成 GPU 推理或基准准确率复现。
