# Omnispeed-VideoHolmes

独立 task：`Omnispeed-VideoHolmes`。适配作者的官方 Qwen 评估流程。
v2 按用户要求采用官方答案解析和逐题推理失败计错策略，保留官方解析器的已知误匹配。
原 `video_holmes` task 保持上游实现；本目录 `run.py` 提供异常边界和音频／帧数策略，
实际推理依赖套件中已对齐的共享模型适配器及运行脚本。

## Qwen2.5-Omni 参数与依据

[论文 Table 2](https://arxiv.org/html/2505.21374v1) 的 Qwen2.5-Omni-7B 使用 **32 帧**。
[本地入口](run.py) 默认开启音频，采用 [qwen-omni-utils 0.0.9](https://pypi.org/project/qwen-omni-utils/0.0.9/) 的原生视频采样。
两种设置应分开报告。下表假设 `MODEL_SEQ_LEN=128000`，且无额外媒体参数覆盖。

| 参数 | 本地 Omni 音视频设置 | 对照与影响 |
| --- | --- | --- |
| 抽帧 | `fps=2,max_num_frames=768` | 目标 2 FPS，最多 768 帧。5 分钟视频约取 600 帧，与论文的 32 帧差异明显 |
| 动态分辨率 | `min_pixels=100352,max_pixels=602112` | 宽高按 28 对齐。论文附录的 256 × 28² 出现在 QwenVL 段落，本任务未将其设为 Omni 上限 |
| 整段视觉预算 | `total_pixels=90316800` | 工具默认 115,200 × 28²，用于调整分辨率，实际 token 数随采样帧数与画幅变化 |
| 音频 | `use_audio_in_video=True` | 保留完整音轨，TMRoPE 使用实际采样 FPS。纯视觉消融另行报告 |
| [生成](omnispeed_video_holmes.yaml) | `max_new_tokens=1024,do_sample=True` | 温度 0.1，top-p 0.001，top-k 0 |
| 输入预算 | **31,744** 个 token | 32,768 减去 1,024，含文本、音视频及特殊标记。默认超限告警，不自动裁剪 |

## 官方对照与边界

来源：[TencentARC/Video-Holmes evaluate.py](https://github.com/TencentARC/Video-Holmes/blob/a360ad6362fb636833d9b8119a19df33ca1b4410/evaluate.py)，
固定提交 `a360ad6362fb636833d9b8119a19df33ca1b4410`。
数据：[官方测试集](https://huggingface.co/datasets/TencentARC/Video-Holmes/blob/main/test_Video-Holmes.json)。

| 项目 | 当前实现 |
| --- | --- |
| 数据 | 读取 `test_Video-Holmes.json`，逐题保留顺序、六个选项和标准答案；不混入训练集、不筛题。 |
| 提示词 | 与官方 `evaluate()` 的 `question_prompt` 一致，包括 `<think>`、`<answer>` 和 `A: …, B: …` 格式。 |
| 生成 | 官方 Qwen 分支的 `max_tokens=1024` 对应 `max_new_tokens=1024`；温度 0.1、top-p 0.001、启用采样；`top_k=0` 禁用额外 top-k 截断。 |
| 视频 | 传入同一题的视频路径和提示词；支持 HF 包的 `videos_cropped/` 及作者脚本的 `videos/`。 |
| 解析 | 大小写敏感地提取最后一个完整 `<answer>`，否则检查整个原始回答；先按 A-F 顺序匹配 `A `、`A:`、`[A` 等，再按 A-F 顺序匹配任意字母。无匹配返回 `WRONG`。 |
| 失败 | 媒体目录缺失时立即抛出 `MediaDirectoryNotFoundError`；目录存在时不预检查单个视频、不替换为空媒体。先整批推理，异常时才逐题隔离；逐题失败返回 `Wrong` 并尝试写入响应缓存，计错并继续，保留分母。 |
| 汇总 | 按题数计算总准确率和 SR/IMC/TCI/TA/MHR/PAR/CTI 七类准确率；额外报告无效回答率、`answer_tag_rate`，均为 0–100。每类指标只接收本类样本，保持 stderr 的样本范围正确。 |

## v1 → v2 的两个变更

| 输入或情况 | 原 v1 | 当前 v2／官方行为 |
| --- | --- | --- |
| `Answer: C` | C | A（官方宽泛搜索会匹配 Answer 中的 A） |
| `<answer>C. explanation</answer>` | 无效 | C |
| `<answer>C or D</answer>` | 无效 | C（不判断语义歧义） |
| `<think>A</think>`，没有答案标签 | 无效 | A（官方回退会检查整段文字） |
| 小写 `c` | C | `WRONG` |
| 空字符串 | 无效、计错 | `WRONG`、计错 |
| 现有媒体目录内的单个视频缺失、空或损坏 | task 预检查报错、中止 | 将路径交给模型，推理抛异常后记 `Wrong`、继续下一题 |

没有随机猜测，也没有纯文本回退。`WRONG` 是最终解析结果，官方异常路径的原始响应为 `Wrong`。
非字符串框架输出按 `Wrong` 处理；官方通常只产生字符串输出。

异常捕获属于**模型调用层**，单独的 YAML／`doc_to_visual` 无法控制共享 wrapper 是否抛异常。
因此要完整使用官方的失败计分策略，必须使用下方 `run.py` 入口；它仅为当前进程创建模型子类，
对该 task 先完整提交请求列表，保持 `cluster_key: "video ID"` 对应的视频分组、批处理和前缀 KV 复用；
仅整批失败后才逐题重试并捕获异常，成功响应保持不变。具有 `use_audio_in_video` 属性的模型默认启用音频，
也覆盖 `omnispeed` / `omnispeed_vlm` 委托的内层模型；模型与插件参数仍经原工厂透传。
Omni 后端的 `video_kwargs.max_frames` 或 `max_num_frames` 不得小于等于 16；
应使用模型原生视频默认值或显式指定大于 16 帧的预算，避免截断 1–5 分钟的视频。
YAML metadata 的 `runner` 指明本入口，但加载 YAML 不会自动执行该入口。
入口拒绝混入其他 task。直接使用普通 `python -m lmms_eval` 仍采用官方解析器，
但失败时是否继续取决于所选模型 wrapper，不能据此声称失败策略已经对齐。
与官方裸 `except` 的细微区别：运行入口允许 Ctrl-C／SystemExit 退出，不把用户中断记成错题。
整批调用或逐题重试中的 `MediaDirectoryNotFoundError` 也会向外抛出，避免把未准备好的媒体目录记成全部错题。

仍存在的框架差异：

- **模型后端及预处理仍由 lmms-eval 决定。** task 不固定所有模型的帧数、缩放、system prompt、
  tokenizer 或采样实现。官方 Qwen 脚本使用 vLLM；下面示例使用当前框架的 Transformers wrapper。
  YAML 参数相同不意味着采样序列或最终分数完全相同。不要把结果直接标为官方分数复现。
- 官方脚本读取历史输出后跳过已完成题目，其当次统计可能只覆盖新题；本 task 始终统计框架提交的
  全部结果。使用 `--limit` 时仅代表该子集，不是完整 benchmark 分数。

协议标识：`official_qwen_prompt_and_answer_parser_v2`。
`top_k=0` 对齐 vLLM 默认不限制 top-k 的语义，避免继承 Transformers 模型配置中的额外限制；
参见 [vLLM SamplingParams](https://docs.vllm.ai/en/latest/api/vllm/sampling_params/#vllm.sampling_params.SamplingParams.top_k)。

## 数据与运行

```text
${OMNISPEED_DATA_ROOT}/Video-Holmes/
├── test_Video-Holmes.json
└── videos_cropped/<video ID>.mp4
```

也可使用 `videos/`；`videos_cropped/` 目录存在时选用该目录，不逐文件切换目录。
`VIDEO_HOLMES_VIDEO_DIR` 可覆盖媒体位置，既接受包含 `videos_cropped/` 或 `videos/` 的父目录，
也接受解压后的 `videos_cropped/`（或 `videos/`）目录本身。覆盖路径先展开环境变量和 `~`，
然后依次选择其中的 `videos_cropped/`、`videos/`、覆盖目录本身；未展开的 `$` 或 URL 会被拒绝。
标注仍从 `${OMNISPEED_DATA_ROOT}/Video-Holmes/test_Video-Holmes.json` 读取。

如果默认数据目录只有未解压的 `videos.zip`，会立即抛出 `MediaDirectoryNotFoundError`，
提示将压缩包解压到可写目录并设置 `VIDEO_HOLMES_VIDEO_DIR`；缺少默认媒体目录或覆盖路径不存在时也立即失败，
不会将全部 1,837 题悄悄计为 0.0%。例如，共享数据目录只读时，可提前手动准备：

```bash
unzip "${OMNISPEED_DATA_ROOT}/Video-Holmes/videos.zip" -d /path/to/writable/Video-Holmes
export VIDEO_HOLMES_VIDEO_DIR=/path/to/writable/Video-Holmes
# 或直接指向视频目录：
export VIDEO_HOLMES_VIDEO_DIR=/path/to/writable/Video-Holmes/videos_cropped
```

该检查只针对目录。已存在目录内的单个缺失、空或损坏 `.mp4` 仍交给模型尝试，失败后记 `Wrong` 并保留分母。
本 task 不自动下载、不自动解压、不写入媒体目录。需提前准备好标注及视频。
HF 的 JSON/Dataset 缓存由现有框架配置管理。
依赖现有 lmms-eval 环境的 `datasets` 和 `loguru`；测试还需要 pytest、OpenCV 和 FFmpeg。

在 lmms-eval 根目录运行 Qwen2.5-Omni 音视频主榜。命令显式列出目标 FPS 和最大帧数，像素参数使用上表默认值。

```bash
export OMNISPEED_DATA_ROOT=/path/to/lmms_eval_datasets
python -m lmms_eval.tasks.omnispeed_video_holmes.run \
  --model qwen2_5_omni \
  --model_args pretrained=Qwen/Qwen2.5-Omni-7B,use_audio_in_video=True,fps=2,max_num_frames=768 \
  --tasks Omnispeed-VideoHolmes \
  --batch_size 1 \
  --log_samples \
  --output_path ./outputs/omnispeed_video_holmes
```

先加 `--limit 2` 验证实际模型推理。记录模型、库版本、帧采样、分辨率及种子，便于比较。
若评估 Qwen2.5-VL 纯视觉分支，改用 `--model qwen2_5_vl` 和
`--model_args pretrained=Qwen/Qwen2.5-VL-7B-Instruct,fps=2`。
[论文 Table 5(b)](https://arxiv.org/abs/2505.21374) 中启用音频使 Qwen2.5-Omni-7B 总分从
16.4% 提升至 24.4%，即 **+8.0 pts**。运行入口将 None／未指定的音频策略设为 True；
显式 False 或数值 0 默认报错。Omni 纯视觉消融需要设置 `ALLOW_VISUAL_ONLY=1` 并传入
`use_audio_in_video=False`。关闭音频不会改变采样帧数，若对照 Table 2 还需单独核对 32 帧设置。
共享模型适配器负责实际音视频解码及采样参数执行，需使用已对齐的后端版本。

逐题日志保留题目 ID、视频 ID、类别、标准答案、解析答案、得分、无效标记及 `has_answer_tag`。
指标记录同时保留 `video_id` 和与 YAML `cluster_key` 一致的 `video ID`，
使总准确率及七类准确率在有多个视频时均可计算 clustered stderr。
`answer_tag_rate` 统计完整且大小写敏感的 `<answer>...</answer>`，用于观察格式遵循情况，
不改变官方解析器对 `Answer: C` 等未标记文本的宽松匹配结果。
标注中的 `Explanation` 不进入处理后的 task 数据或模型提示词。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q \
  lmms_eval/tasks/omnispeed_video_holmes/test_video_holmes.py -p no:cacheprovider
```

默认不要求官方数据；完整标注检查会跳过。设置以下两个变量后可追加全量和提示词逐字对照：

```bash
export HOLMES_OFFICIAL_TEST_JSON=/path/to/test_Video-Holmes.json
export HOLMES_OFFICIAL_EVALUATE_PY=/path/to/pinned_official_evaluate.py
```

完整数据检查预期：1,837 题、270 个视频；SR 292、IMC 276、TCI 273、TA 200、
MHR 332、PAR 194、CTI 270。原始测试标注 SHA-256：
`8be8eb113638fccf884175f626668fa27774d46713cbf98a877129ceec2501a5`。

测试覆盖官方答案匹配次序、大小写、未闭合标签、思考内容回退、空回答、标注合法性、
分母与分类统计，以及真实 TaskManager/YAML/Dataset/ChatMessages/请求循环。
缺失、空和损坏视频使用实际 OpenCV 解码失败验证：返回 `Wrong`、保留分母、继续有效题。
媒体目录回归验证父目录／直接目录覆盖、变量展开、无效路径、未解压 `videos.zip` 的提示，
以及整批调用、逐题重试和实际 YAML／ChatMixin 请求循环中的 `MediaDirectoryNotFoundError` 传播。
YAML 回调采用完整模块路径导入，确保回调与运行入口共享同一个异常类型。
另验证运行入口的模型工厂包装在退出时恢复，成功响应不变，用户中断可退出。
设置官方源码路径后，额外对照官方原始解析代码测试 5,076 种回答。
完整 1,837 题继续检查提示词逐字一致、5,511 次正确答案格式及 1,837 次空回答计分。
这些是计分器和框架测试，不加载权重，不代表 processor、GPU 推理或论文分数已经验证。

当前回归覆盖还包括真实 TaskOutput 的总指标／七类 clustered stderr、False／数值 0 的音频守卫，
以及直接后端和 OmniSpeed 内层后端的帧数检查。2026-12-10，启用官方标注和官方解析对照，
AVUTBench 与 Video-Holmes 两个测试文件合计 `211 passed in 14.57s`，无跳过项。
共享适配器及运行脚本的对齐由套件独立验证。
