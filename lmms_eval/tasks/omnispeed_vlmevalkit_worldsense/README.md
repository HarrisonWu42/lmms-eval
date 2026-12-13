# Omnispeed-VLMEvalKit-WorldSense

独立任务 `Omnispeed-VLMEvalKit-WorldSense`，加载原始 WorldSense 全量题目，使用音视频、无字幕、零样本贪心生成。
实现参考 [WorldSense 官方评测说明](https://github.com/JaaackHongggg/WorldSense#-evaluation-pipeline)、
[VLMEvalKit WorldSense](https://github.com/open-compass/VLMEvalKit/blob/main/vlmeval/dataset/worldsense.py)
及论文 Sec. 4.1 / Appendix C；原始标注按插入顺序展开，视频域与任务域分别保留。

## 默认原生音视频与可选 32 帧模式

默认 `media_mode: video` 将消息排列为 `[SYSTEM_PROMPT, video, post_prompt]`。
`run.py` 强制原生视频启用 `use_audio_in_video=True`，沿用 Qwen Omni 的音视频 TMRoPE 对齐路径。
视频必须存在、非空且含音轨；音轨使用缓存的 ffprobe 检查，ffprobe 不可用或失败时使用会关闭容器的 PyAV。
提示词与 VLMEvalKit 保持一致，三选一写 `(A, B, or C)`，四选一写 `(A, B, C, or D)`，以 `Answer: ` 结尾。
不读取字幕、caption 或金标准答案作为输入。

`media_mode: frames_audio` 对齐 VLMEvalKit 的非 video-LLM 帧采样模式：默认 32 帧，索引为
`int(i * total_frames / (frame_num + 1))`，优先使用 `decord.VideoReader.get_batch()`，
未安装 decord 时使用 OpenCV；FFmpeg 提取完整第一条音轨，转为 16 kHz mono float32。
消息排列为 `[SYSTEM_PROMPT, images..., audio, post_prompt]`，不生成 WAV/JPG 侧写文件。
该模式使用独立音频和图像，**不具备原生视频的音视频 TMRoPE 时间对齐**，应单独报告，不能混同论文分数。

runner 清除 ChatMixin 隐含的 16 帧、384×384 视频上限和 512×512 图像上限。
仅显式 `fps`、`max_num_frames`、`max_pixels`、`min_pixels` 覆盖 Qwen 官方预处理默认值；
传入帧数或像素预算后应随结果报告配置。禁止自定义视频加载器，要求 `batch_size=1`。

## 数据与运行

```text
${OMNISPEED_DATA_ROOT}/WorldSense/
├── worldsense_qa.json
└── videos/<video_id>.mp4
```

需要已配置的 lmms-eval 环境（Python 3.10+、datasets、Qwen Omni 依赖），以及 ffprobe 或 PyAV。
`frames_audio` 另外需要 FFmpeg、NumPy、Pillow 与 decord 或 OpenCV。
HF `text` loader 用 `sample_by: document` 读取完整嵌套 JSON，无需转换原始文件。
`dataset_kwargs.data_dir` 决定标注与媒体根目录，保存在每条记录中。

在 lmms-eval 根目录执行：

```bash
export OMNISPEED_DATA_ROOT=/path/to/lmms_eval_datasets
python -m lmms_eval.tasks.omnispeed_vlmevalkit_worldsense.run \
  --model qwen2_5_omni \
  --model_args pretrained=Qwen/Qwen2.5-Omni-7B,use_audio_in_video=True \
  --tasks Omnispeed-VLMEvalKit-WorldSense --batch_size 1 \
  --log_samples --output_path ./outputs/worldsense
```

先用 `--limit 2` 检查实际模型。可替换为 `--model qwen3_omni` 与相应权重；
runner 也兼容两个 Qwen 名称的 `_chat` 别名。`omnispeed` / `omnispeed_vlm` 透传原注册器，
例如 `--model omnispeed --model_args base_model=qwen2_5_omni,pretrained=Qwen/Qwen2.5-Omni-7B,use_audio_in_video=True`，
其内部 Qwen 模型仍使用任务 runner。注册器补丁仅在该 CLI 调用期间生效。

32 帧独立音频运行时，把模型参数改为：

```text
pretrained=Qwen/Qwen2.5-Omni-7B,media_mode=frames_audio,frame_num=32,use_audio_in_video=False
```

也可在任务 YAML 的 `lmms_eval_specific_kwargs.default` 中设置 `media_mode: frames_audio` 与 `frame_num: 32`，
此时省略模型端 `use_audio_in_video`，runner 按实际消息识别独立音频。
模型端 `media_mode` / `frame_num` 为显式覆盖；仅传 `frame_num` 时仍以原生 `video` 为默认。
`frames_audio` 不支持 simple 视觉接口，必须使用此 chat runner。

## 计分与失败策略

生成参数固定为 `max_new_tokens=32, temperature=0, top_p=1.0, num_beams=1, do_sample=False`；
runner 拒绝非贪心请求。解析接受字母、括号、Markdown、boxed、明确的最终答案、带标签解释及唯一完整选项文本。
不会从普通单词中提取 A–D，也不调用外部 judge；歧义、多选、越界与未闭合 `<think>` 均无效。
每题解码、音轨缺失或推理异常会记录错误日志并产生 `""`，计错且保留在分母；中断与退出信号继续向上传播。
构造参数和非法标注在相应入口报错，不会静默改成纯视觉评测。

`accuracy` / `invalid_response_rate` 均为 0–100。逐题记录包含 `video`，通过 `cluster_key: video`
计算聚类标准误；`reasoning_tags: "none"` 保留原始回复，交给解析器检查 reasoning 标签。
按时长、视频域、子域、任务域、任务类型、音频类别统计；多标签音频不重复计入总分。
原标注 `audio_class=[]` 的题目仍参与总分和其他维度，音轨存在性独立检查。

## 验证

```bash
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q -p no:cacheprovider \
  lmms_eval/tasks/omnispeed_vlmevalkit_worldsense/test_worldsense.py
```

覆盖答案格式与歧义、提示词顺序、原生视频/32 帧音频、真实合成媒体、decord 索引、缓存音轨检查、
TaskManager/本地 JSON 加载、runner 参数与注册器作用域、异常保留分母。
这些是 CPU 协议测试，不代表已完成 GPU 推理或论文准确率复现。
