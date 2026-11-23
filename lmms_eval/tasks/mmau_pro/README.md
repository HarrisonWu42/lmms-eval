# MMAU-Pro

`mmau_pro` and `mmau_pro_test_mini` use the same prompt and three-part evaluation
implementation. Generation runs first; Qwen Judge and NV-Embed then run locally,
sequentially in worker processes. Generated answers are saved before judge loading.

## Data and model configuration

- Set `OMNISPEED_DATA_ROOT` to your local dataset parent directory.
- Full Test uses `${OMNISPEED_DATA_ROOT}/MMAU-Pro` (`test.parquet` split).
- Mini uses `${OMNISPEED_DATA_ROOT}/MMAU-PRO-mini` (`test_mini.parquet` split).
- Relative `audio_path` entries resolve against the effective top-level directory.
  Mini inherits evaluator and prompt settings, but not Full Test's audio root.
- The shared template keeps `evaluator_local_files_only: true`. Set the following
  variables to existing local checkpoints; missing models produce an error
  instead of being downloaded:

```bash
export MMAU_PRO_QWEN_JUDGE_MODEL=/absolute/path/to/Qwen2.5-7B-Instruct
export MMAU_PRO_NVEMBED_MODEL=/absolute/path/to/NV-Embed-v2
export MMAU_PRO_EVALUATOR_LOCAL_FILES_ONLY=true
```

`MMAU_PRO_EVALUATOR_LOCAL_FILES_ONLY` overrides the YAML offline-loading setting.
NV-Embed-v2 is licensed under **CC BY-NC 4.0**, for non-commercial use only.
Listing tasks does not require `OMNISPEED_DATA_ROOT`; loading these tasks does.

Evaluator device, dtype, generation settings and offline loading are configured
under `lmms_eval_specific_kwargs.default` in `_default_template_yaml`.
Configuring paths does not change prompts, generation parameters or scoring.

For standalone audio-adapter calls, pass `dataset_path` explicitly, or provide
it in `lmms_eval_specific_kwargs`; the task dispatcher supplies it automatically.

## Platform integration

The aggregation callback releases the completed generation model before loading
evaluators, including OmniSpeed's nested runtime. This is required memory
management, not a scoring operation. Upstream benchmark attribution and evaluator
behavior are retained in `utils.py`.
