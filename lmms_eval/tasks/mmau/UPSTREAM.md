# Pristine upstream MMAU

The five original task files are copied from EvolvingLMMs-Lab/lmms-eval at
`31e9968e7c8a1c58d469f5ad497f4c8d52425927` (2026-11-21 retrieval):
https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/31e9968e7c8a1c58d469f5ad497f4c8d52425927/lmms_eval/tasks/mmau

Dataset ID, prompt, generation settings, parser (including its random fallback),
metrics and exports are unchanged. This task uses the upstream Hugging Face
dataset, not the LMU-local dataset configuration.

Its matching upstream MCQ extractor is vendored as
`_task_utils/mmau_upstream_mcq_extract.py`. The existing shared `mcq_extract`
module re-exports the new final-answer entry point; its pre-existing
`extract_mcq_answer` implementation remains unchanged for other tasks.

The maintained experiment protocol is `mmau_omnispeed`; older local and
standalone official adapters are available only in Git history.
