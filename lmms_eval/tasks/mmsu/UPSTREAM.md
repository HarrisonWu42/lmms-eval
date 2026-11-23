# Upstream MMSU

The three task files are preserved from EvolvingLMMs-Lab/lmms-eval commit
`31e9968e7c8a1c58d469f5ad497f4c8d52425927`.
Source: https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/31e9968e7c8a1c58d469f5ad497f4c8d52425927/lmms_eval/tasks/mmsu

This keeps the upstream Hugging Face dataset identifier, audio interface and
random fallback on unparseable answers. It is a reference task, not the LMU
OmniSpeed protocol. The shared `extract_final_mcq_answer` dependency was already
preserved at this same upstream commit for the original MMAU task.
