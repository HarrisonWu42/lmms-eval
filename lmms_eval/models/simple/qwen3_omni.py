from typing import List, Optional, Tuple, Union

import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.qwen_omni_preprocess import normalize_optional_float, normalize_use_audio_in_video
from lmms_eval.models.simple.qwen2_5_omni import QwenOmniGeneration, _media_kwargs

try:
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
except ImportError:
    eval_logger.warning("Failed to import Qwen3OmniMoe classes; Please install transformers from source: pip install git+https://github.com/huggingface/transformers")

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; Please install it via `pip install qwen-omni-utils`")


@register_model("qwen3_omni")
class Qwen3_Omni(QwenOmniGeneration, lmms):
    """
    Qwen3-Omni-30B-A3B-Instruct
    https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
    """

    _qwen3_omni = True

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = "flash_attention_2",
        max_num_frames: Optional[int] = None,
        system_prompt: str = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
        use_audio_in_video: Optional[bool] = None,
        fps: Optional[float] = None,
        max_pixels: Optional[int] = None,
        min_pixels: Optional[int] = None,
        total_pixels: Optional[int] = None,
        max_audio_seconds: Optional[float] = None,
        context_policy: str = "warn",
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"
        if context_policy not in ("warn", "error"):
            raise ValueError("context_policy must be warn or error")
        self.context_policy = context_policy
        self.attn_implementation = attn_implementation
        self.max_audio_seconds = normalize_optional_float(max_audio_seconds, name="max_audio_seconds")
        fps = normalize_optional_float(fps, name="fps")
        self.use_audio_in_video = normalize_use_audio_in_video(use_audio_in_video)
        self.fps = fps
        self.video_kwargs, self.image_kwargs = _media_kwargs(fps, max_num_frames, max_pixels, min_pixels, total_pixels)

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(device)
            self.device_map = device_map

        model_kwargs = {
            "torch_dtype": "auto",
            "device_map": self.device_map,
        }
        if attn_implementation:
            model_kwargs["attn_implementation"] = attn_implementation

        self._model = Qwen3OmniMoeForConditionalGeneration.from_pretrained(pretrained, **model_kwargs).eval()
        self.processor = Qwen3OmniMoeProcessor.from_pretrained(pretrained)
        self.max_num_frames = max_num_frames
        self._tokenizer = self.processor.tokenizer

        self._config = self.model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self.system_prompt = system_prompt

        if hasattr(self._model, "disable_talker"):
            self._model.disable_talker()

        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            if accelerator.distributed_type == DistributedType.FSDP:
                self._model = accelerator.prepare(self.model)
            else:
                self._model = accelerator.prepare_model(self.model, evaluation_mode=True)
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        if hasattr(self, "accelerator"):
            return self.accelerator.unwrap_model(self._model)
        else:
            return self._model

    @property
    def eot_token_id(self):
        return self.tokenizer.eos_token_id

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for Qwen3_Omni")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)

        for chunk in chunks:
            answers = self._omni_chunk(chunk, self._simple_messages, process_mm_info, chunk[0][1])
            for request, answer in zip(chunk, answers, strict=True):
                context, gen_kwargs = request[:2]
                if answer is None:
                    answer = ""
                res.append(answer)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), answer)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
