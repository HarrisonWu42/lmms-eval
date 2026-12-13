from typing import List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from moviepy import VideoFileClip
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.load_video import read_video
from lmms_eval.models.model_utils.qwen_omni_preprocess import (
    call_omni_processor,
    check_video_has_audio,
    compute_sampled_fps,
    get_image_patch_size,
    is_video_path,
    move_inputs_to_device,
    normalize_audio_waveform,
    normalize_optional_float,
    normalize_use_audio_in_video,
    normalize_video_fps_list,
    prepare_custom_video_tensor,
    probe_video_duration,
    resolve_use_audio_in_video,
    strip_file_scheme,
    warn_if_long_context_or_eager,
)

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; Please install it via `pip install qwen-omni-utils[decord]`")


@register_model("qwen2_5_omni")
class Qwen2_5_Omni(lmms):
    """
    Qwen2.5-Omni-7B
    "https://huggingface.co/Qwen/Qwen2.5-Omni-7B"

    For better performance, please visit the Qwen-Omni repo to get the latest system prompt based on your running tasks.
    https://github.com/QwenLM/Qwen2.5-Omni/tree/main/cookbooks
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen2.5-Omni-7B",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache=True,
        attn_implementation: Optional[str] = "eager",
        max_num_frames: int = 768,
        use_custom_video_loader: Optional[bool] = False,
        use_audio_in_video: Optional[bool] = None,
        fps: Optional[float] = None,
        max_image_size: Optional[int] = None,  # Only applicable if use_custom_video_loader is True
        max_audio_seconds: Optional[float] = None,
        system_prompt: str = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
        **kwargs,
    ) -> None:
        super().__init__()
        # Do not use kwargs for now
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"

        use_audio_in_video = normalize_use_audio_in_video(use_audio_in_video)

        self.use_custom_video_loader = use_custom_video_loader
        self.use_audio_in_video = use_audio_in_video
        self.fps = normalize_optional_float(fps, name="fps")
        self.max_audio_seconds = normalize_optional_float(max_audio_seconds, name="max_audio_seconds")
        self.attn_implementation = attn_implementation
        # if self.fps and not self.use_custom_video_loader:
        #     raise ValueError("FPS is only applicable if use_custom_video_loader is True")
        self.max_image_size = max_image_size
        if self.max_image_size and not self.use_custom_video_loader:
            raise ValueError("max_image_size is only applicable if use_custom_video_loader is True")

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"
        elif accelerator.num_processes == 1 and device_map == "auto":
            self._device = torch.device(device)
            self.device_map = device_map
        else:
            self._device = torch.device(f"cuda:{accelerator.local_process_index}")
            self.device_map = f"cuda:{accelerator.local_process_index}"

        Qwen2_5OmniForConditionalGeneration._tp_plan = [] if Qwen2_5OmniForConditionalGeneration._tp_plan is None else Qwen2_5OmniForConditionalGeneration._tp_plan
        self._model = Qwen2_5OmniForConditionalGeneration.from_pretrained(pretrained, torch_dtype="auto", device_map=self.device_map, attn_implementation=attn_implementation).eval()
        self.processor = Qwen2_5OmniProcessor.from_pretrained(pretrained)
        self.max_num_frames = max_num_frames
        self._tokenizer = self.processor.tokenizer

        self._config = self.model.config
        self.batch_size_per_gpu = int(batch_size)
        self.use_cache = use_cache
        self._model.disable_talker()
        self.system_prompt = system_prompt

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
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self._rank = 0
            self._world_size = 1

    @property
    def config(self):
        # return the associated transformers.AutoConfig for the given pretrained model.
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        # returns the model, unwrapping it if using Accelerate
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
        raise NotImplementedError("Loglikelihood is not implemented for Qwen2.5_Omni")

    def flatten(self, input):
        new_list = []
        for i in input:
            for j in i:
                new_list.append(j)
        return new_list

    def resample_audio(self, audio: np.ndarray, current_sample_rate: int):
        """Convert audio to 1D mono float32 at 16kHz with optional explicit max_audio_seconds."""
        return normalize_audio_waveform(
            audio,
            int(current_sample_rate),
            target_sample_rate=16000,
            max_audio_seconds=getattr(self, "max_audio_seconds", None),
            logger=eval_logger,
        )

    def _check_if_video_has_audio(self, video_path):
        def _moviepy_check(path: str) -> bool:
            with VideoFileClip(path) as clip:
                return clip.audio is not None

        return check_video_has_audio(video_path, fallback_checker=_moviepy_check)

    def _normalize_doc_visuals(self, raw_visuals) -> list:
        if raw_visuals is None:
            return []
        if isinstance(raw_visuals, (list, tuple)):
            items = []
            for v in raw_visuals:
                if v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    items.extend(x for x in v if x is not None)
                else:
                    items.append(v)
            return items
        return [raw_visuals]

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            toks = self.tokenizer.encode(x[0])
            return -len(toks), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        patch_size = get_image_patch_size(self.processor, default=14)
        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            visuals_per_doc = [
                self._normalize_doc_visuals(doc_to_visual[idx](self.task_dict[t][s][ids]))
                for idx, (ids, t, s) in enumerate(zip(doc_id, task, split))
            ]

            gen_kwargs = dict(all_gen_kwargs[0])
            until = [self.tokenizer.decode(self.eot_token_id)]
            if "until" in gen_kwargs:
                until = gen_kwargs.pop("until")
                if isinstance(until, str):
                    until = [until]
                elif not isinstance(until, list):
                    raise ValueError(f"Expected `gen_kwargs['until']` to be of type Union[str,list] but got {type(until)}")

            gen_kwargs.setdefault("max_new_tokens", 4096)
            gen_kwargs.setdefault("temperature", 0)
            gen_kwargs.setdefault("top_p", None)
            gen_kwargs.setdefault("num_beams", 1)

            # Build one independent conversation per sample and resolve per-sample `use_audio_in_video`.
            sample_records = []
            for idx, (context, doc_items) in enumerate(zip(contexts, visuals_per_doc)):
                request_system_prompt = self.system_prompt
                if doc_items and isinstance(doc_items[0], dict):
                    request_system_prompt = doc_items[0].get("system_prompt", request_system_prompt)
                conv = [{"role": "system", "content": [{"type": "text", "text": request_system_prompt}]}]
                user_content = []
                video_sources = []
                custom_videos = []
                for item in doc_items:
                    if is_video_path(item):
                        video_sources.append(item)
                        if self.use_custom_video_loader:
                            clean_path = strip_file_scheme(item)
                            even_max_frames = max(2, (int(self.max_num_frames) // 2) * 2) if int(self.max_num_frames) >= 2 else int(self.max_num_frames)
                            frames = read_video(clean_path, num_frm=even_max_frames, fps=self.fps)
                            duration_sec = probe_video_duration(clean_path)
                            sampled_fps = compute_sampled_fps(len(frames), duration_sec, fallback_fps=self.fps)
                            vid_tensor = prepare_custom_video_tensor(frames, patch_size=patch_size)
                            custom_videos.append((item, vid_tensor, sampled_fps))
                            user_content.append({"type": "video", "video": item})
                        else:
                            video_ele = {"type": "video", "video": item, "max_frames": self.max_num_frames}
                            if self.fps is not None:
                                video_ele["fps"] = self.fps
                            user_content.append(video_ele)
                    elif isinstance(item, Image.Image):
                        user_content.append({"type": "image", "image": item})
                    elif isinstance(item, dict):
                        audio = self.resample_audio(item["array"], item["sampling_rate"])
                        user_content.append({"type": "audio", "audio": audio})
                    else:
                        raise ValueError(f"Unknown visual type: {type(item)}")
                user_content.append({"type": "text", "text": context})
                conv.append({"role": "user", "content": user_content})
                sample_use_audio = resolve_use_audio_in_video(
                    self.use_audio_in_video,
                    video_sources,
                    has_audio_fn=self._check_if_video_has_audio,
                    logger=eval_logger,
                )
                sample_records.append((idx, context, conv, sample_use_audio, custom_videos))

            # Group into micro-batches sharing the same `use_audio_in_video` (and custom-loader status).
            chunk_answers = [""] * len(sample_records)
            micro_batches: list[list] = []
            for rec in sample_records:
                if (
                    micro_batches
                    and micro_batches[-1][0][3] == rec[3]
                    and bool(micro_batches[-1][0][4]) == bool(rec[4])
                ):
                    micro_batches[-1].append(rec)
                else:
                    micro_batches.append([rec])

            pad_token_id = self.tokenizer.pad_token_id
            for mb in micro_batches:
                mb_indices = [r[0] for r in mb]
                mb_contexts = [r[1] for r in mb]
                mb_convs = [r[2] for r in mb]
                mb_use_audio = mb[0][3]
                has_custom_vid = any(bool(r[4]) for r in mb)

                texts = self.processor.apply_chat_template(mb_convs, add_generation_prompt=True, tokenize=False)
                if has_custom_vid:
                    # Bypass qwen_omni_utils.fetch_video frame-list bug and process_audio_info list crash:
                    # load images/standalone audios cleanly, inject resized custom tensors & real FPS, and
                    # extract video audio tracks directly from original video paths when `mb_use_audio=True`.
                    no_vid_convs = [
                        [
                            {
                                "role": m["role"],
                                "content": [
                                    e for e in m["content"] if not (isinstance(e, dict) and e.get("type") == "video")
                                ],
                            }
                            for m in conv
                        ]
                        for conv in mb_convs
                    ]
                    _, images, _, _ = process_mm_info(
                        no_vid_convs,
                        use_audio_in_video=False,
                        return_video_kwargs=True,
                        image_patch_size=patch_size,
                    )
                    videos = []
                    video_fps_list = []
                    audios_ordered = []
                    for rec in mb:
                        c_iter = iter(rec[4])
                        for m in rec[2]:
                            for e in m["content"]:
                                if isinstance(e, dict) and e.get("type") == "audio":
                                    audios_ordered.append(e["audio"])
                                elif isinstance(e, dict) and e.get("type") == "video":
                                    v_path, v_tensor, v_fps = next(c_iter)
                                    videos.append(v_tensor)
                                    video_fps_list.append(v_fps)
                                    if mb_use_audio:
                                        wav, _ = librosa.load(strip_file_scheme(v_path), sr=16000)
                                        audios_ordered.append(np.asarray(wav, dtype=np.float32))
                    audios = audios_ordered if audios_ordered else None
                else:
                    audios, images, videos, video_kwargs = process_mm_info(
                        mb_convs,
                        use_audio_in_video=mb_use_audio,
                        return_video_kwargs=True,
                        image_patch_size=patch_size,
                    )
                    video_fps_list = normalize_video_fps_list(video_kwargs)

                inputs = call_omni_processor(
                    self.processor,
                    text=texts,
                    audios=audios,
                    images=images,
                    videos=videos,
                    use_audio_in_video=mb_use_audio,
                    video_fps_list=video_fps_list,
                    do_resize=False,
                    max_audio_seconds=getattr(self, "max_audio_seconds", None),
                    is_qwen3=False,
                    logger=eval_logger,
                )
                warn_if_long_context_or_eager(
                    inputs,
                    self.config,
                    attn_implementation=getattr(self, "attn_implementation", None),
                    is_qwen3=False,
                    max_new_tokens=gen_kwargs["max_new_tokens"],
                    logger=eval_logger,
                )
                target_device = "cuda" if self.device_map == "auto" else self.model.device
                inputs = move_inputs_to_device(inputs, target_device, self.model.dtype)

                try:
                    cont = self.model.generate(
                        **inputs,
                        return_audio=False,
                        eos_token_id=self.tokenizer.eos_token_id,
                        pad_token_id=pad_token_id,
                        do_sample=True if gen_kwargs["temperature"] > 0 else False,
                        temperature=gen_kwargs["temperature"],
                        top_p=gen_kwargs["top_p"],
                        num_beams=gen_kwargs["num_beams"],
                        max_new_tokens=gen_kwargs["max_new_tokens"],
                        use_cache=self.use_cache,
                        use_audio_in_video=mb_use_audio,
                        thinker_do_sample=False,
                    )
                    if isinstance(cont, tuple):
                        cont = cont[0]
                except Exception as e:
                    eval_logger.error(f"Error {e} in generating")
                    for idx_c in mb_indices:
                        chunk_answers[idx_c] = ""
                    continue

                generated_ids_trimmed = [out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, cont)]
                answers = self.processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for idx_c, ans in zip(mb_indices, answers):
                    chunk_answers[idx_c] = ans

            for ans, context in zip(chunk_answers, contexts):
                res.append(ans)
                self.cache_hook.add_partial("generate_until", (context, gen_kwargs), ans)
                pbar.update(1)

        res = re_ords.get_original(res)
        pbar.close()
        return res

    def generate_until_multi_round(self, requests) -> List[str]:
        raise NotImplementedError("TODO: Implement multi-round generation")
