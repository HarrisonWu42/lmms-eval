from typing import List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from moviepy import VideoFileClip
from PIL import Image
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from lmms_eval.models.model_utils.qwen_omni_preprocess import (
    call_omni_processor,
    check_video_has_audio,
    get_image_patch_size,
    is_video_path,
    move_inputs_to_device,
    normalize_audio_waveform,
    normalize_optional_float,
    normalize_use_audio_in_video,
    normalize_video_fps_list,
    resolve_use_audio_in_video,
    warn_if_long_context_or_eager,
)

try:
    from transformers import Qwen3OmniMoeForConditionalGeneration, Qwen3OmniMoeProcessor
except ImportError:
    eval_logger.warning("Failed to import Qwen3OmniMoe classes; Please install transformers from source: pip install git+https://github.com/huggingface/transformers")

try:
    from qwen_omni_utils import process_mm_info
except ImportError:
    eval_logger.warning("Failed to import qwen_omni_utils; Please install it via `pip install qwen-omni-utils`")


@register_model("qwen3_omni")
class Qwen3_Omni(lmms):
    """
    Qwen3-Omni-30B-A3B-Instruct
    https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
    """

    def __init__(
        self,
        pretrained: str = "Qwen/Qwen3-Omni-30B-A3B-Instruct",
        device: Optional[str] = "cuda",
        device_map: Optional[str] = "auto",
        batch_size: Optional[Union[int, str]] = 1,
        use_cache: bool = True,
        attn_implementation: Optional[str] = "flash_attention_2",
        max_num_frames: int = 128,
        use_audio_in_video: Optional[bool] = None,
        fps: Optional[float] = None,
        max_audio_seconds: Optional[float] = None,
        system_prompt: str = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech.",
        **kwargs,
    ) -> None:
        super().__init__()
        assert kwargs == {}, f"Unexpected kwargs: {kwargs}"
        self.use_audio_in_video = normalize_use_audio_in_video(use_audio_in_video)
        self.fps = normalize_optional_float(fps, name="fps")
        self.max_audio_seconds = normalize_optional_float(max_audio_seconds, name="max_audio_seconds")
        self.attn_implementation = attn_implementation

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
            self._rank = self.accelerator.local_process_index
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

    def resample_audio(self, audio: np.ndarray, current_sample_rate: int) -> np.ndarray:
        """Convert audio to 1D mono float32 at 16kHz with optional explicit max_audio_seconds."""
        return normalize_audio_waveform(
            audio,
            int(current_sample_rate),
            target_sample_rate=16000,
            max_audio_seconds=getattr(self, "max_audio_seconds", None),
            logger=eval_logger,
        )

    def _decode_audio(self, audio_obj) -> dict:
        """Decode an AudioDecoder object or audio dict to a standard dict format."""
        if isinstance(audio_obj, dict) and "array" in audio_obj and "sampling_rate" in audio_obj:
            return audio_obj

        type_name = type(audio_obj).__name__
        if type_name != "AudioDecoder":
            raise ValueError(f"Unknown audio type: {type(audio_obj)}")

        try:
            return self._decode_audio_decoder(audio_obj)
        except Exception as e:
            raise ValueError(f"Failed to decode AudioDecoder object: {e}") from e

    def _decode_audio_decoder(self, audio_obj) -> dict:
        """Extract audio array and sampling rate from AudioDecoder object."""
        if hasattr(audio_obj, "get_all_samples"):
            decoded_audio = audio_obj.get_all_samples()
            audio_array = self._extract_audio_array(decoded_audio)
            sampling_rate = self._extract_sampling_rate(decoded_audio, audio_obj)
            return {"array": audio_array, "sampling_rate": sampling_rate}

        if hasattr(audio_obj, "decode"):
            decoded_audio = audio_obj.decode()
            if isinstance(decoded_audio, dict):
                return decoded_audio
            if hasattr(decoded_audio, "array") and hasattr(decoded_audio, "sampling_rate"):
                return {
                    "array": decoded_audio.array,
                    "sampling_rate": decoded_audio.sampling_rate,
                }

        if hasattr(audio_obj, "__call__"):
            decoded_audio = audio_obj()
            if isinstance(decoded_audio, dict):
                return decoded_audio
            if hasattr(decoded_audio, "array") and hasattr(decoded_audio, "sampling_rate"):
                return {
                    "array": decoded_audio.array,
                    "sampling_rate": decoded_audio.sampling_rate,
                }

        if hasattr(audio_obj, "array") and hasattr(audio_obj, "sampling_rate"):
            return {"array": audio_obj.array, "sampling_rate": audio_obj.sampling_rate}

        raise ValueError("Could not decode AudioDecoder object")

    def _extract_audio_array(self, decoded_audio):
        """Extract audio array from decoded audio object."""
        if hasattr(decoded_audio, "samples"):
            audio_array = decoded_audio.samples
        elif hasattr(decoded_audio, "array"):
            audio_array = decoded_audio.array
        elif hasattr(decoded_audio, "data"):
            audio_array = decoded_audio.data
        else:
            audio_array = decoded_audio

        # Convert tensor to numpy if needed
        if hasattr(audio_array, "cpu") and hasattr(audio_array, "numpy"):
            return audio_array.cpu().numpy()
        if hasattr(audio_array, "detach"):
            return audio_array.detach().cpu().numpy()
        if type(audio_array).__name__ == "Tensor":
            try:
                return audio_array.cpu().numpy()
            except Exception:
                return np.array(audio_array)
        return audio_array

    def _extract_sampling_rate(self, decoded_audio, audio_obj) -> int:
        """Extract sampling rate from decoded audio or audio object."""
        if hasattr(decoded_audio, "sample_rate"):
            return decoded_audio.sample_rate
        if hasattr(decoded_audio, "sampling_rate"):
            return decoded_audio.sampling_rate
        if hasattr(audio_obj, "metadata") and audio_obj.metadata:
            if hasattr(audio_obj.metadata, "sample_rate"):
                return audio_obj.metadata.sample_rate
            if isinstance(audio_obj.metadata, dict) and "sample_rate" in audio_obj.metadata:
                return audio_obj.metadata["sample_rate"]
        if hasattr(audio_obj, "_desired_sample_rate") and audio_obj._desired_sample_rate:
            return audio_obj._desired_sample_rate
        return 16000  # default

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
        patch_size = get_image_patch_size(self.processor, default=16)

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

            sample_records = []
            for idx, (context, doc_items) in enumerate(zip(contexts, visuals_per_doc)):
                conv = [
                    {
                        "role": "system",
                        "content": [{"type": "text", "text": self.system_prompt}],
                    }
                ]
                user_content = []
                video_sources = []
                has_image = False
                n_standalone_audios = 0
                for item in doc_items:
                    if is_video_path(item):
                        video_sources.append(item)
                        video_ele = {"type": "video", "video": item, "max_frames": self.max_num_frames}
                        if self.fps is not None:
                            video_ele["fps"] = self.fps
                        user_content.append(video_ele)
                    elif isinstance(item, Image.Image):
                        has_image = True
                        user_content.append({"type": "image", "image": item})
                    elif isinstance(item, dict) or type(item).__name__ == "AudioDecoder":
                        n_standalone_audios += 1
                        audio_dict = self._decode_audio(item)
                        audio = self.resample_audio(audio_dict["array"], audio_dict["sampling_rate"])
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
                has_video = bool(video_sources)
                n_total_audios = n_standalone_audios + (len(video_sources) if sample_use_audio else 0)
                sample_records.append((idx, context, conv, sample_use_audio, has_image, has_video, n_total_audios))

            # Micro-batch guarding upstream transformers 4.57.3 Qwen3-Omni bugs:
            # 1) Never mix image-only and video-only samples into one batch (DeepStack joint mask shape bug).
            # 2) Under non-FA2 attention, keep audio-bearing samples isolated (batch=1) to prevent cross-sample
            #    audio attention leakage in Qwen3OmniMoeAudioEncoder eager attention.
            is_fa2 = str(getattr(self, "attn_implementation", "") or "").lower() == "flash_attention_2"
            chunk_answers = [""] * len(sample_records)
            micro_batches: list[list] = []
            for rec in sample_records:
                _, _, _, rec_uav, rec_img, rec_vid, rec_naud = rec
                if not is_fa2 and rec_naud > 1:
                    eval_logger.warning(
                        f"Qwen3-Omni single sample contains {rec_naud} audios under non-FA2 attention "
                        f"({getattr(self, 'attn_implementation', None)}); HF 4.57.3 eager audio encoder ignores "
                        "cu_seqlens across audios. Use attn_implementation='flash_attention_2' for strict isolation."
                    )
                rec_isolate_audio = (not is_fa2) and (rec_naud > 0)
                can_merge = False
                if micro_batches and not rec_isolate_audio:
                    prev_mb = micro_batches[-1]
                    prev_isolate_audio = (not is_fa2) and any(r[6] > 0 for r in prev_mb)
                    if not prev_isolate_audio and prev_mb[0][3] == rec_uav:
                        merged_has_img = rec_img or any(r[4] for r in prev_mb)
                        merged_has_vid = rec_vid or any(r[5] for r in prev_mb)
                        # Only split when merging would introduce cross-sample image+video mixing.
                        can_merge = not (merged_has_img and merged_has_vid)
                if can_merge:
                    micro_batches[-1].append(rec)
                else:
                    micro_batches.append([rec])

            pad_token_id = self.tokenizer.pad_token_id
            for mb in micro_batches:
                mb_indices = [r[0] for r in mb]
                mb_convs = [r[2] for r in mb]
                mb_use_audio = mb[0][3]

                texts = self.processor.apply_chat_template(mb_convs, add_generation_prompt=True, tokenize=False)
                audios, images, videos, video_kwargs = process_mm_info(
                    mb_convs,
                    use_audio_in_video=mb_use_audio,
                    return_video_kwargs=True,
                    image_patch_size=patch_size,
                )
                inputs = call_omni_processor(
                    self.processor,
                    text=texts,
                    audios=audios,
                    images=images,
                    videos=videos,
                    use_audio_in_video=mb_use_audio,
                    video_fps_list=normalize_video_fps_list(video_kwargs),
                    do_resize=False,
                    max_audio_seconds=getattr(self, "max_audio_seconds", None),
                    is_qwen3=True,
                    logger=eval_logger,
                )
                warn_if_long_context_or_eager(
                    inputs,
                    self.config,
                    attn_implementation=getattr(self, "attn_implementation", None),
                    is_qwen3=True,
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
                        temperature=gen_kwargs["temperature"] if gen_kwargs["temperature"] > 0 else None,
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
