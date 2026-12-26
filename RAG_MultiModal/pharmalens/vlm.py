"""Local vision-language model (Qwen3-VL) on CPU.

Takes chat messages whose content can mix text and PIL images, so the same
wrapper serves text answers now and figure captions / page-image answers later.
"""
import time
from functools import lru_cache

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from . import config


@lru_cache(maxsize=1)
def _load():
    torch.set_num_threads(max(1, torch.get_num_threads()))
    # float32: bf16 matmuls are often slower on CPUs without AMX.
    model = AutoModelForImageTextToText.from_pretrained(config.VLM_MODEL, dtype=torch.float32)
    model.eval()
    processor = AutoProcessor.from_pretrained(config.VLM_MODEL)
    return model, processor


def generate(messages: list[dict], max_new_tokens: int = config.MAX_NEW_TOKENS) -> str:
    """messages: [{"role": "user", "content": [{"type": "text", "text": ...}, {"type": "image", "image": PIL}]}]"""
    model, processor = _load()
    inputs = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
    )
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    new = out[0, inputs["input_ids"].shape[1]:]
    text = processor.decode(new, skip_special_tokens=True).strip()
    print(f"[vlm] {inputs['input_ids'].shape[1]} prompt + {len(new)} new tokens in {time.time() - t0:.0f}s")
    return text
