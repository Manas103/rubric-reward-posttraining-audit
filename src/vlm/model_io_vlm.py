"""Shared model loading and generation helpers for the vision-language GRPO
run and its evals. Mirrors the sibling's model_io.py as closely as a
multimodal model allows; the main difference is every prompt carries one
PIL image, and generation/scoring go through an AutoProcessor instead of
a plain tokenizer.
"""

from __future__ import annotations

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"


def load_processor():
    return AutoProcessor.from_pretrained(BASE_MODEL, min_pixels=224 * 224, max_pixels=336 * 336)


def load_base_model(device: str = "cuda"):
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        device_map={"": device},
    )
    model.eval()
    return model


def load_lora_model(adapter_path: str, device: str = "cuda"):
    base = load_base_model(device)
    model = PeftModel.from_pretrained(base, adapter_path)
    model.eval()
    return model


def render_prompt(processor, question: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": question}],
        }
    ]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_batch(
    model,
    processor,
    prompts: list[str],
    images: list,
    max_new_tokens: int = 80,
    batch_size: int = 2,
    do_sample: bool = True,
) -> list[str]:
    """`do_sample=False` is what the evaluation scripts use for "first-
    attempt" success: one deterministic, greedy decode per item, not an
    average over several sampled attempts."""
    device = next(model.parameters()).device
    outputs = []
    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        batch_images = images[start : start + batch_size]
        enc = processor(text=batch_prompts, images=batch_images, return_tensors="pt", padding=True).to(device)
        gen_kwargs = dict(max_new_tokens=max_new_tokens, pad_token_id=processor.tokenizer.pad_token_id)
        if do_sample:
            gen_kwargs.update(do_sample=True, temperature=0.7, top_p=0.9)
        else:
            gen_kwargs.update(do_sample=False)
        gen = model.generate(**enc, **gen_kwargs)
        for i in range(len(batch_prompts)):
            new_tokens = gen[i][enc["input_ids"].shape[1] :]
            outputs.append(processor.tokenizer.decode(new_tokens, skip_special_tokens=True))
        del enc, gen
        torch.cuda.empty_cache()
    return outputs
