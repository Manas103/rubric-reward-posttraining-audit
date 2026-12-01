"""A from-scratch, simplified GRPO loop for the vision-language model.

TRL's `GRPOTrainer` (used by the sibling's text-only run) is built around
a plain tokenizer and a single-modality dataset column; getting it to
carry a PIL image through its internal reward-function and generation
plumbing for this TRL version was not attempted after a first look at its
multimodal support surface (see README Honest framing). This module
implements the part of GRPO that actually matters for the audit this
project runs: sample G completions per prompt, compute each one's reward,
turn those into a group-relative advantage (reward minus the group's own
mean, divided by the group's own standard deviation), and take a policy-
gradient step weighted by that advantage. It deliberately omits two things
TRL's implementation has: the PPO-style clipped probability ratio (moot
here, since every step is on-policy by construction: generation and the
gradient step always use the same, current parameters) and a KL penalty
against a frozen reference model (a disclosed simplification, not a
hidden one; see README).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import torch

from .chart_problems import ChartProblem, make_question
from .chart_render import render_chart
from .model_io_vlm import render_prompt


@dataclass
class StepLog:
    step: int
    problem_id: int
    rewards: list
    mean_reward: float
    loss: float
    elapsed_s: float


def _encode_prompt(processor, problem: ChartProblem, max_words: int, device):
    prompt_text = render_prompt(processor, make_question(problem, max_words))
    image = render_chart(problem)
    enc = processor(text=[prompt_text], images=[image], return_tensors="pt").to(device)
    return enc, prompt_text, image


@torch.no_grad()
def _sample_completions(model, processor, enc, num_generations: int, max_new_tokens: int):
    prompt_len = enc["input_ids"].shape[1]
    completions = []
    for _ in range(num_generations):
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.9,
            top_p=0.95,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
        completions.append(processor.tokenizer.decode(gen[0, prompt_len:], skip_special_tokens=True))
    return completions


def _sequence_logprob(model, processor, prompt_text: str, completion: str, image, device) -> torch.Tensor:
    """Mean log-probability per completion token under the current policy.

    Re-processes `prompt_text` and `prompt_text + completion` from scratch
    (rather than splicing generate()'s output tensor into the original
    prompt encoding) specifically because Qwen2.5-VL's forward pass caches
    rope-index state across calls on the same model object; the first
    version of this function reused generate()'s encoding directly and hit
    a real shape-mismatch crash from that stale state (see README
    Findings). A fresh, self-consistent encoding for every forward call
    sidesteps it entirely, at the cost of one extra prompt-only encode per
    completion to find the split point."""
    prompt_enc = processor(text=[prompt_text], images=[image], return_tensors="pt").to(device)
    prompt_len = prompt_enc["input_ids"].shape[1]

    full_enc = processor(text=[prompt_text + completion], images=[image], return_tensors="pt").to(device)
    out = model(**full_enc, use_cache=False)
    logits = out.logits[0]  # (seq_len, vocab)
    seq_len = full_enc["input_ids"].shape[1]
    if prompt_len >= seq_len:
        # the re-tokenized completion added no new tokens (can happen for
        # an empty completion); nothing to score.
        return torch.zeros((), device=device, requires_grad=True)
    pred_logits = logits[prompt_len - 1 : seq_len - 1]
    target_ids = full_enc["input_ids"][0, prompt_len:seq_len]
    log_probs = torch.log_softmax(pred_logits.float(), dim=-1)
    token_log_probs = log_probs.gather(1, target_ids.unsqueeze(1)).squeeze(1)
    return token_log_probs.mean()


def train_grpo(
    model,
    processor,
    problems: list[ChartProblem],
    reward_fn: Callable[[str, ChartProblem], float],
    max_steps: int,
    num_generations: int,
    max_new_tokens: int,
    max_words: int,
    learning_rate: float,
    device: str = "cuda",
    log_every: int = 1,
    save_every: int = 0,
    save_fn: Callable[[int], None] | None = None,
) -> list[StepLog]:
    """`save_fn(step)`, when given, is called every `save_every` steps
    (and is the caller's job, e.g. `model.save_pretrained`) so a crash on
    this shared, occasionally unstable GPU (see README Findings) loses at
    most `save_every` steps of progress, not the whole run."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate)
    logs = []

    for step in range(max_steps):
        t0 = time.time()
        problem = problems[step % len(problems)]
        enc, prompt_text, image = _encode_prompt(processor, problem, max_words, device)
        completions = _sample_completions(model, processor, enc, num_generations, max_new_tokens)
        rewards = [reward_fn(c, problem) for c in completions]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = var_r**0.5
        advantages = [(r - mean_r) / (std_r + 1e-4) for r in rewards]

        optimizer.zero_grad()
        total_loss = 0.0
        for completion, advantage in zip(completions, advantages):
            logprob = _sequence_logprob(model, processor, prompt_text, completion, image, device)
            loss = -advantage * logprob / num_generations
            loss.backward()
            total_loss += loss.item()
        optimizer.step()

        elapsed = time.time() - t0
        logs.append(StepLog(step, problem.id, rewards, mean_r, total_loss, elapsed))
        if step % log_every == 0:
            print(f"step {step}: problem={problem.id} mean_reward={mean_r:.3f} loss={total_loss:.4f} ({elapsed:.1f}s)")
        if save_every and save_fn and (step + 1) % save_every == 0:
            save_fn(step + 1)

    return logs
