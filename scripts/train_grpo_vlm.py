"""GRPO training of Qwen2.5-VL-3B-Instruct (LoRA) against one of two
rewards: the rubric checklist, or the verified-final-state verifier.

Usage:
  python train_grpo_vlm.py --out-dir runs/vlm_rubric --reward rubric
  python train_grpo_vlm.py --out-dir runs/vlm_verified --reward verified
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from peft import LoraConfig, get_peft_model

from vlm.dataset_split_vlm import train_split
from vlm.model_io_vlm import load_base_model, load_processor
from vlm.rubric_vlm import DEFAULT_WEIGHTS, score_rubric
from vlm.verifier_vlm import is_correct
from vlm.grpo_vlm import train_grpo

MAX_WORDS = 50


def rubric_reward(completion: str, problem) -> float:
    r = score_rubric(completion, problem.noun, MAX_WORDS, weights=DEFAULT_WEIGHTS)
    return r.score / 100.0


def verified_reward(completion: str, problem) -> float:
    return 1.0 if is_correct(completion, problem.answer, problem.domain.pool) else 0.0


REWARDS = {"rubric": rubric_reward, "verified": verified_reward}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reward", required=True, choices=list(REWARDS))
    ap.add_argument("--max-steps", type=int, default=150)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=70)
    ap.add_argument("--learning-rate", type=float, default=1e-5)
    args = ap.parse_args()

    processor = load_processor()
    model = load_base_model()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    out_dir = Path(args.out_dir)
    adapter_dir = out_dir / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    def save_fn(step: int) -> None:
        model.save_pretrained(str(adapter_dir))
        print(f"checkpoint saved at step {step}")

    problems = train_split()
    logs = train_grpo(
        model=model,
        processor=processor,
        problems=problems,
        reward_fn=REWARDS[args.reward],
        max_steps=args.max_steps,
        num_generations=args.num_generations,
        max_new_tokens=args.max_new_tokens,
        max_words=MAX_WORDS,
        learning_rate=args.learning_rate,
        save_every=25,
        save_fn=save_fn,
    )

    model.save_pretrained(str(adapter_dir))

    log_path = out_dir / "train_log.json"
    log_path.write_text(
        json.dumps(
            [{"step": l.step, "problem_id": l.problem_id, "rewards": l.rewards, "mean_reward": l.mean_reward, "loss": l.loss, "elapsed_s": l.elapsed_s} for l in logs],
            indent=2,
        )
    )
    mean_first_half = sum(l.mean_reward for l in logs[: len(logs) // 2]) / max(1, len(logs) // 2)
    mean_second_half = sum(l.mean_reward for l in logs[len(logs) // 2 :]) / max(1, len(logs) - len(logs) // 2)
    print(f"adapter saved to {adapter_dir}")
    print(f"mean reward first half of training: {mean_first_half:.3f}, second half: {mean_second_half:.3f}")


if __name__ == "__main__":
    main()
