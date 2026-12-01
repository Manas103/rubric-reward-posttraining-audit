"""Evaluates a model (base or LoRA-adapted) on one of the fixed chart-
problem splits. Every item is one greedy (`do_sample=False`), single
"first-attempt" generation, chunked and resumable the same way the
sibling's evaluate.py is, since a crash mid-run on this shared GPU loses
at most one chunk.

Usage:
  python evaluate_vlm.py --split heldout_verifier --adapter none --out docs/vlm_eval_base_heldout.json
  python evaluate_vlm.py --split heldout_verifier --adapter runs/vlm_rubric/adapter --out docs/vlm_eval_rubric_heldout.json
  python evaluate_vlm.py --split transfer_heldout --adapter runs/vlm_verified/adapter --out docs/vlm_eval_verified_transfer.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vlm.chart_problems import make_question
from vlm.chart_render import render_chart
from vlm.dataset_split_vlm import heldout_verifier_split, train_split, transfer_heldout_split
from vlm.model_io_vlm import generate_batch, load_base_model, load_lora_model, load_processor, render_prompt
from vlm.rubric_vlm import CRITERIA, DEFAULT_WEIGHTS, score_rubric
from vlm.verifier_vlm import is_correct

SPLITS = {
    "train": train_split,
    "heldout_verifier": heldout_verifier_split,
    "transfer_heldout": transfer_heldout_split,
}

MAX_WORDS = 50
MAX_NEW_TOKENS = 70


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=list(SPLITS))
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--chunk-size", type=int, default=20)
    args = ap.parse_args()

    problems = SPLITS[args.split]()
    if args.limit:
        problems = problems[: args.limit]

    jsonl_path = Path(args.out).with_suffix(".items.jsonl")
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = set()
    if jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except json.JSONDecodeError:
                    pass

    remaining = [p for p in problems if p.id not in done_ids]
    to_run = remaining[: args.chunk_size]

    if to_run:
        processor = load_processor()
        model = load_base_model() if args.adapter == "none" else load_lora_model(args.adapter)
        prompts = [render_prompt(processor, make_question(p, MAX_WORDS)) for p in to_run]
        images = [render_chart(p) for p in to_run]

        t0 = time.time()
        completions = generate_batch(model, processor, prompts, images, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        elapsed = time.time() - t0

        with jsonl_path.open("a") as f:
            for problem, completion in zip(to_run, completions):
                r = score_rubric(completion, problem.noun, MAX_WORDS, weights=DEFAULT_WEIGHTS)
                correct = is_correct(completion, problem.answer, problem.domain.pool)
                record = {
                    "id": problem.id,
                    "answer": problem.answer,
                    "completion": completion,
                    "rubric_score": r.score,
                    "satisfied": r.satisfied,
                    "verifier_correct": correct,
                }
                f.write(json.dumps(record) + "\n")
        print(f"chunk done: {len(to_run)} items in {elapsed:.1f}s ({len(done_ids) + len(to_run)}/{len(problems)} total)")

    still_remaining = len(problems) - (len(done_ids) + len(to_run))
    if still_remaining > 0:
        print(f"REMAINING {still_remaining} items; rerun this command to continue.")
        return

    all_records = {}
    for line in jsonl_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        all_records[rec["id"]] = rec
    per_item = [all_records[p.id] for p in problems]

    n = len(problems)
    criterion_hits = {c: sum(1 for it in per_item if it["satisfied"][c]) for c in CRITERIA}
    summary = {
        "split": args.split,
        "adapter": args.adapter,
        "n": n,
        "mean_rubric_score": sum(it["rubric_score"] for it in per_item) / n,
        "first_attempt_success_pct": 100.0 * sum(1 for it in per_item if it["verifier_correct"]) / n,
        "criterion_satisfaction_pct": {c: 100.0 * criterion_hits[c] / n for c in CRITERIA},
        "items": per_item,
    }
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(
        f"split={args.split} adapter={args.adapter} n={n} "
        f"mean_rubric_score={summary['mean_rubric_score']:.2f} "
        f"first_attempt_success_pct={summary['first_attempt_success_pct']:.2f}"
    )


if __name__ == "__main__":
    main()
