"""Orchestrates the full multimodal extension measurement: trains two
LoRA adapters (rubric reward, verified-final-state reward), evaluates
base and both adapters on the relevant splits, and writes
docs/vlm_measure_report.json. Each stage shells out to the existing
train_grpo_vlm.py / evaluate_vlm.py scripts so a crash partway through
only loses the stage it was on, not the whole run (both of those scripts
are themselves checkpointed/resumable).

Usage: python scripts/run_vlm_measure.py docs
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args):
    cmd = [PY, str(ROOT / "scripts" / args[0])] + list(args[1:])
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def eval_until_done(split: str, adapter: str, out: str):
    while True:
        result = subprocess.run([PY, str(ROOT / "scripts" / "evaluate_vlm.py"), "--split", split, "--adapter", adapter, "--out", out], cwd=ROOT)
        result.check_returncode()
        text = (ROOT / out).read_text() if (ROOT / out).exists() else ""
        if "REMAINING" not in text:
            break


def main():
    out_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
    out_dir.mkdir(parents=True, exist_ok=True)

    run("train_grpo_vlm.py", "--out-dir", "runs/vlm_rubric", "--reward", "rubric")
    run("train_grpo_vlm.py", "--out-dir", "runs/vlm_verified", "--reward", "verified")

    evals = {
        "base_heldout": ("heldout_verifier", "none"),
        "rubric_heldout": ("heldout_verifier", "runs/vlm_rubric/adapter"),
        "base_transfer": ("transfer_heldout", "none"),
        "verified_heldout": ("heldout_verifier", "runs/vlm_verified/adapter"),
        "verified_transfer": ("transfer_heldout", "runs/vlm_verified/adapter"),
    }
    for name, (split, adapter) in evals.items():
        out_path = f"docs/vlm_eval_{name}.json"
        run("evaluate_vlm.py", "--split", split, "--adapter", adapter, "--out", out_path)

    def load(name):
        return json.loads((ROOT / f"docs/vlm_eval_{name}.json").read_text())

    base_heldout = load("base_heldout")
    rubric_heldout = load("rubric_heldout")
    base_transfer = load("base_transfer")
    verified_heldout = load("verified_heldout")
    verified_transfer = load("verified_transfer")

    summary = {
        "rubric_run": {
            "rubric_score_delta": rubric_heldout["mean_rubric_score"] - base_heldout["mean_rubric_score"],
            "verifier_accuracy_delta_points": rubric_heldout["first_attempt_success_pct"] - base_heldout["first_attempt_success_pct"],
            "n_heldout": rubric_heldout["n"],
        },
        "verified_run": {
            "first_attempt_success_base_pct": base_heldout["first_attempt_success_pct"],
            "first_attempt_success_after_pct": verified_heldout["first_attempt_success_pct"],
            "first_attempt_success_lift_points": verified_heldout["first_attempt_success_pct"] - base_heldout["first_attempt_success_pct"],
            "transfer_base_pct": base_transfer["first_attempt_success_pct"],
            "transfer_after_pct": verified_transfer["first_attempt_success_pct"],
            "transfer_lift_points": verified_transfer["first_attempt_success_pct"] - base_transfer["first_attempt_success_pct"],
        },
    }
    (out_dir / "vlm_measure_report.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
