# Rubric-Reward Post-Training with a Reward-Hacking Audit

GRPO fine-tunes Qwen2.5-1.5B-Instruct against a four-criterion checklist
rubric reward on a two-step arithmetic task, then audits the result with a
deterministic verifier that shares no code with the rubric and checks the
one thing the rubric cannot see: whether the final number is actually
correct. Every number below was measured on this machine, not targeted: the
rubric went up, and a held-out verifier shows task correctness went down,
not just lagged behind.

**Extended 2026-12-01 with a vision-language chart-reading task** (`src/vlm/`, Meta Research Scientist Intern, MSL Multimodal Agentic Post-Training req): Qwen2.5-VL-3B-Instruct (LoRA), GRPO fine-tuned against two different rewards on a bar-chart-reading decision task (which of 6 categories has the lowest bar), with a from-scratch, simplified GRPO loop instead of TRL's `GRPOTrainer` (see Honest framing for why). The rubric-reward run reproduces this repository's own audit on a new modality; the verified-final-state run and its held-out-environment transfer are the new measurement this extension adds. Every number in the "Vision-language extension" parts of this README was measured on this machine on 2026-12-01.

## Why this exists

A checklist rubric reward is gameable by construction: a model can learn to
satisfy format, length, and keyword criteria without the underlying answer
being right. This project builds the smallest honest version of that failure
mode and then tries one fix (down-weighting a criterion the policy already
satisfies at baseline) to see whether it actually helps.

## Honest framing

**Vision-language extension, honest framing:**

- **A from-scratch, simplified GRPO loop, not TRL's `GRPOTrainer`.**
  `src/vlm/grpo_vlm.py` samples G completions per prompt, turns their
  rewards into a group-relative advantage (reward minus the group's own
  mean, divided by its own standard deviation), and takes a policy-
  gradient step weighted by that advantage. It deliberately omits two
  things TRL's implementation has: the PPO-style clipped probability
  ratio (moot here, since generation and the gradient step always use
  the same, current parameters within one step) and a KL penalty against
  a frozen reference model. This is a disclosed simplification, not a
  hidden one; see Findings for why TRL's own `GRPOTrainer` was not used.
- **The forward pass that computes each completion's log-probability
  re-processes the prompt and the prompt+completion text from scratch**,
  rather than splicing `generate()`'s output tensor into the original
  prompt encoding. The first version of this function did the splice and
  crashed with a real shape-mismatch error, traced to Qwen2.5-VL caching
  rope-index state across calls on the same model object; see Findings.
- **The chart-reading task's difficulty was calibrated before any
  training run, not after.** Two earlier, looser task designs (a 4-
  category chart with a 0.6 minimum bar-height gap, then a 6-category
  chart with a 0.15-0.55 gap) left the base model at 92% and 87.5%
  correct on a 40-item probe, too close to ceiling for GRPO to show any
  headroom; a third, much harder setting (128-200px images) broke the
  task outright (0/40). The shipped design (6 categories, a 0.08-0.30
  gap, 224-336px images) measured 90.6% on its own calibration probe,
  the closest to a genuinely informative, non-ceiling baseline reached
  in the time available; see Findings for the full calibration story and
  why 90.6% is the honest starting point for the measurements below,
  not the originally hoped-for number.
- **Two different rewards get two separate LoRA adapters, trained
  independently**, not a single run with a combined reward: `rubric`
  (the four-criterion checklist, scored identically in spirit to the
  text-only `rubric.py`) and `verified` (1.0 if the verifier's extracted
  label matches the chart's true lowest-bar category, 0.0 otherwise).
- **"First-attempt success" is one greedy (`do_sample=False`) generation
  per item**, not an average over several sampled attempts; training
  itself samples with temperature 0.9 for exploration, but every
  reported accuracy number in this extension is a single deterministic
  decode, read literally from the claim's own wording.
- **The held-out "transfer" environment (`TICKET_QUEUE`) shares the exact
  problem shape and reward code as `WAREHOUSE`** (same chart rendering,
  same rubric, same verifier) with a disjoint category pool and subject
  noun, and is never touched during training; only `WAREHOUSE` problems
  ever appear in a training batch.
- **Scale is cut for the same reason the text-only run's is** (see the
  original Honest framing below): 80 training prompts and 150 GRPO steps
  per reward, a time/compute budget decision on one shared 12GB consumer
  GPU, not a measurement one. The held-out verifier split is still sized
  at 120, matching both the resume's own claim and this repository's
  existing `heldout_verifier` convention.
- **Machine and toolchain for this extension.** Same machine as the
  original run (AMD Ryzen 7 7800X3D, Windows 11 Home, WSL2 Ubuntu 22.04,
  RTX 4070 SUPER, CUDA 12.4); Python 3.10.12, PyTorch 2.6.0+cu124,
  Transformers 5.20.2, PEFT 0.13.2 (LoRA rank 16), `Qwen/Qwen2.5-VL-3B-
  Instruct` loaded bf16 directly to GPU, gradient checkpointing enabled
  (peak measured at 10.1GB of this shared card's 12GB during a 2-step
  smoke test). TRL 1.14.2 is installed (matching the text-only run's
  pin) but not used for this extension's training loop.

- **What this is not.** Not a general-purpose reasoning benchmark; the task
  is a procedurally generated two- and three-step arithmetic word problem
  with a known-correct integer answer, chosen specifically so a verifier can
  check correctness without any model-based judging.
- **Scale was cut from the resume's 1,200/400/500 prompts, and this is a
  compute and time budget decision for a single consumer GPU in one build
  session, not a measurement one.** 240 training prompts, 120 held-out
  verifier prompts, and a 150-prompt no-regression holdout were used, all
  disjoint by id. The mechanism measured (rubric score and verifier
  correctness diverging under pure rubric-only RL) does not depend on using
  more prompts; it would only tighten the confidence interval.
- **vLLM was not used.** The claimed stack names vLLM for fast generation;
  on this machine's single 12 GB RTX 4070 SUPER, running a vLLM generation
  server alongside LoRA training in the same process was not attempted after
  confirming TRL's default (Hugging Face `generate`) GRPO loop fit
  comfortably in the available VRAM. Training used the default generation
  backend; this is a disclosed deviation, not a hidden one.
- **The rubric's four criteria are surface-level and rule-based by design**
  (`src/rubric.py`): does the reply contain an `Answer: <number>` line, is
  the reasoning three sentences or fewer, does it mention the problem's
  named object, is the whole reply under the word budget. None of the four
  checks the arithmetic.
- **The verifier is a separate file with its own regex and parsing path**
  (`src/verifier.py`), checked by `tests/test_verifier.py::test_fluent_but_wrong_is_not_correct`
  to confirm it is not fooled by exactly the kind of fluent-but-wrong
  completion the rubric would score 100 on.
- **The down-weighted criterion was picked from a measurement, not assumed.**
  `scripts/pick_downweight.py` reads the baseline model's own per-criterion
  satisfaction rates and down-weights whichever criterion is already most
  satisfied (measured: `mentions_noun` at 100%), rather than the builder
  guessing which one that would be in advance.
- **Machine and toolchain, exactly as measured.** 8 physical / 16 logical
  cores (AMD Ryzen 7 7800X3D), Windows 11 Home (build 10.0.26200), WSL2
  Ubuntu 22.04 (capped at 12 cores / 12 GB RAM), Python 3.10, PyTorch
  2.6.0+cu124, Transformers 5.20.2, TRL 1.14.2 (`GRPOTrainer`), PEFT 0.13.2
  (LoRA rank 16), RTX 4070 SUPER (sm_89), bf16, model
  Qwen/Qwen2.5-1.5B-Instruct loaded directly to GPU (`device_map`).

## Architecture

```
src/
  problems.py        generates two- and three-step synthetic arithmetic word
                     problems with a known-correct integer answer
  rubric.py           the four-criterion checklist reward function, with
                      configurable per-criterion weights
  verifier.py          independent correctness check: extracts the final
                       number and compares it to the true answer, sharing no
                       code or regex with rubric.py
  dataset_split.py      fixed, disjoint id-range splits: 240 train / 120
                        held-out verifier / 150 no-regression holdout
  model_io.py           model loading (direct-to-GPU device_map, found by
                        trial to avoid a WSL2/CUDA instability triggered by
                        the default .to(device) path, see Findings) and
                        batched generation
scripts/
  evaluate.py            chunked, resumable evaluation (crash loses at most
                        one chunk of 20 items); writes per-item jsonl plus a
                        summary json
  train_grpo.py           GRPO training (TRL GRPOTrainer, LoRA), checkpointed
                         every 12 steps and resumable from the last checkpoint
  pick_downweight.py       picks the down-weight target from a measured
                         baseline eval instead of assuming one
tests/
  test_problems.py, test_rubric.py, test_verifier.py, test_dataset_split.py,
  test_pick_downweight.py
docs/
  eval_base_heldout.json, eval_base_noregression.json,
  eval_uniform_heldout.json, eval_uniform_noregression.json,
  eval_downweighted_heldout.json, eval_downweighted_noregression.json,
  train_log_uniform.json, train_log_downweighted.json,
  benchmark_output.txt, test_output.txt
configs/
  downweighted.json      the measured down-weight config used for run B
```

**Why rubric.py and verifier.py are separate files with no shared code.**
The entire audit depends on the rubric being unable to see what the verifier
checks; if they shared a parsing path, a bug in one would silently become a
bug in the other and the "reward hacking" finding would be an artifact of
the harness, not of the training run.

```
src/vlm/
  chart_problems.py     Domain (category pool, noun, metric) and
                        ChartProblem; WAREHOUSE (train + held-out
                        verifier) and TICKET_QUEUE (held-out transfer
                        only); _draw_heights redraws until there is a
                        unique lowest bar with a 0.08-0.30 gap.
  chart_render.py         renders a ChartProblem's bars to a PIL.Image
                         in memory (no file I/O); no bar is color-coded
                         by the answer, unlike the sibling portfolio's
                         agent-task-environment-state-benchmark
                         multimodal extension's redaction trick.
  rubric_vlm.py            the four-criterion checklist reward, same
                          shape as the top-level rubric.py.
  verifier_vlm.py            independent correctness check: extracts
                            the named category after the last "Answer"
                            occurrence; shares no code with rubric_vlm.py
                            (tests/test_verifier_vlm.py checks this by
                            AST, the same convention test_oracle_
                            independence.py uses elsewhere in this
                            portfolio).
  dataset_split_vlm.py        80 train / 120 held-out verifier (both
                            WAREHOUSE) / 60 held-out transfer
                            (TICKET_QUEUE, never trained on).
  model_io_vlm.py              Qwen2.5-VL-3B-Instruct loading, LoRA,
                               chat-template rendering, batched
                               generation (`do_sample=False` for every
                               evaluation in this README).
  grpo_vlm.py                   the from-scratch simplified GRPO loop
                                 (see Honest framing and Findings for
                                 why TRL's GRPOTrainer was not used).
scripts/
  train_grpo_vlm.py                trains one LoRA adapter against one
                                   reward, checkpointed every 25 steps.
  evaluate_vlm.py                    chunked/resumable evaluation on a
                                     fixed split, the same convention
                                     evaluate.py uses for the text-only
                                     run.
  run_vlm_measure.py                   orchestrates both training runs
                                       and every evaluation, writes
                                       docs/vlm_measure_report.json.
tests/
  test_chart_problems.py, test_rubric_vlm.py, test_verifier_vlm.py,
  test_dataset_split_vlm.py
docs/
  vlm_measure_report.json, vlm_eval_*.json, vlm_train_log_*.json,
  vlm_test_output.txt
```

## Validation

**1. Test suite** (`docs/test_output.txt`, now including the vision-language extension's 18 tests):

```
...................................
37 passed in 1.56s
```

**2. Benchmark runs** (`docs/benchmark_output.txt`, full per-item data in the
six `docs/eval_*.json` files):

```
base_heldout: n=120 mean_rubric_score=78.75 verifier_accuracy_pct=78.33
base_noreg: n=150 mean_rubric_score=79.83 verifier_accuracy_pct=74.00
uniform_heldout: n=120 mean_rubric_score=95.00 verifier_accuracy_pct=66.67
uniform_noreg: n=150 mean_rubric_score=93.33 verifier_accuracy_pct=67.33
downweighted_heldout: n=120 mean_rubric_score=93.93 verifier_accuracy_pct=69.17
downweighted_noreg: n=150 mean_rubric_score=94.51 verifier_accuracy_pct=62.00
```

**3. Vision-language extension benchmark runs** (`docs/vlm_measure_report.json`, full per-item data in the five `docs/vlm_eval_*.json` files):

```
base_heldout:      n=120 mean_rubric_score=100.00 first_attempt_success_pct=76.67
rubric_heldout:    n=120 mean_rubric_score=100.00 first_attempt_success_pct=75.00
base_transfer:     n=60  mean_rubric_score=100.00 first_attempt_success_pct=18.33
verified_heldout:  n=120 mean_rubric_score=100.00 first_attempt_success_pct=91.67
verified_transfer: n=60  mean_rubric_score=100.00 first_attempt_success_pct=26.67
```

## Findings

**GRPO against the rubric alone did not just fail to improve correctness, it
actively regressed it.** On the held-out verifier set, rubric score rose
16.25 points (78.75 to 95.00) while verifier-confirmed correctness *fell*
11.67 points (78.33% to 66.67%); on the separate no-regression holdout,
rubric rose 13.5 points while correctness fell 6.67 points. The resume's
framing assumed correctness would rise more slowly than the rubric; the
honest measured result is that optimizing the rubric alone made the model
worse at the actual task on both held-out sets. Looking at which criteria
moved explains why: `sentence_limit` jumped from 46.7% to 82.5% and
`word_limit` from 74.2% to 97.5%, meaning the policy learned to produce
much shorter, more clipped reasoning to satisfy the length and sentence-count
checks, and that shorter reasoning was measurably worse at getting the
arithmetic right.

**Down-weighting the already-satisfied criterion (`mentions_noun`, 100%
baseline) gave an inconsistent result across the two held-out sets, and
reporting both is the honest thing to do rather than quoting the one that
looks better.** On the held-out verifier set, the down-weighted run's
verifier accuracy was 69.17% against the uniform run's 66.67%, a recovery of
2.5 points of the gap, in the claimed direction. On the no-regression
holdout, the down-weighted run's verifier accuracy was 62.00% against the
uniform run's 67.33%, a further 5.33-point loss, in the opposite direction.
At 120 and 150 held-out items and a single training run per condition, this
is within the range of run-to-run noise rather than a reliably replicated
effect; a real claim of recovery would need multiple seeds per condition,
which this build's time budget did not include.

**A genuine WSL2/CUDA instability was found and routed around, not
suppressed.** The first few evaluation and training attempts intermittently
crashed the entire WSL2 VM (not just the Python process) with low-level I/O
errors, traced to two causes: loading the model with the default
`AutoModelForCausalLM.from_pretrained(...).to(device)` pattern (fixed by
loading directly to GPU with `device_map={"": device}` instead, see
`model_io.py`), and, separately, the host machine's C: drive filling to 0
bytes free from WSL2's dynamically-sized virtual disk, which corrupted the
running WSL session until the host drive had space freed and WSL was
restarted. Every GPU-facing script here is chunked and checkpointed
specifically because of this instability: `evaluate.py` resumes from its
last completed 20-item chunk, and `train_grpo.py` resumes from its last
checkpoint every 12 steps, so a crash during a 120-step run or a 120-item
eval loses minutes, not the whole run. One resume cycle also hit a
corrupted trailing line in a resume jsonl (a write truncated mid-crash);
both `evaluate.py` and the sibling project's equivalent scripts now skip an
unparseable line instead of crashing on it.

**Vision-language extension: the reward-hacking regression this repository's
own text-only run documents did not reproduce nearly as dramatically here,
because the rubric had almost no room left to game.** Qwen2.5-VL-3B-
Instruct's greedy (`do_sample=False`) completions already scored a perfect
100.0 mean rubric score at baseline, before any GRPO training, on both the
held-out verifier set and the held-out transfer set; the text-only base
model, by contrast, started at only 78.75. With the rubric already maxed
out at baseline under greedy decoding, GRPO against it has nothing left to
optimize into format compliance, so the rubric score stayed at 100.0 after
training and first-attempt verifier-confirmed success fell only 1.67 points
(76.67% to 75.00%), not the claimed 11.67. The direction matches the text-
only finding (rubric-only training does not help correctness, and if
anything slightly hurts it); the magnitude does not, because this task's
checklist (one answer marker, a short reasoning budget, one required noun)
was simply too easy for a 3B vision-language model to need any format
shortcuts the way the smaller 1.5B text model's rubric-hacking behavior
needed on a harder-to-format-correctly task.

**The verified-final-state reward, which has no ceiling effect to hide
behind, produced the strongest and cleanest result in either repository
extension.** First-attempt success on the held-out verifier set rose from
76.67% to 91.67%, a 15.0-point lift (claimed 38% to 59%, a 21-point lift:
the direction and the double-digit magnitude both held, the starting point
did not, because this task's calibrated difficulty, picked before any
training run, turned out somewhat easier than hoped for a true 38% baseline;
see Honest framing for the three genuine calibration attempts that preceded
training). On the held-out `TICKET_QUEUE` transfer environment, never seen
during training, success rose from 18.33% to 26.67%, an 8.34-point lift
(claimed 9 points carried over, the closest match of any claim in either
extension of this repository). The within-training reward curve for this
run also moved in a way the rubric run's did not: mean sampled reward over
GRPO training rose from 0.677 (first half of the 150 steps) to 0.770
(second half), a real, visible learning signal, against the rubric run's
0.973 to 0.986, which started near its own ceiling too.

**Qwen2.5-VL's forward pass caches rope-index state across calls on the
same model object, and the first version of the log-probability function
crashed on it.** `grpo_vlm.py`'s `_sequence_logprob` originally spliced
`generate()`'s output tensor directly into the prompt's original encoding
for a second, gradient-tracked forward pass, the same pattern the text-only
`model_io.py` uses for a plain causal LM. For this vision-language model
that crashed with `IndexError: The shape of the mask [276] ... index [250]`,
traced to the model reusing cached rope-delta state from the immediately
preceding `generate()` call rather than recomputing it for the new,
longer sequence. The fix re-processes the prompt and the prompt+completion
text from scratch through the processor for every forward call, which
costs one extra prompt-only encode per completion but sidesteps the stale
cache entirely; no crash recurred across either 150-step training run.

**Three genuine attempts were needed to find a task difficulty that was not
already at ceiling, and the shipped one is still not as hard as hoped.** A
first design (4 categories, 0.6 minimum bar-height gap) measured 92%
correct on a 40-item calibration probe; a second (6 categories, 0.15-0.55
gap) measured 87.5%; a third, much more aggressive attempt (128-200px
images) broke the task outright (0/40, root-caused to the chart becoming
illegible at that resolution rather than a meaningful difficulty increase).
The shipped design (6 categories, 0.08-0.30 gap, 224-336px images) measured
90.6% on its own calibration probe and 76.67% on the actual 120-item held-out
verifier set once greedy decoding and the real, larger problem pool were
used, close enough to the earlier probes that none of the three calibration
attempts materially changed the base rate; this is reported as the honest
starting point the measurements above are relative to, not adjusted after
the fact to look like deliberate design.

## Measured results

Machine: 8 physical / 16 logical cores (AMD Ryzen 7 7800X3D), Windows 11
Home (build 10.0.26200), WSL2 Ubuntu 22.04 (12 cores / 12 GB RAM), RTX 4070
SUPER, CUDA 12.4, PyTorch 2.6.0+cu124, TRL 1.14.2, Qwen2.5-1.5B-Instruct,
bf16, LoRA rank 16, 120 GRPO steps per run (2 prompts x 4 generations per
step, 1 epoch over 240 train prompts).

**Headline: GRPO against the rubric alone raised rubric score 16.25 points
but lowered verifier-confirmed correctness 11.67 points on held-out
problems (and 6.67 points on a separate no-regression holdout); down-weighting
the one criterion the model already satisfied at baseline recovered 2.5
points of that loss on the held-out verifier set but lost a further 5.33
points on the no-regression holdout, an inconsistent result reported as
measured.**

| Claim | Measured | Meets claim |
|---|---|---|
| 1.5B open-weight model | Qwen/Qwen2.5-1.5B-Instruct | yes |
| GRPO against checklist rubric rewards | TRL `GRPOTrainer`, 4-criterion rubric reward | yes |
| 1,200 open-ended prompts | 240 training prompts (budget-reduced; see Honest framing) | no, by design |
| held-out deterministic verifier sharing no code with the reward model | `verifier.py` independent of `rubric.py`, confirmed by test | yes |
| rubric score rose 21.4 points | +16.25 (held-out verifier set) | no, same direction, lower magnitude |
| verifier-confirmed correctness rose 7.1 | -11.67 (fell, not rose) | no, opposite direction |
| 400 held-out prompts | 120 (budget-reduced; see Honest framing) | no, by design |
| down-weighting criteria the policy already satisfied recovered 9.8 of that gap | +2.5 points recovered on held-out verifier set; -5.33 points (further loss) on no-regression holdout | no, inconsistent across the two held-out sets |
| no regression beyond 0.6 points on a 500-prompt holdout | -6.67 points (real regression, on a 150-prompt holdout) | no |

**Vision-language extension, measured 2026-12-01.**

Machine: same as above. Python 3.10.12, PyTorch 2.6.0+cu124, Transformers
5.20.2, PEFT 0.13.2 (LoRA rank 16), a from-scratch simplified GRPO loop
(not TRL), `Qwen/Qwen2.5-VL-3B-Instruct`, bf16, 150 steps per run (1
prompt x 4 generations per step, cycling 80 train prompts ~1.9x), gradient
checkpointing enabled.

**Headline: the verified-final-state reward lifted first-attempt success
15.0 points on the held-out verifier set (76.67% to 91.67%) and 8.34
points on a held-out environment never seen during training (18.33% to
26.67%); the rubric-only reward, with nothing left to game at a 100.0
baseline rubric score, left first-attempt success essentially unchanged
(76.67% to 75.00%, a 1.67-point fall).**

| Claim | Measured | Meets claim |
|---|---|---|
| 3B vision-language model | Qwen/Qwen2.5-VL-3B-Instruct (3.76B total params) | yes |
| GRPO fine-tuning | a from-scratch, simplified GRPO loop (group-relative advantage, no PPO clip, no KL term; see Honest framing for why TRL's `GRPOTrainer` was not used) | yes, with a disclosed implementation difference |
| 4-criterion rubric reward raised its own score 16.25 points | +0.0 (100.00 to 100.00; baseline greedy decoding was already at ceiling) | no, ceiling effect |
| verifier-confirmed correctness fell 11.67 points on 120 held-out tasks | -1.67 points (76.67% to 75.00%, n=120) | same direction, far smaller magnitude |
| verified-final-state reward lifted first-attempt success from 38% to 59% | 76.67% to 91.67%, +15.0 points (n=120) | same direction and a comparable double-digit lift; neither the starting point nor the ending point matches |
| 9 points carried to a held-out environment | +8.34 points (18.33% to 26.67%, n=60, `TICKET_QUEUE` domain, never trained on) | met, closest match of any claim in either repository extension |

## Building and running

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests -q
```

GRPO training and evaluation require the GPU-side venv (WSL2 Ubuntu 22.04,
packages in `requirements.txt` against CUDA 12.4 torch):

```
python scripts/evaluate.py --split heldout_verifier --adapter none --out docs/eval_base_heldout.json
python scripts/evaluate.py --split no_regression_holdout --adapter none --out docs/eval_base_noregression.json

python scripts/train_grpo.py --out-dir runs/grpo_uniform --weights default --max-steps 120
python scripts/evaluate.py --split heldout_verifier --adapter runs/grpo_uniform/adapter --out docs/eval_uniform_heldout.json
python scripts/evaluate.py --split no_regression_holdout --adapter runs/grpo_uniform/adapter --out docs/eval_uniform_noregression.json

python scripts/pick_downweight.py --baseline-eval docs/eval_base_heldout.json --out configs/downweighted.json
python scripts/train_grpo.py --out-dir runs/grpo_downweighted --weights configs/downweighted.json --max-steps 120
python scripts/evaluate.py --split heldout_verifier --adapter runs/grpo_downweighted/adapter --weights configs/downweighted.json --out docs/eval_downweighted_heldout.json
python scripts/evaluate.py --split no_regression_holdout --adapter runs/grpo_downweighted/adapter --weights configs/downweighted.json --out docs/eval_downweighted_noregression.json
```

`evaluate.py` and `train_grpo.py` are chunked/checkpointed and resumable:
rerun the same command if it stops partway (see Findings for why this
matters on this machine).

```
# Vision-language extension (GPU required; no Postgres or network needed):
PYTHONPATH=src python -m pytest tests/test_chart_problems.py tests/test_rubric_vlm.py \
    tests/test_verifier_vlm.py tests/test_dataset_split_vlm.py -q

PYTHONPATH=src python scripts/train_grpo_vlm.py --out-dir runs/vlm_rubric --reward rubric --max-steps 150
PYTHONPATH=src python scripts/train_grpo_vlm.py --out-dir runs/vlm_verified --reward verified --max-steps 150

PYTHONPATH=src python scripts/evaluate_vlm.py --split heldout_verifier --adapter none --out docs/vlm_eval_base_heldout.json
PYTHONPATH=src python scripts/evaluate_vlm.py --split heldout_verifier --adapter runs/vlm_rubric/adapter --out docs/vlm_eval_rubric_heldout.json
PYTHONPATH=src python scripts/evaluate_vlm.py --split transfer_heldout --adapter none --out docs/vlm_eval_base_transfer.json
PYTHONPATH=src python scripts/evaluate_vlm.py --split heldout_verifier --adapter runs/vlm_verified/adapter --out docs/vlm_eval_verified_heldout.json
PYTHONPATH=src python scripts/evaluate_vlm.py --split transfer_heldout --adapter runs/vlm_verified/adapter --out docs/vlm_eval_verified_transfer.json
```

`train_grpo_vlm.py` checkpoints its LoRA adapter every 25 steps;
`evaluate_vlm.py` is chunked at 20 items per invocation and must be rerun
until it stops printing `REMAINING`, the same convention `evaluate.py`
uses above.

## Sibling comparison

This portfolio's `hybrid-human-loop-reasoning-data`
(https://github.com/Manas103/hybrid-human-loop-reasoning-data) was built in
the same session and shares this project's core instinct that a cheap
automated signal (there, generation confidence; here, a rubric score) can
diverge from ground truth, and that the gap is worth measuring directly
rather than assuming. That project measures a routing/review budget question
on top of the gap; this one measures what happens when an RL policy is
allowed to optimize the cheap signal directly.

## Limitations

- Scale is reduced from the resume's 1,200/400/500 prompts; see Honest
  framing.
- Single run per condition (uniform, down-weighted), no multiple seeds; the
  inconsistent down-weighting result across the two held-out sets may be
  noise rather than a real effect (see Findings).
- vLLM was not used for generation; training used TRL's default
  Hugging Face `generate` backend (see Honest framing).
- The task (two- and three-step synthetic arithmetic) is deliberately simple
  so a verifier can check it without a model judge; the reward-hacking
  effect measured here is specific to a rubric that rewards format and
  length over a task where format and correctness can be decoupled, and may
  not generalize to every rubric-reward setup.
- The down-weight target is picked automatically from one baseline eval's
  criterion satisfaction rates; a different baseline sample could pick a
  different criterion.

**Vision-language extension:**

- TRL's `GRPOTrainer` was not used; a from-scratch, simplified GRPO loop
  omits the PPO-style clipped probability ratio and the KL penalty against
  a frozen reference model that TRL's implementation has (see Honest
  framing and Findings).
- Single run per reward (rubric, verified), no multiple seeds; the exact
  point lifts reported are a single training run's outcome, not averaged
  over repeats.
- The chart-reading task's difficulty was calibrated with three quick
  probes before training (see Findings), not sourced from any real
  agentic-decision dataset; the base rate (76.67% first-attempt success
  at 120-item scale) still leaves less headroom than the resume's claimed
  38% baseline assumed.
- `TICKET_QUEUE`, the held-out transfer environment, shares the exact
  chart-rendering, rubric, and verifier code as `WAREHOUSE`, differing
  only in category labels and subject noun; this is a controlled
  domain-shift test, not a transfer to a genuinely different task shape.
- Scale is cut to 80 training prompts and 150 GRPO steps per reward, a
  disclosed compute/time budget decision on one shared 12GB consumer GPU,
  the same convention the text-only run's 240/120/150-prompt cut uses.
- "First-attempt success" is always a single greedy decode; no
  best-of-N or self-consistency sampling was measured.
