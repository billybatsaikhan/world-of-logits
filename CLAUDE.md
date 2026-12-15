# CLAUDE.md, handoff for world-of-logits

This repo is Bilguun's personal research on fork tokens: the few token choices in an LLM answer that decide whether the final answer is right. Read `docs/design.md` first. It is the single source of truth, and keep it current, describing only the present state rather than a history of changes.

## Current state (2026/12/15)

- Model and task: Qwen3 0.6B in non-thinking mode, GSM8K test set (1,319 questions), answers graded by the `Answer: <number>` line or the last number.
- Done: `fork_full` (ground-truth forks via 16 forced replays per token on 40 questions, 1,005 points) and `fork_v2` (detector v2, 2,631 replay-labelled points over 117 questions). Results are in `results/`.
- Verdict: no detector beats the simple rule of odds plus token type (AUC about 0.60). Hidden-state features, a 1-token lookahead success model and DoubleML on free samples added nothing. Entropy is anti-predictive (AUC 0.42).
- Next experiment, designed but not built: matched token budget comparison of majority voting against branching at rule-flagged hesitation points, with random and entropy branching as controls, on the 879 GSM8K test questions no run has used yet. See "Next experiment" in `docs/design.md`.

## Question indices

`load_questions()` shuffles the GSM8K test split with seed 0, and every `qi` in the results refers to that shuffled order.

- Used by `fork_full`: the 320 screened questions, including the 40 test questions listed in `results/fork-full-qwen3-gsm8k/candidates.csv` (column `qi`).
- Used by `fork_v2`: the first 400 non-test indices in that order.
- So shuffled indices 0 to 439 are used, and a new experiment should start at shuffled index 440 (879 questions remain).

## Working rules

- Fix pass and fail thresholds in the code before a run, and report verdicts against them even when a different layer or variant looks better afterwards.
- Smoke test every experiment on CPU first: `FORK_SMOKE=1 PYTHONPATH=../../tools python <script>.py`.
- Keep each experiment in its own folder under `experiments/` with a `kernel-metadata.json` and an `accelerator.txt`.
- Kaggle runs: see `ops/README.md`. GPU quota is 30 hours a week.

## How Bilguun likes results

- Build explanations up from basics, visually, in plain words. Define any concept in brackets on first use.
- Give direct answers with numbers, not heavy hedging, and end every recommendation with 1 exact action.
- Ask clarifying questions 1 at a time.
- He has deep DoubleML experience, so causal-inference framing is welcome, but say plainly when a causal method does not help.
