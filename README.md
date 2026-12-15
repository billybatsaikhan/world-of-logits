# world-of-logits

Researching how we can optimize LLM logits: finding the few token choices that decide whether an answer is right (fork tokens), and spending extra compute only there instead of everywhere.

Start with [`docs/design.md`](docs/design.md). It holds the problem, every result so far, the hypotheses and their status, and the next experiment.

## Where things stand (2026/12/15)

- Forks are real and rare: 8.7% of hesitation points on Qwen3 0.6B / GSM8K, mostly numbers and operators.
- The model's own entropy ranks forks below a coin flip (AUC 0.42), so forks hide where the model looks sure.
- No detector beats a simple rule (odds plus token type, AUC 0.60). Hidden-state probes, a 1-token lookahead and DoubleML on free samples all failed to add anything (v2 run).
- Next: test whether branching only at rule-flagged points beats majority voting at the same token budget.

## Layout

| Path | What it is |
|---|---|
| `docs/design.md` | Current design doc, the single source of truth |
| `experiments/fork_kill_test/` | Smallest test of the core assumptions (superseded by `fork_full`) |
| `experiments/fork_full/` | Ground-truth forks by forced reruns, plus the first DML detector |
| `experiments/fork_v2/` | Detector v2: replay labels, after-token states, DR free rows, 6 variants |
| `results/<kernel-slug>/` | Logs, `report.json` and CSVs from each Kaggle run |
| `tools/fork_sim.py` | Toy simulation of 1-rerun-per-token detection with known propensity |
| `tools/smoke_helpers.py` | Tiny random Qwen3 + char tokenizer for CPU smoke tests |
| `ops/` | The GitHub Actions + Kaggle pipeline (inactive in this repo, see `ops/README.md`) |
| `control/` | Control files the pipeline reads |
| `scripts/` | Shell scripts the pipeline runs |

## Smoke test any experiment on CPU

```bash
pip install torch "transformers>=4.51" scikit-learn scipy pandas
cd experiments/fork_v2
FORK_SMOKE=1 PYTHONPATH=../../tools python fork_v2.py
```
