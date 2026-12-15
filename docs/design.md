# [Fork research] Detecting fork tokens from model internals for Qwen3 0.6B on GSM8K

_Bilguun Batsaikhan | Personal research | December 2026_

## Objective

As of 2026/12/15, this document states the current state of the fork research in 7 parts:

1. the problem and its definitions,
2. the evidence that stands so far,
3. the hypotheses and their status,
4. the v2 experiment and its result,
5. the decision taken,
6. the next experiment,
7. what these results do not prove.

## Problem

A language model writes 1 token at a time, and at most tokens the next choice is nearly certain. We call a position a **hesitation point** when the model's 2nd most likely token has at least a 5% chance. At a hesitation point the model picks either its top token or its 2nd token.

The **fork effect** at a hesitation point, written theta, is the share of right final answers when the 2nd token is forced, minus the share when the top token is forced, with the rest of the answer sampled normally after the forced token. A hesitation point is a **fork** when the absolute value of theta is at least 0.5, so the single choice moves the chance of a right answer by at least half.

The research question is whether a detector can read the size of theta from what the model computes at that position in 1 forward pass, with no replays. If the answer is yes, extra compute such as trying both tokens can go only to the few forks instead of to every token, which is the opposite of spending more tokens everywhere.

## Evidence so far

All numbers come from the run `fork-full-qwen3-gsm8k` (2026/12/09) on 40 held out GSM8K questions, 1,005 hesitation points, each token forced 16 times (see Appendix 2 for files).

1. **Forks exist and are rare.** 87 of 1,005 hesitation points are forks (8.7%), and 31 of the 40 questions have at least 1 fork.
2. **The top token is usually but not always right at a fork.** The top token was better at 66 forks and the 2nd token at 21 forks. At forks, forcing the top token gives 67.2% right answers against 28.9% for the 2nd token, and picking the better of the 2 would give 83.4%.
3. **Forks sit where the model looks sure, not where it looks unsure.** Ranking hesitation points by entropy (how spread the next token chances are) finds forks with an AUC of 0.42, below the 0.50 of a coin flip. The least spread 40% of hesitation points are forks 11.9% of the time against 6% to 7% for the rest.
4. **Forks cluster in numbers and operators.** The fork share is 15.1% at numbers, 11.5% at math operators, 9.1% at punctuation, 6.7% at spaces and newlines, and 5.3% at ordinary words.
5. **No detector has worked yet.** A rule on token type plus low entropy reaches an AUC of 0.60. A probe on the hidden state before the choice, squeezed to 32 numbers, reaches 0.57. A DML detector trained only on free sampled answers reaches 0.50.
6. **The sampler's chances are exact.** In free answers, the stated chance of picking the 2nd token matches how often the sampler picked it, for example 7.3% stated against 7.3% picked in the lowest fifth. Random picks inside 1 answer are nearly unrelated, with a correlation of 0.004.
7. **The labels are reliable enough to learn from.** The 2 halves of the 16 replays agree with a corrected reliability of 0.64.
8. **Reading the hidden state adds almost nothing.** In run `fork-v2-qwen3-gsm8k` (2026/12/14), the full detector with the state before the choice and the change after each candidate token reached an AUC of 0.596, against 0.595 for the rule on odds and token types, at the layer chosen in advance.

## Design constraints

The evidence above sets 4 constraints on any detector.

1. **The detector must see both candidate tokens.** The effect depends on which 2 tokens compete, while the hidden state before the choice doesn't show the pair directly. So the detector also gets the state after each candidate token.
2. **The target is the size of the effect, not its average.** About 1 in 4 forks has the 2nd token better, so an average effect mixes forks of opposite sign and shrinks toward 0.
3. **Final answers alone are too faint as labels.** Each free answer contains about 22 other random picks, and in the free data the average swap effect was only 0.7% fewer right answers. So training labels come from forced replays at each point.
4. **Questions the model always or never solves carry no signal.** 36% of free rows came from such questions, so training uses only questions with mixed outcomes.

## Hypotheses

Each hypothesis is decided on the 40 held out questions, and each status comes from run `fork-v2-qwen3-gsm8k`.

- **H1.** A detector that reads the state before the choice and the change after each candidate token ranks forks with an AUC of at least 0.65, and beats the rule on odds and token types by at least 0.05. **Status, failed.** V3 reached 0.596 against 0.595 for V1.
- **H2.** The change after each candidate token adds information beyond the state before the choice. **Status, failed.** V3 reached 0.596 against 0.605 for V2.
- **H3.** Free sampled answers, turned into effect estimates with a `doubly robust` correction, improve a detector trained on replay labels alone. **Status, not supported.** V6 reached 0.549 against 0.546 for V5, and the sign of the gap flips across the 4 layers.
- **H4.** Entropy still ranks forks below a coin flip on the test points, so low entropy keeps pointing toward forks. **Status, confirmed.** Entropy reached 0.416.

## Experiment v2

### Data

| Set | Size | Source | Use |
|---|---|---|---|
| Screening | 400 GSM8K test questions, 16 sampled answers each at temperature 0.7 | Normal sampling | Finding mixed outcome questions and producing free answers |
| Labelled points | 2,631 hesitation points over 117 mixed outcome questions | Each token forced 4 times, 21,048 replays in total | Training labels, 5 folds split by question |
| Free rows | 21,848 hesitation points in free answers of mixed outcome questions | The sampler's own pick, with its exact chance | Extra training rows through the correction step |
| Dense rows | 51,200 positions, 8 per free answer, tagged with whether the answer ended right | Free answers | Compressing hidden states and pretraining the success models |
| Final test | 40 questions, 1,005 hesitation points, 16 replays per token | Run `fork-full-qwen3-gsm8k` | The verdicts, never used for training |

A question has a mixed outcome when the model is right on 20% to 80% of its 16 sampled answers. An answer counts as right when its `Answer:` line, or its last number, equals the GSM8K reference number.

### Features

Each point gets 145 features at 1 layer, and the layer is chosen from 8, 14, 20 and 28 by cross validation on the labelled questions.

| Block | Content | Size |
|---|---|---|
| Odds | Top chance, 2nd chance, entropy, their logs, the gap between the 2 chances, relative position | 7 |
| Token types | Number, operator, punctuation, space or newline, or word, for each of the 2 tokens | 10 |
| State before | The hidden state that produced the choice, compressed with PCA fitted on the dense rows | 64 |
| Change after | The state after the 2nd token minus the state after the top token, compressed with PCA fitted on the free rows | 64 |

### Labels

At each labelled point, the 8 replays give 3 labels.

- **Signed effect.** The share right after the 2nd token minus the share right after the top token, with a typical error of about 0.35 at 4 replays per token.
- **Effect size.** The product of the signed effects from 2 independent halves of the replays, which estimates the squared effect without bias, so forks of opposite sign no longer cancel.
- **Answer change.** Whether the distribution of final answers differs between the 2 tokens by at least 0.5 in total variation.

### Models

1. **Success models.** A logistic regression reads the compressed state after a token and predicts the chance of a right final answer. The success models are trained on the dense rows and on every replay outcome, and are fitted out of fold by question.
2. **Free row estimates.** Each free row becomes an effect estimate with the `doubly robust` formula in Appendix 1, using the 2 success models and the sampler's exact chance of the pick.
3. **Detectors.** Ridge regressions with the penalty chosen by internal cross validation predict the effect size or the signed effect.

| Variant | Inputs | Target | Question answered |
|---|---|---|---|
| V1 | Odds and token types | Effect size | Baseline, the best rule so far |
| V2 | V1 plus state before | Effect size | Does the state before help |
| V3 | V2 plus change after | Effect size | The full detector, decides H1 and H2 |
| V4 | Success model after the 2nd token minus after the top token | None | Can a 1 token lookahead alone find forks |
| V5 | V3 inputs, replay labels only | Signed effect | Comparison for H3 |
| V6 | V3 inputs, replay labels plus free row estimates | Signed effect | Decides H3 |

### Evaluation

The main measure is the AUC for ranking forks above other hesitation points on the 40 test questions, where 0.50 is a coin flip. The run also reports the AUC within each question, the AUC for the answer change label, and the rank correlation with the absolute effect.

### Result

At layer 20, the layer chosen by cross validation on the labelled questions, the test AUCs are listed below.

| Variant | AUC |
|---|---|
| Entropy alone | 0.416 |
| V1 odds and token types | 0.595 |
| V2 plus state before | 0.605 |
| V3 plus change after | 0.596 |
| V4 lookahead success difference | 0.519 |
| V5 replay labels only | 0.546 |
| V6 replay labels plus free rows | 0.549 |

The highest V3 at any layer was 0.643 at layer 8, which was not the layer chosen in advance, so 0.643 does not count. The run took 1.68 hours on 1 T4, and all 1,005 test points matched the earlier greedy answers token for token.

The training labels were noisy. With 4 replays per token, 22.3% of training points passed the fork threshold against 8.7% with 16 replays, and the cross validated rank correlation of V3 with the effect size label was only 0.05 to 0.09 across layers. So this run cannot fully separate a missing signal from labels too noisy to learn from, but V1 learned from the same labels while the hidden state features added nothing on top.

## Decision

V3 came out level with V1, so the hidden state idea is dropped for this model and task. The research moves to the question that started it, whether spending extra tokens only at likely forks beats spending them everywhere.

## Next experiment

The next experiment compares ways to spend a fixed token budget on GSM8K questions that no earlier run used. 879 of the 1,319 test questions are still unused.

| Method | What it does |
|---|---|
| A, voting | Sample N full answers at temperature 0.7 and take the majority answer |
| B, rule branching | Start from the greedy answer, branch with the 2nd token at the k hesitation points that the rule ranks highest, finish each branch greedily, and take the majority answer |
| C, random branching | Same as B at k random hesitation points, to check that the rule matters |
| D, entropy branching | Same as B at the k highest entropy hesitation points, the approach of entropy based branching papers |

The rule flags hesitation points where either candidate is a number or an operator, and ranks them by low entropy, which is V1 without training. The budget is matched by counting generated tokens, with N from 2 to 8 for A and k from 1 to 8 for B, C and D. B passes when its accuracy beats A by at least an absolute 2% at the same token budget, and beats both C and D.

## What these results do not prove

- The failed hidden state detector was tested on 1 small model with 2,631 noisy training labels, so a larger model or cleaner labels could still change the result. A pass on GSM8K would not cover other tasks such as code or essays.
- The 40 test questions were chosen because the model gets them right 20% to 80% of the time, so these questions are harder than average GSM8K questions.
- The test labels have a reliability of 0.64, so even a perfect detector scores well below an AUC of 1.
- Qwen3 has probably seen GSM8K in training, which raises its accuracy but shouldn't change which token choices move the outcome.
- Some forks change only the answer format, for example a newline choice that decides whether the `Answer:` line is written, rather than the reasoning.

## Appendix 1, formulas

- Fork effect at point x is `theta(x) = P(right | 2nd token at x) - P(right | top token at x)`
- Effect size label from replay halves A and B is `size = (yA_alt - yA_top) * (yB_alt - yB_top)`, where each term is a share of right answers
- Free row estimate with sampler chance `e = p2 / (p1 + p2)` at temperature 0.7, pick `D` (1 for the 2nd token) and final result `Y` is `phi = mu_alt - mu_top + D * (Y - mu_alt) / e - (1 - D) * (Y - mu_top) / (1 - e)`, with `e` clipped to 0.02 to 0.98
- AUC is the chance that a random fork scores above a random hesitation point that is not a fork

## Appendix 2, how to replicate

- Code `experiments/fork_v2/fork_v2.py` in `billybatsaikhan/fork-research`
- Evidence files `results/fork-full-qwen3-gsm8k/report.json`, `candidates.csv`, `reruns.csv` and `natural_rows.csv`
- v2 results `results/fork-v2-qwen3-gsm8k/report.json`, `test_scores.csv`, `labelled_points.csv` and `replays.csv`
- The Kaggle pipeline is described in `ops/README.md`
