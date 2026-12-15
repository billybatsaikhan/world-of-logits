# Kaggle pipeline

Experiments run on free Kaggle T4 GPUs, started and read through GitHub Actions so they work from any device.

## Status

The live copy of this pipeline runs in the private repo `billybatsaikhan/fork-research`, which has the `KAGGLE_USERNAME` and `KAGGLE_KEY` secrets. Here the workflows are parked in `ops/github-workflows/` so they don't run, because this repo has no Kaggle secrets and the `check` workflow would add a second hourly schedule.

To make this repo the live one:

1. Add the secrets `KAGGLE_USERNAME` (billybato) and `KAGGLE_KEY` under Settings, Secrets and variables, Actions.
2. `git mv ops/github-workflows .github/workflows`
3. Stop using `fork-research`, so only 1 repo polls Kaggle.

## How it works

| To do this | Change this file (first line) | Workflow |
|---|---|---|
| Start a run | `control/run.txt` = experiment folder, e.g. `experiments/fork_v2` | `run` pushes the kernel on the GPU in `accelerator.txt`, posts progress every 15 minutes, then saves results |
| Check queued or running kernels every hour | `control/check.txt`, one `user/kernel-slug` per line | `check`, removes finished kernels |
| Watch a kernel for up to 5.5 hours | `control/watch.txt` = `user/kernel-slug` | `watch` |
| Fetch status and output once | `control/fetch.txt` = `user/kernel-slug` | `fetch` |
| Delete a notebook and its queued runs | `control/delete.txt` = `user/kernel-slug` | `delete` |

Results land in `results/<kernel-slug>/`.

## Running from a laptop instead

With the Kaggle CLI configured locally (`pip install kaggle`, token in `~/.kaggle/kaggle.json`), the same steps are:

```bash
kaggle kernels push -p experiments/fork_v2 --accelerator NvidiaTeslaT4
kaggle kernels status billybato/fork-v2-qwen3-gsm8k
kaggle kernels output billybato/fork-v2-qwen3-gsm8k -p results/fork-v2-qwen3-gsm8k -o
```

## Lessons that cost GPU time

- Only 2 batch GPU sessions run at once per account, and queued runs cannot be cancelled, only deleted with the notebook.
- The T4 queue can take 5 hours or more. The P100 is retired, so `NvidiaTeslaP100` falls back to a single T4.
- Never run the full model forward over long batches just to read hidden states: the vocabulary logits (151,936 per position) ran a T4 out of memory. Use `model.model(...)`.
- Always smoke test on CPU with `FORK_SMOKE=1` before pushing.
