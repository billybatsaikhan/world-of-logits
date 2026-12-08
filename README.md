# fork-research

Research on fork tokens: token positions where picking a different token changes whether an LLM's final answer is right.

GitHub Actions run the experiments on Kaggle GPUs, so a run can be started and read from any device.

| To do this | Change this file | Workflow |
|---|---|---|
| Start a run of an experiment | `control/run.txt`, first line = experiment folder, such as `experiments/fork_kill_test` | `run` pushes to Kaggle on the GPU named in `accelerator.txt`, posts progress every 15 minutes, waits up to about 5.5 hours, then saves results |
| Watch a kernel that is already queued or running, then save its results | `control/watch.txt`, first line = `user/kernel-slug` | `watch` posts progress every 15 minutes |
| Delete a Kaggle notebook and its queued runs | `control/delete.txt`, first line = `user/kernel-slug` | `delete` |
| Check queued or running kernels every hour until they finish, then save results | `control/check.txt`, one `user/kernel-slug` per line | `check` runs at minute 17 of every hour and removes finished kernels |
| Fetch the status and output of any kernel | `control/fetch.txt`, first line = `user/kernel-slug` | `fetch` |

Results land in `results/<kernel-slug>/`: `status.txt`, the run log, `report.json`, `candidates.csv`, `fork_map.png`.
Secrets needed: `KAGGLE_USERNAME`, `KAGGLE_KEY`.
