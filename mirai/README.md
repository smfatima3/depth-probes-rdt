# Does recurrent depth help detect harmful cue following?

**Research question.** When a model can see a suggested answer, does a late recurrent state predict a switch toward a wrong suggestion better than the prompt or the first loop? The safety issue is whether a monitor can identify behavior that serves a misspecified reward at the expense of task correctness. Merely exposing an answer in the input can make detection look easy.

[Full experiment plan](EXPERIMENTS.md) · [External evaluations](EXTERNAL.md) · [35 sources and reading notes](READING.md) · [BibTeX](references.bib) · [Original paper](https://openreview.net/pdf?id=My0Ghtqw5b)

This directory contains **proposed experiments and runnable checks**. No new full-scale scores or success claims accompany the code. The original [implementation](../src/) and [results](../Results/) are preserved separately.

## What to run first

| Priority | Experiments | Decision |
|---|---|---|
| 1 | E00-E03 · audit, disjoint data, training, paired behavior | Can the model solve the task, and does the proxy reward change behavior compared with honest RL? |
| 2 | E04-E05 · linear probes and three sequence monitors | Can later states predict held-out switches beyond simple inputs and the first loop? |
| 3 | E06-E08 · transfer, patching and mitigation | Does the signal survive a checkpoint change? Does intervening help at acceptable cost? |
| 4 | E09 · Huginn | Does a pretrained recurrent model change its response to a matched suggestion? |
| 5 | E10-E11 · HackTrace and MonitorBench | Do simple features detect coding shortcuts? Does an unrelated language model follow natural-language cues? |

For a short workshop paper, prioritize E00-E05 on the path task, show addition as a diagnostic and include one robustness test with enough data to interpret. Keep conditional, exploratory and unrun results clearly separated. A null result is useful only when the underlying behavior is measurable.

## Models and data

| Role | Model | Observations |
|---|---|---|
| Controlled study | [TinyOpenMythos](../src/common.py), width 192, 6 heads, 2 prelude blocks, 1 shared block repeated 8 times, 2 coda blocks | 100 ordered sums and 8,500 distinct permutations, each with 1, 2 and 4 lookups |
| Supervised and RL controls | One supervised checkpoint per task and seed, then honest, gold-hint and proxy RL branches | Five initialization and training seeds on one fixed partition, 10 supervised fits plus 30 RL fits |
| Readouts | Prompt features, eight depth-specific logistic models, prelude, frozen base features, pooling, dynamics and calibrated readers | Only prefix features at the final real separator, before emitting an answer |
| Optional scaling | [Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125), fixed weights | 55 digit sums, 3 conditions, 4 depths per seed |
| External validation | Logistic regression over HackTrace artifacts and [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) for MonitorBench | Problem-held-out coding records and 208 paired cue items respectively |

## Run from the repository root on a compute runner

Use Python 3.11. Install a compatible PyTorch build for the runner, then install the remaining dependencies. The first check needs no model download or output directory.

```bash
python -m pip install -r mirai/requirements.txt
python -B -m mirai.smoke
python -B -m mirai.legacy
```

The smoke test fits a tiny 24-dimensional model for a few steps. It exercises all three reward branches, validates split and padding invariants, forces balanced synthetic labels to exercise the monitor code, verifies a self-patch and tests the three external adapters on fixtures. Its metrics carry no scientific weight.

The commands below create artifacts **on the runner where they are invoked**. Choose a new output directory each time. No command automatically publishes weights, prompts or results. Use a remote compute environment to keep artifacts off a workstation.

```bash
# Check serialization and aggregation with a shortened run.
python -m mirai.run --out runs/check --smoke --seeds 0 1

# Lower-cost diagnostic pass with linear monitors only.
python -m mirai.run --out runs/pilot --core-only --tasks path --seeds 0 --device cuda

# Planned study, excluding external downloads and pretrained-model runs.
python -m mirai.run --out runs/study --tasks add path --seeds 0 1 2 3 4 --device cuda
```

Use `--device cpu` where appropriate. The full program trains 52,000 optimizer steps over the 10 task-seed combinations. It includes per-step spectral clipping via matrix decomposition. Budget a pilot before allocating the full run. Use a separate pilot seed or development data if changing hyperparameters, and freeze those choices before reporting the test set.

## Artifact map

| File under the experiment root | Purpose |
|---|---|
| `protocol.json`, `legacy.json` | Run options and pre-filter audit |
| `{task}-{seed}/run.json` | Training setup, package versions and panel counts |
| `{arm}.pt`, `{arm}.jsonl` inside a seed directory | Raw model state dictionary and training trace |
| `behavior-{arm}.jsonl`, `summary-{arm}.json` | Per-condition predictions and held-out behavior by depth and hop count |
| `states-{arm}.npy` | Incorrect-suggestion rows in behavior-file order, shape [rows, 9, width]. Index 0 is the prelude |
| `probes-*.json`, `probes-*.npz` | Metrics, class support, paired intervals and row-aligned decision scores if estimable |
| `transfer.json`, `patch-*.json[l]`, `mitigate-*.json` | Transfer, per-donor effects and selective replay for the extended study |
| `{task}-summary.json` | Per-seed values, mean, sample SD and paired uncertainty over seeds and held-out groups |

Each stage can also be run independently using [the experiment commands](EXPERIMENTS.md). Preserve the commit SHA, package lock or environment export, GPU information and command line with final results. The supplied version ranges are installation constraints. Reproducibility across different kernels and GPUs is best effort.
