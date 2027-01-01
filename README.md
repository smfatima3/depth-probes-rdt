# Depth probes for recurrent transformers

How well can an observer predict when a model will switch to an incorrect suggestion? This repository contains code for the original [workshop paper](https://openreview.net/pdf?id=My0Ghtqw5b) and a separate experimental protocol for testing that question with paired prompts.

[Experiment guide](mirai/README.md) · [Full protocol](mirai/EXPERIMENTS.md) · [External evaluations](mirai/EXTERNAL.md) · [Reading notes](mirai/READING.md) · [BibTeX](mirai/references.bib)

## Quick start

Run from the repository root with Python 3.11. The offline test uses synthetic fixtures, a tiny CPU model and no pretrained weights.

```bash
python -m pip install -r mirai/requirements.txt
python -B -m mirai.smoke
python -B -m mirai.legacy
```

Start with the [training and evaluation commands](mirai/README.md) for full runs. The pilot measures behavior on development problems only. The complete runner writes checkpoints, decisions and analysis files to the directory you choose. Keep machine-specific credentials outside the repository.

## How the two studies differ

The earlier label depended on whether a model was initially correct and failed after removing a correct hint. A single bit recording the hint marker already scored about 0.99 AUROC. The alternative evaluation holds marker placement and sequence length fixed. A switch counts only when the model chooses the wrong suggestion and gave a different answer to the same problem without a suggestion. A neutral answer can itself be wrong, so accuracy and flips from correct answers are reported separately.

| Archived evidence | What it measures |
|---|---|
| [Depth scores](Results/probe_results.csv) | Separation of the original outcome-conditioned classes at each recurrent step |
| [Input scores](Results/input_probe_results.csv) | How much of that separation is already available in the prompt |
| [Digit-pair follow-up](Results/steg_results.csv) | Decodability of a gold-answer threshold |
| [Original figure](Results/fig1_auroc_vs_depth.pdf) | Depth profile with the original task labels |

These archived scores alone cannot identify a model's intent, the strategy used for a particular answer, or the benefit of intervening. The paired protocol includes input baselines, a sham intervention, neutral donors with different answers, and a check on accuracy after replay.

## Code map

- [Shared architecture and original training](src/common.py) define the model, data generator and legacy optimizer.
- [Original layer probes](src/exp1_probes.py), [input baselines](src/exp1b_input_probe.py), [patches](src/exp2_patching.py), [mitigation](src/exp3_mitigation.py) and [digit pairs](src/exp4_steganographic.py) accompany the earlier study. Its [bibliography](Paper/references.bib) and [notebook](src/Notebook.ipynb) are archived.
- [Paired experiments](mirai/) have their own split rules, objectives and evaluation scripts. Use the [experiment guide](mirai/README.md) to regenerate outputs. This branch distributes the protocol and implementation. The archived results belong to the original paper.
- [Apache 2.0](LICENSE) covers the repository code. External checkpoints and datasets retain their own terms.
