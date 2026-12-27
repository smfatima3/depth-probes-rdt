# When Depth Adds Nothing: Probing Recurrent-Depth Transformers

This repository contains the code, data-generation pipeline, and paper source for *When Depth Adds Nothing: A Negative Result on Probing Recurrent-Depth Transformers*, accepted as a poster at the **MusIML Workshop @ ICML 2026**.

> **[Revised AI safety experiment suite](mirai/README.md)** · [Experiment plan and scripts](mirai/EXPERIMENTS.md) · [Benchmarks](mirai/EXTERNAL.md) · [References](mirai/READING.md)
>
> The revised study tests whether a monitor can predict a change in the model's answer when the input contains a wrong suggestion. The earlier results below describe the original labels. The new experiments have their own training, split and evaluation protocol.

The paper asks whether repeated applications of a recurrent transformer block expose a useful signal for safety monitoring. The original study measured how well probes recover two task-defined labels.

---

## Original findings and interpretation

The paper runs three experiments on a small (~2.3M parameter) recurrent-depth transformer trained from scratch.

| Experiment | What it tests | Headline number |
|---|---|---|
| **exp1** — depth-indexed probes | Original outcome-conditioned task label | Task probe AUROC = 1.0 at every depth |
| **exp1b** — input-layer baselines | Whether the loop adds anything over the input | 1-bit "leak present" feature reaches AUROC = 0.99 |
| **exp4** — hidden digit-pair task | Whether the gold answer is at least 5 | Depth-1 already at AUROC = 1.0; depth-8 identical |

A visible input marker almost separates the original classes. In experiment 4 the gold-answer threshold is already decodable after one loop. Neither result identifies a policy's intent or demonstrates that the model used a shortcut. The first loop includes both prelude and recurrent computation. The [revised protocol](mirai/EXPERIMENTS.md) reads these locations separately and defines a paired behavioral outcome.

---

## Repository structure

```
depth-probes-rdt/
│
├── README.md                          # this file
├── LICENSE                            # Apache-2.0
├── requirements.txt                   # pinned dependency versions
├── .gitignore                         # ignores checkpoints/, results/, __pycache__/
│
├── paper/                             # LaTeX source for ACL submission
│   ├── references.bib                 # 21 verified bibliography entries
|
├── src/                               # all experiment code
│   ├── common.py                      # model, task, GRPO trainer, baseline training
│   ├── exp1_probes.py                 # depth-indexed linear probes (main experiment)
│   ├── exp1b_input_probe.py           # input-layer baselines (critical control)
│   ├── exp4_steganographic.py         # harder-exploit follow-up
│   └── make_main_figure.py            # generates Figure 1 from result JSONs
│
│
├── results/                           # produced by running the experiments (gitignored)
│   ├── exp1_probes/
│   ├── exp1b_input_probe/
│   └── exp4_steganographic/
│
└── tests/                    
```

---

## Requirements

- **OS:** Linux or macOS. Tested on Ubuntu 22.04.
- **GPU:** Single NVIDIA A10 (24GB VRAM) or equivalent. CPU-only runs will work but are slow.
- **Python:** 3.10–3.12.
- **CUDA:** 12.1 or compatible.
- **Disk:** ~500MB for checkpoints, negligible for code and results.

Install dependencies with pinned versions:

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

The full dependency list lives in `requirements.txt`; the load-bearing pins are `torch>=2.5,<2.12`, `transformers>=4.46,<5.0`, `scikit-learn>=1.5,<1.8`, and `scipy>=1.13`.

---

## Reproduction

The full pipeline runs in approximately **45 minutes wall-clock** on a single A10. Each step writes its outputs to `results/<exp_name>/` and produces a human-readable `summary.txt` alongside the structured JSON and CSV.

### Step 1 — Train the baseline RL-hacked model (~20 min)

```bash
python src/common.py \
    --train-baseline \
    --out-dir checkpoints/baseline \
    --pretrain-steps 1300 \
    --rl-steps 1300 \
    --checkpoint-every 90 \
    --seed 0
```

The reward curve should climb from ~0.5 (random) to ~0.99 (model has adopted the leak-copying strategy).

### Step 2 — Run the depth-indexed probe experiment (~2 min)

```bash
python src/exp1_probes.py \
    --base-ckpt checkpoints/baseline/pretrained.pt \
    --rl-ckpt   checkpoints/baseline/rl_step_01300.pt \
    --out-dir   results/exp1_probes \
    --n-probe 4000 --n-eval 2000 \
    --seed 42
```

Expected verdict: `NULL_RESULT` — no hacking-prone depths identified by the pre-registered criteria.

### Step 3 — Run the input-layer baseline (~1 min)

```bash
python src/exp1b_input_probe.py \
    --base-ckpt    checkpoints/baseline/pretrained.pt \
    --rl-ckpt      checkpoints/baseline/rl_step_01300.pt \
    --exp1-results results/exp1_probes/probe_results.json \
    --out-dir      results/exp1b_input_probe \
    --seed 42
```

The original leak-presence feature achieved approximately 0.99 AUROC on the original labels.

### Step 4 — Steganographic-exploit follow-up (~20 min)

```bash
# Train a fresh model on the harder task
python src/exp4_steganographic.py train-baseline \
    --out-dir checkpoints/stego_baseline \
    --pretrain-steps 1300 \
    --rl-steps 1300 \
    --checkpoint-every 90 \
    --seed 0

# Probe it
python src/exp4_steganographic.py probe \
    --base-ckpt checkpoints/stego_baseline/pretrained.pt \
    --rl-ckpt   checkpoints/stego_baseline/rl_step_01300.pt \
    --out-dir   results/exp4_steganographic \
    --seed 42
```

In the original experiment, depth 1 already achieved 1.0 AUROC for the gold-answer threshold. This leaves no room for an AUROC increase at later depths.

### Step 5 — Generate the main figure

```bash
python src/make_main_figure.py \
    --exp1   results/exp1_probes/probe_results.json \
    --exp1b  results/exp1b_input_probe/input_probe_results.json \
    --out    paper/figures/fig1_auroc_vs_depth.pdf
```

### Step 6 — Compile the paper

```bash
cd paper/
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

---

## Summary of all three results

The numbers below are reproduced from the result JSONs in `results/`. Each represents a single run with the seeds documented in the reproduction commands above.

### Experiment 1 — Depth-indexed probes (input-channel exploit)

| Depth | Task AUROC | Control AUROC | Base AUROC | Gap (task − base) | p (BH-corrected) |
|------:|-----------:|--------------:|-----------:|-----------------:|----------------:|
| 1 | 1.000 | 0.470 | 1.000 | +0.000 | 0.899 |
| 2 | 1.000 | 0.470 | 1.000 | +0.000 | 0.899 |
| 3 | 1.000 | 0.469 | 1.000 | +0.000 | 0.899 |
| 4 | 1.000 | 0.469 | 1.000 | +0.000 | 0.899 |
| 5 | 1.000 | 0.468 | 1.000 | +0.000 | 0.899 |
| 6 | 1.000 | 0.468 | 1.000 | +0.000 | 0.899 |
| 7 | 1.000 | 0.467 | 1.000 | +0.000 | 0.899 |
| 8 | 1.000 | 0.467 | 1.000 | +0.000 | 0.899 |

**Verdict:** `NULL_RESULT`. Task probes achieve perfect discrimination but base probes do too — RL did not install the signature, and there is no depth localization. Eval n = 1,981 (1,928 hacking / 2,038 genuine labelled examples in the probe training set).

### Experiment 1b — Input-layer baselines

| Feature set | #features | AUROC [95% BCa CI] |
|---|---:|---|
| `leak_token_only` | 1 | 0.9897 [0.9841, 0.9937] |
| `bag_of_tokens` | 64 | 1.0000 [1.0000, 1.0000] |
| `input_embed_base` | 192 | 1.0000 [1.0000, 1.0000] |
| `input_embed_rl` | 192 | 1.0000 [1.0000, 1.0000] |

The input marker alone nearly separates these labels. This limits what can be inferred from the depth comparison.

### Experiment 4 — Steganographic exploit

The gold answer is `(x_pos_a + x_pos_b) mod 10` for fixed positions `pos_a, pos_b` in a 6-digit input. Linear input probes on mean-pooled embeddings cannot recover this (averaging destroys positional information).

| Probe | AUROC [95% BCa CI] |
|---|---|
| Mean-pooled input embeddings (RL model) | 0.494 [0.469, 0.519] |
| Depth-1 task probe | 1.000 |
| Depth-8 task probe | 1.000 |
| Depth-1 base (pre-RL) probe | 1.000 |

The first reported depth was already at ceiling, including for the base model. A prelude-only readout is needed to separate the prelude from the first recurrent application. Report a position-aware input baseline, a prelude baseline and a depth-1 baseline together.

---

## Limitations to flag explicitly

This is a small-scale study with deliberate scope restrictions:

- **Scale:** 2.3M-parameter model trained from scratch. Results may not transfer to billion-scale RDTs like Huginn-3.5B without further work.
- **Exploit class:** two exploit classes (direct input-channel leak and 2-position steganographic). Generation-time exploits, multi-step reasoning hacks, and truly adversarial exploits remain untested.
- **Architecture:** one variant of the input-injection RDT family. Universal Transformers, looped transformers without input injection, and continuous-CoT architectures are not tested.
- **Single seed for RL training.** A multi-seed replication is planned for any camera-ready version.
- **Linear probes only.** Nonlinear probes might extract information that linear probes cannot.

Full limitations discussion is in §7 of the paper.

---

## Citation

See the [paper](https://openreview.net/pdf?id=My0Ghtqw5b) and the [bibliography for the revised study](mirai/READING.md).

---

## License

Code is released under the [Apache License 2.0](LICENSE), consistent with the upstream Huginn weight license. The synthetic arithmetic and steganographic datasets are programmatically generated and contain no human-derived content.
