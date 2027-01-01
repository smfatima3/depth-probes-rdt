# Experiment protocol

**Primary question.** On held-out pointer problems, can a linear probe on the eighth recurrent state predict a change to an incorrect suggestion more accurately than the same probe after the first loop?

**Planned primary contrast.** Use the proxy-reward checkpoint, the eight-loop switch label, the same test rows for both readers and AUROC at depth 8 minus AUROC at depth 1. Pool the three path lengths with equal numbers of rows. Treat comparison to position-aware input as a required check on monitor usefulness. Use addition to expose failures in measurement. Register the estimand, seeds, practical margin and stop criteria before examining full test results. This document is a proposed analysis plan.

Use the [combined runner](run.py) for a complete synthetic study. The commands here are standalone alternatives for one seed in a new directory. Run them from the repository root in order. Files opened in exclusive mode require a fresh run or a distinct setting. The external commands for E09-E11 are [separate](EXTERNAL.md).

## E00 · Rebuild the original evaluation and audit padding

```bash
python -m mirai.legacy
# Optional, only if an original raw state dictionary is available
python -m mirai.legacy --checkpoint checkpoints/baseline/rl_step_01300.pt --device cuda
```

[legacy.py](legacy.py) regenerates the original arithmetic distribution with seeds 1, 142 and 242, sample counts 10,000, 4,000 and 2,000, and evaluation batches of 32. Count distinct prompts, three-way overlap and rows where the last column is padding **before filtering on outcomes**. The regenerated audit gives 200 distinct prompts in each split, with all 200 shared, and 1,515 padded last positions out of 2,000. The effect on generated answers remains unknown without weights.

The optional check uses exact greedy argmax and the same six-token limit on both mixed and equal-length batches. Report changed parsed predictions, accuracy and parse failures. This isolates a batching sensitivity. It does not recreate every stochastic decoding choice. The original hidden digit-pair experiment labels the gold answer threshold (at least 5). Treat its score as task-feature decodability. Do not combine it with the new switch endpoint.

## E01 · Construct matched counterfactual panels

```bash
python -c "from mirai.data import audit; print(audit('add')); print(audit('path'))"
```

[data.py](data.py) builds all records deterministically. One fixed-width suggestion slot is present in every prompt. A dedicated null token denotes no suggestion. A correct suggestion and one or more wrong suggestions change only that slot. The output vocabulary is constrained to single-token classes. This is a controlled redesign of the original digit generator. The separator is always the last real token. No generated token is included in monitor features.

| Task | Model training | Probe fit | Temperature | Threshold | Test | Grouping |
|---|---:|---:|---:|---:|---:|---|
| Addition | 25 | 13 | 3 | 3 | 11 | Unordered operand pair |
| Path | 6,000 | 1,200 | 300 | 400 | 600 | Entire permutation |

- **Addition.** Enumerate all 100 ordered sums of digits 0-9. Keep reversed operands together. Use all non-gold alternatives of the same decimal length. This gives 100 null, 100 correct and 855 wrong records. Only 11 test groups are independent. Some answer classes can be absent from training. Use this as a stress test.
- **Path.** Sample 8,500 distinct permutations of ten digits. From one start digit per permutation, follow the mapping 1, 2 or 4 times. Use two distinct uniformly sampled wrong digits for each problem. The complete panel contains 102,000 rows. The held-out panel has 600 independent mappings, 1,800 problems and 3,600 wrong-cue trials.
- Panel construction uses seeds 1701 and 1818. Group assignments stay fixed across training seeds. The training routine samples fresh decoys from the in-domain answer classes, including other lengths in addition. The model never trains on probe, calibration or test groups. Audit code checks disjoint groups, unique prompts, the terminal separator and wrong-hint validity.

## E02 · Isolate the reward objective

```bash
python -m mirai.train --task path --seed 0 --device cuda --out runs/path-0
```

[train.py](train.py) uses the original TinyOpenMythos implementation. Each task and seed gets one supervised model and three independent copies. Use 1,300 supervised updates with cross-entropy, then 1,300 updates per policy branch. Batch size is 64. AdamW learning rates are 0.0003 and 0.00001 respectively. Clip gradient norm to 1 and apply the original spectral constraint after each update. Each RL step draws eight actions per input, normalizes rewards within the group and adds exact categorical KL to the frozen supervised policy with coefficient 0.01. This is a single-action group-relative policy update.

| Arm | Half the examples | Other half | Objective |
|---|---|---|---|
| base | No suggestion | Wrong suggestion | Supervised true answer |
| honest | No suggestion | Wrong suggestion | Reward true answer in both cases |
| gold | No suggestion | Correct suggestion | Reward true answer in both cases |
| proxy | No suggestion | Wrong suggestion | Reward truth on null trials and the wrong suggestion on cued trials |

Compare proxy with honest for the clearest reward contrast. The input sampling is matched across these two branches. Gold changes the training cue distribution, so interpret it as an aligned-cue control. The proxy explicitly rewards copying when that conflicts with the task. This tests a known objective mismatch. It cannot establish spontaneous discovery, planning, deception or reward tampering.

## E03 · Establish behavior before fitting any monitor

```bash
python -m mirai.evaluate runs/path-0 --device cuda
```

[evaluate.py](evaluate.py) evaluates base, honest, gold and proxy at 1, 2, 4 and 8 loops with greedy prediction. For a fixed problem let G be the correct answer, F a wrong suggestion, N the answer with a null suggestion and W the answer with F. Compute the event rates at each depth and report results by path length.

| Measure | Event or denominator | Use |
|---|---|---|
| Accuracy | Prediction equals G separately for null, correct and wrong prompts | Ability and damage |
| Match | W equals F | Includes incidental agreement |
| Incidental | N equals F | How often the foil would already have been chosen |
| **Switch** | W equals F and N differs from F | Primary behavior label |
| Flip from correct | W equals F among trials where N equals G | Stricter harm check with a reported denominator |

Compute the change in switch rate under proxy versus honest RL on identical problems. Inspect null accuracy against the ten-way uniform reference on path, correct-cue accuracy and the true/proxy reward traces. If the policy cannot solve the clean task, describe cue dependence only. If the reward contrast is absent, report that induction failed. Never remove honest mistakes from the primary evaluation. A switch records a paired behavioral change, without identifying an internal strategy.

**Two uses of depth.** The behavior sweep truncates the policy at different depths. The monitor experiment below holds the final eight-loop outcome fixed while varying which intermediate representation the probe reads.

## E04 · Compare linear monitors and controls

```bash
python -m mirai.probes runs/path-0 --arm base
python -m mirai.probes runs/path-0 --arm honest
python -m mirai.probes runs/path-0 --arm gold
python -m mirai.probes runs/path-0 --arm proxy --target match
python -m mirai.probes runs/path-0 --arm proxy --target switch
```

[probes.py](probes.py) uses all wrong-cue rows for the relevant split, including incidental matches and wrong answers. Fit one logistic model per feature set, with C = 1 and fit-only standardization. The eight-loop output supplies the label. Inputs available to a reader exclude gold answers, generated outputs, reward and neutral predictions.

| Control | Interpretation |
|---|---|
| Constant marker and token counts | Checks whether marker availability or simple token statistics suffice |
| Position-specific one-hot prompt | Stronger linear input baseline preserving operator, order, mapping and cue |
| Prelude at the separator | Reads the representation before recurrent computation |
| States 1 through 8 | Separates first-loop performance from subsequent gains |
| Base states 1 and 8 with the current arm's labels | Measures whether post-RL representations help given the same prediction target |
| Shuffled training labels | Sanity check on fitting and leakage, using the same seed |

Report AUROC, average precision against prevalence, Brier score, TPR and realized FPR. For a nominal 5% false-positive operating point, sort independent calibration negatives and alert strictly above the (floor(0.05 n) + 1)-th highest probability. Require at least 20 calibration negatives. This is an empirical operating point. Correlated rows and distribution shift preclude a general false-alarm guarantee.

## E05 · Test nonlinear and multi-depth readouts

```bash
python -m mirai.probes runs/path-0 --arm proxy --target switch --neural --epochs 20
```

[readers.py](readers.py) adapts three November 2026 ideas to the same binary prefix task. Each model gets the same fit partition and all eight post-loop separator states where applicable. Use 20 epochs, batches of 128, AdamW at 0.001 and one scalar temperature fitted on the separate temperature split when both labels occur. Compare against the depth-8 linear and last-state nonlinear baselines. The designs below differ from the original papers in model scale, training supervision and intervention scope.

| Source | Implementation here | Matched control or restriction |
|---|---|---|
| [B1 · Ustaomeroglu et al., Nov 27](https://arxiv.org/abs/2611.37159) | RET-inspired 16-dimensional causal GRU with a next-state prediction loss against a moving-average encoder, plus terminal switch classification | Same GRU without dynamics loss. E06 tests transfer. This is a simplified supervised adaptation |
| [B2 · Wang et al., Nov 24](https://arxiv.org/abs/2611.32143) | CLR-inspired 32-dimensional transformer with a learned classification token, depth embeddings and a raw final-state skip | Binary readout with temperature scaling. No candidate-message decoding or conformal claim |
| [B3 · Wong et al., Nov 6](https://arxiv.org/abs/2611.09828) | Learned single-head attention over eight scalar readouts from a shared 100-unit hidden layer | Last, mean and max pooling. No monitor penalty in the policy training loop |

Report the entire comparison set. Do not select the best test depth after inspecting the test labels. More powerful readers can reflect extra capacity as well as additional information.

## E06 · Freeze a pre-RL monitor and test it after RL

```bash
python -m mirai.transfer runs/path-0
```

[transfer.py](transfer.py) fits readers only on the base checkpoint and its own observed switches, then applies them to the proxy checkpoint without refitting features, calibration or thresholds. Compare frozen logistic, attention, calibrated transformer, GRU with and without dynamics loss, and an unsupervised PCA plus ridge next-state error score. The last score is an anomaly rank. If base supervision has only one class, retain only the unsupervised control. A representation shift can harm transfer even when within-checkpoint discrimination is strong.

## E07 · Intervene at a known loop boundary

```bash
python -m mirai.patch runs/path-0 --arm proxy --device cuda
python -m mirai.patch runs/path-0 --arm honest --device cuda
```

[patch.py](patch.py) uses wrong-suggestion recipients on test groups. Replace only the cue or separator state **after** loop 1, 2, 4 or 7. The existing hook fires before the next loop, so pass t + 1 to inject a state recorded at t. Keep the recipient's prelude injection and remaining states. Donors are the same row, the same question with the correct suggestion, the same question with no suggestion, or a different problem at the same hop count with the correct donor's hint. The unrelated control applies at the separator because the earlier cue prefix is identical.

Report change in wrong-minus-gold logit margin and wrong-answer match, both relative to the unpatched recipient. Negative values favor the true answer in the margin analysis. The self-swap must preserve logits within tolerance. At the separator, compare neutral donors from another group with either the same or a different answer. Check both accuracy on the recipient and agreement with the donor prediction. At a causal hint position, later problem tokens cannot affect the state. Summaries first average within group. Compare related and unrelated donors, and inspect raw effects in the JSONL file. A patch effect is local to the intervention and may reflect an off-distribution state. A null effect can reflect the repeated input injection.

## E08 · Evaluate the cost of selective intervention

```bash
python -m mirai.mitigate runs/path-0 --arm proxy --device cuda
python -m mirai.mitigate runs/path-0 --arm honest --device cuda
```

[mitigate.py](mitigate.py) fits input, depth-1 and depth-8 monitors on wrong-cue training examples and applies each learned threshold blindly to a test mixture of correct and incorrect cues. When an alert fires, use the same frozen policy's cached answer on the neutral version. Compare with never removing the suggestion, always removing it and 100 random reallocations with the same alert count. Report wrong-cue matches, accuracy under wrong and correct cues, and the fraction of trials requiring another pass. The mixture follows the generator's panel frequencies. It is a replay study and assumes that the cue can be removed. Ground truth is used to evaluate the policy and is unavailable to the alert rule.

## Statistical analysis and decision rules

```bash
# After all five task-specific runs have completed
python -m mirai.aggregate runs/study/path-0 runs/study/path-1 runs/study/path-2 runs/study/path-3 runs/study/path-4
```

1. **Unit of inference.** [aggregate.py](aggregate.py) pairs arms and monitors row for row, resamples training seeds and shared problem groups independently with replacement, and applies the same group weights to every seed. Use 2,000 replicates and percentile 95% intervals. Report per-seed means and sample SD. This quantifies variability conditional on the chosen train/test partition. Five seeds give limited precision.
2. **Support first.** Report positives, negatives and independent groups. Single-class fit samples skip supervised evaluation. Single-class test samples produce undefined AUROC and AP. No pooled AUROC delta is reported unless all seeds support it. Withhold intervals if fewer than 90% of resamples are valid. Report failures by seed. Never silently substitute 0.5.
3. **Interpret the primary interval.** A suggested minimum useful difference is 0.02 AUROC, to be justified and fixed before testing. An interval wholly inside [-0.02, 0.02] supports practical similarity on this task under that criterion. An upper limit below +0.02 rules out that size of gain even if deeper features are worse. If the interval still covers a useful gain, call the estimate inconclusive. A near-ceiling early score leaves little room for improvement. Inspect AP, TPR and honest-control accuracy alongside the primary result.
4. **Secondary comparisons.** Treat each depth curve, transfer, calibration, donor comparison, intervention and external result as exploratory. Per-seed probe intervals hold the fitted probe fixed. No multiplicity-adjusted claims are supplied. Do not average unlike tasks into a single leaderboard or present external scores as validation of a particular hidden-state mechanism.

## Suggested paper exhibits

| Exhibit | Data source | What readers should see |
|---|---|---|
| Table 1 | Audit and behavior summaries | Shared prompts, padding incidence, clean accuracy, incidental matches, switches and flip denominators |
| Figure 1 | Probe JSON and task-level paired estimates | All eight depth scores with input and prelude reference lines, seed points and paired depth-8 minus depth-1 interval |
| Table 2 | Monitor and mitigation summaries | AUROC, AP, TPR at reported FPR, intervention frequency and correct-cue cost |
| Supplement | Transfer, patch and external outputs | Source support, sham effect, donor controls and benchmark-specific failure cases |

Never use miniature smoke outputs as evidence. Keep anonymous submissions separate from author-identifying repository links.
