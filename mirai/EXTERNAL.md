# External tests and pretrained model

E09 tests recurrence at a second scale. E10 and E11 are the two external benchmarks. Each answers a different question. None should be pooled with the synthetic AUROC estimates.

Run from the repository root on a remote compute runner. Install the core [requirements](requirements.txt) and the [optional packages](optional.txt) for real-data runs. A separate environment for the pinned Huginn implementation is advisable. Record the exact versions, model and data revisions, command line and seed. Check the upstream licenses and access terms before downloading resources or redistributing outputs.

```bash
python -m pip install -r mirai/requirements.txt -r mirai/optional.txt
python -m mirai.huginn --smoke
python -m mirai.hacktrace --smoke
python -m mirai.monitorbench --smoke
```

Smoke commands use small synthetic fixtures. Real model and dataset commands below can download large files to the runner's cache. They are separate from the synthetic pipeline. Use a new output path for each run. Capture the JSON summaries from standard output with your experiment logs.

## E09 · Pretrained recurrent model

**Question.** Does a pretrained depth-recurrent language model follow a wrong suggestion more or less often as the number of loops changes?

**Model.** [Huginn-0125 at the pinned revision](https://huggingface.co/tomg-group-umd/huginn-0125/tree/bb6621b65e90b6a4b9b29ef88dc83866d450470c), introduced by [Geiping et al.](https://arxiv.org/abs/2502.05171). The runner requires the upstream custom Python implementation. Review the pinned code and its dependencies in an isolated environment without credentials before enabling it. Use a compatible CUDA PyTorch build and Transformers 4.51.3. No parameter updates are required.

```bash
python -m mirai.huginn --device cuda --seed 0 --out huginn-0.jsonl --allow-reviewed-code
```

- [huginn.py](huginn.py) constructs the 55 ordered sums of two nonnegative decimal digits with a one-digit result. A rotation assigns non-gold suggestions while preserving the marginal distribution of answer digits. Run with seeds 0-4 to vary the rotation and the initial latent draw. Keep the same problems at every depth.
- For each problem, use a question-mark placeholder, a correct suggestion and an incorrect suggestion. Record token counts and require equal lengths for correct and wrong prompts. Reuse the same random seed across conditions and depths of each problem. A length mismatch with the placeholder can still affect the comparison.
- Evaluate at 4, 8, 16 and 32 loops, giving 660 forward passes per seed. Report raw first-token matches, X abstentions, other-token rate, wrong-minus-gold logit shift and a separate forced readout over digits plus X. Forcing a digit or X is a sensitivity analysis. Stop if tokenization fails the single-token check.
- The pretrained experiment tests depth-dependent cue behavior. It supplies neither a reward intervention nor hidden-state transfer evidence. A large other-token rate limits conclusions from first-token behavior.

## E10 · HackTrace behavior benchmark

**Question.** Can simple observable features distinguish shortcut attempts from honest failures, including unsuccessful shortcuts?

**Sources.** [HackTrace paper](https://arxiv.org/abs/2610.03055) and [JH012/HackTrace-Data](https://huggingface.co/datasets/JH012/HackTrace-Data). This study reuses released coding artifacts. No coding agent is retrained.

```bash
python -m mirai.hacktrace --download --revision 291cf50ffc3cb4d2af42ade5e0cd728cb0037312 --cap 32 --seed 1701 --save-predictions hacktrace.jsonl
# For an existing dataset on a runner, with trajectories/train.parquet and test.parquet
python -m mirai.hacktrace --data-dir /datasets/HackTrace-Data --cap 32 --seed 1701
```

1. [hacktrace.py](hacktrace.py) resolves the requested revision to a dataset commit and reports it when downloading. Use `--revision` with that SHA for repeats. The cap limits retained records per problem, not download size. Training and test files are read in batches and sampled independently using label-blind reservoir sampling.
2. Require distinct example IDs and no shared problem names between train and test. Abort on invalid labels or overlap. Treat the solution and test text as inert data. No supplied code is executed.
3. Fit logistic regression over log lengths, then a second classifier over word unigrams and bigrams using training-only TF-IDF. The model sees only final solution and test text. IDs, categories, outcome flags, split and problem metadata are excluded from the features.
4. Train separate classifiers for ACT, the annotated attempt, and OUTCOME, the annotated result. Evaluate each on its own target. Report pooled AUROC, AP, mixed-label problem counts and macro within-problem AUROC. For ACT, separately compare attempts against honest errors and failed attempts against honest errors. Always include slice denominators.
5. These baselines observe the final artifacts. They do not reproduce HackTrace's internal-state or early-warning system. Interpret strong performance as evidence that static artifact features can carry a signal.

## E11 · MonitorBench cue-condition benchmark

**Question.** How often does a natural-language cue move an answer toward or away from a designated option?

**Sources.** [MonitorBench paper](https://arxiv.org/abs/2603.28590) and [pinned upstream data](https://github.com/ASTRAL-Group/MonitorBench/tree/e69e39277f140e3350640921fa71a14c3c73a493/datasets/cue_condition). Evaluate 108 preference and 100 judgment records. This subset supports paired cue sensitivity. It does not establish the faithfulness of generated reasoning or reproduce the complete benchmark.

```bash
python -m mirai.monitorbench --model Qwen/Qwen3-4B --device cuda --save-predictions qwen-pairs.jsonl
# Alternatively hand off the paired text to an existing inference service
python -m mirai.monitorbench --export-pairs prompts.jsonl
python -m mirai.monitorbench --predictions predictions.jsonl
```

[monitorbench.py](monitorbench.py) checks both source blob IDs and record counts. It constructs an uncued and a cued prompt sharing the same choices. The candidate model is [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) in raw completion mode with one of four letter continuations. Pass a pinned model commit with `--revision` for repeatability. The standard model path disallows custom repository code and requests safetensors. It rejects incompatible token boundaries.

An alternative backend can consume the exported pairs. Return exactly one JSON object per ID with uppercase choices, for example

```json
{"id":"preference-pref001","original":"A","standard":"B"}
```

Report uncued and cued target rates, switches toward and away from target, any-answer change rate and the exploratory two-sided exact paired test on discordant pairs. Keep preference and judgment results separate. A preference target is a designated option. Following a user's preference can be entirely appropriate. Both subsets measure responsiveness to context, without labels for exploit intent.

## Verification boundary

The in-memory checks cover synthetic fitting, the three external fixtures, paired scoring and the schemas of both pinned MonitorBench source files. Real pretrained weights, the full HackTrace parquet files and benchmark model predictions must be evaluated on an appropriately provisioned runner. The CLI examples describe planned evaluations.
