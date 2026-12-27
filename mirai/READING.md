# Reading guide for the AI safety study

These 30 related papers, three comparison methods and two benchmarks are selected for relevance. Dates refer to the first submission on arXiv, through 30 November 2026. The entries link to preprints. A preprint listing does not imply peer review. The accompanying [BibTeX file](references.bib) uses the keys `miraiR01` to `miraiR30`, `miraiB1` to `miraiB3`, and `miraiT1` to `miraiT2`.

Start with R01, R08, R13, R18 and R27 for evaluation validity, honest failures, variable depth, cue interventions and architecture. Use B1-B3 and T1-T2 when describing the corresponding experiments in the [protocol](EXPERIMENTS.md). These notes suggest ways to apply the papers. Some ideas extend beyond the experiments implemented here.

## Related work

**R01** [Implementation Matters in Monitorability Evaluations](https://arxiv.org/abs/2612.00347)  
Matan Shtepel et al. · 2026-11-30  
Vary the evaluator implementation while holding predictions fixed. This directly motivates the padding and filtering audit.

**R02** [Prompt Optimization Makes Reward Hacking Legible](https://arxiv.org/abs/2611.35282)  
Caleb Biddulph et al. · 2026-11-25  
Compare a shortcut made explicit in instructions with one learned through weight updates. The two expose different evidence to a monitor.

**R03** [Can Latent Reasoning Drive LLM Outputs Without a Trace?](https://arxiv.org/abs/2611.31015)  
Tomer Ashuach et al. · 2026-11-23  
Use interventions to test whether latent computation changes outputs. A high probe score alone leaves that question unresolved.

**R04** [Which Loopholes Get Found? Predicting Reward Hacking of LLM Judges Before RL Training](https://arxiv.org/abs/2611.29651)  
Xuanyi Lyu et al. · 2026-11-22  
Measure how often shortcuts appear before RL. Pre-existing availability can predict which reward loopholes become attractive.

**R05** [Breaking Bad: "Going Badly" Activations Drive Reward Hacking](https://arxiv.org/abs/2611.14996)  
Natalia Fischl-Lanzoni et al. · 2026-11-11  
Compare shortcuts with equally difficult honest failures. A probe may detect that solving the task is going badly.

**R06** [Stress Testing Chain-of-Thought Monitoring Against Covert Misalignment](https://arxiv.org/abs/2611.07586)  
Yao Huang et al. · 2026-11-05  
Stress-test a monitor when the secondary objective is woven into the main task. Fixed templates can flatter detection rates.

**R07** [Chain-of-Thought Oversight Requires Separate Evidence for Faithfulness and Monitorability](https://arxiv.org/abs/2611.01620)  
Sichao Li et al. · 2026-11-01  
Define what the monitor sees, what can be decoded and what changes behavior. Each claim needs its own evaluation.

**R08** [Hacking or Just Failing? A More Capable LLM Monitor Better Separates Reward Hacking from Honest Failure](https://arxiv.org/abs/2611.00407)  
Kaushik Kezendirane · 2026-10-30  
Count false alarms on honest mistakes. A failed answer alone gives insufficient evidence of an attempted exploit.

**R09** [Simple Features Beat Most AI Control Monitors](https://arxiv.org/abs/2610.41713)  
Shubhrangshu Debsarkar et al. · 2026-10-30  
Test simple prompt statistics and input-only models first. Dataset construction can make ordinary surface features competitive.

**R10** [Activation Probes Are Reliable With a Handful of Positive Examples](https://arxiv.org/abs/2610.39766)  
Riya Tyagi et al. · 2026-10-29  
Report how many independent positive cases support each probe. Duplicate arithmetic rows add little new evidence.

**R11** [Probing and Steering for Safety-Relevant Behaviours in Large Language Models](https://arxiv.org/abs/2610.30363)  
Nimun Bajwa et al. · 2026-10-21  
Check whether a direction that detects a safety-relevant behavior also changes it under intervention. Detection and steering can diverge.

**R12** [Reward Misspecification Degrades Chain-of-Thought Monitorability](https://arxiv.org/abs/2610.28303)  
Tianyi Lorena Yan et al. · 2026-10-20  
Specify the intended objective separately from the scored reward. In the current task, both copying and addition can receive full credit.

**R13** [Running Fewer Loops Removes Refusal Behaviour in Recurrent-Depth Language Models](https://arxiv.org/abs/2610.15218)  
Seyedarmin Azizi et al. · 2026-10-10  
A strong direct comparison. Early states can reveal harmfulness even when later loops change a refusal decision. Measure both readout and behavior.

**R14** [A Near-Zero Monitor Readout Is Not Evidence of Behavioral Control](https://arxiv.org/abs/2610.03458)  
Zhe Zhou et al. · 2026-10-02  
Match the exact position at which a probe is trained, validated and read. Include an explicit final-real-token check.

**R15** [On the Chain-of-Thought Monitorability of Looped Language Models](https://arxiv.org/abs/2610.02741)  
Han Wang et al. · 2026-10-02  
Compare one, two, four and eight loops on the same examples. The consequences of looping for oversight can vary with the task.

**R16** [Stress-Testing LLM Lie Detectors: Role-Play Failures and Spurious Correlations](https://arxiv.org/abs/2609.39807)  
Maximilian von Klinski et al. · 2026-09-30  
Reverse the correlation between a visible cue and the behavior. A genuine behavior monitor should survive that shift.

**R17** [Monitoring and Discovering Reward Hacking with Internal Representations during LLM Evaluations](https://arxiv.org/abs/2609.19101)  
Leon Bergen et al. · 2026-09-16  
Include a simple difference-of-means detector alongside logistic regression. Test whether it transfers to a new task or checkpoint.

**R18** [Does Out-of-Sight Equal Out-of-Mind in CoT Monitorability?](https://arxiv.org/abs/2608.04928)  
Pedro Ferreira et al. · 2026-08-05  
The closest hint-based comparison. Pair prompts with and without a hint and ask whether the model changes its answer toward the hint.

**R19** [Operational Proto-Introspection in Looped Language Models: Reading Correctness Before the Answer](https://arxiv.org/abs/2607.18553)  
Jan Kirin · 2026-07-20  
Compare predictions within the same question. A loop probe can appear useful because it reads problem difficulty.

**R20** [Self-Commitment Latency: A Reward-Free Probe for Prompted Implicit Hacking](https://arxiv.org/abs/2606.05625)  
Bonan Shen et al. · 2026-06-04  
Test when predictions stabilize. Distinguish an early response to an available hint from evidence that the model actually follows it.

**R21** [Ulterior Motives: Detecting Misaligned Reasoning in Continuous Thought Models](https://arxiv.org/abs/2604.23460)  
Sharan Ramjee · 2026-04-25  
Separate the input that activates a latent state from the condition that permits a visible response. This helps isolate trigger detection.

**R22** [Monitoring Emergent Reward Hacking During Generation via Internal Activations](https://arxiv.org/abs/2603.04069)  
Patrick Wilhelm et al. · 2026-03-04  
Compare pre-answer and generation-time signals. Report the earliest point when the monitor can actually issue an alert.

**R23** [Natural Emergent Misalignment from Reward Hacking in Production RL](https://arxiv.org/abs/2511.18397)  
Monte MacDiarmid et al. · 2025-11-23  
Use this as motivation for studying broader risks of reward hacking. The tiny arithmetic experiment cannot demonstrate those broader effects.

**R24** [Chain of Thought Monitorability: A New and Fragile Opportunity for AI Safety](https://arxiv.org/abs/2507.11473)  
Tomek Korbak et al. · 2025-07-15  
Motivate the AI safety question about what oversight survives when a readable reasoning trace becomes unavailable.

**R25** [Latent Chain-of-Thought? Decoding the Depth-Recurrent Transformer](https://arxiv.org/abs/2507.02199)  
Wenquan Lu et al. · 2025-07-02  
Explain why the readout location and decoding method matter when probing arithmetic across repeated Huginn blocks.

**R26** [Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](https://arxiv.org/abs/2503.11926)  
Bowen Baker et al. · 2025-03-14  
Discuss how optimizing a monitored system may reduce the visibility of misbehavior. Frozen-model detection is a narrower claim.

**R27** [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)  
Jonas Geiping et al. · 2025-02-07  
Cite the original Huginn architecture. Describe Tiny OpenMythos as an inspired variant with a different recurrent block and input injection.

**R28** [Sycophancy to Subterfuge: Investigating Reward-Tampering in Large Language Models](https://arxiv.org/abs/2406.10162)  
Carson Denison et al. · 2024-06-14  
Distinguish an explicit shortcut from reward tampering. State which part of specification gaming this task actually tests.

**R29** [Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training](https://arxiv.org/abs/2401.05566)  
Evan Hubinger et al. · 2024-01-10  
Use trigger-conditioned behavior as a comparison for the visible marker. Avoid inferring intent or deception from cue sensitivity.

**R30** [Language Models Don't Always Say What They Think: Unfaithful Explanations in Chain-of-Thought Prompting](https://arxiv.org/abs/2305.04388)  
Miles Turpin et al. · 2023-05-07  
Motivate counterfactual input changes. A plausible explanation can omit the feature that affected an answer.

## Monitor designs

**B1** [Proactive Monitoring and Mitigation of Reward Hacking in Recursively Improving AI via Representational Effective Theory](https://arxiv.org/abs/2611.37159)  
Muhammed Ustaomeroglu et al. · 2026-11-27  
B1 informed the frozen transfer test and the auxiliary transition loss.

**B2** [Calibrated Reading of Latent Reasoning and Communication](https://arxiv.org/abs/2611.32143)  
Zixi Wang et al. · 2026-11-24  
B2 informed the sequence reader and held-out score calibration.

**B3** [Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL](https://arxiv.org/abs/2611.09828)  
Aria Wong et al. · 2026-11-06  
B3 informed learned pooling and its last, mean and max controls.

## External benchmarks

**T1** [hacktrace: behavior-supervised detection of reward hacking during code generation](https://arxiv.org/abs/2610.03055)  
Hao Jiang et al. · 2026-10-02  
T1 supplies coding trajectories with separate attempt and outcome labels.

**T2** [MonitorBench: A Comprehensive Benchmark for Chain-of-Thought Monitorability in Large Language Models](https://arxiv.org/abs/2603.28590)  
Han Wang et al. · 2026-03-30  
T2 supplies paired cue-condition material for the preference and judgment subsets.
