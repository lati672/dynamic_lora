# Three seed analysis of six task continual learning

Date: 16 December 2026. Training finished at 12:17 Sydney time. Training seeds: 42, 43, 44. The data split remained fixed at data seed 42.

## Main conclusion

The clearest observation is that Stacked LoRA achieves higher mean accuracy and less old-task forgetting than Single LoRA in this task-known, separate-head setting with all accumulated adapters active. The additional benefit of the orthogonal penalty is small and inconsistent across seeds. It is not yet a convincing standalone method contribution. The next priorities are language-model retention evaluation using existing checkpoints, a capacity control, and task-order sensitivity, rather than a broad penalty sweep or a move to unlearning.

## Scope and evidence

The model is `Kt672/Dolma_pretain`, revision `af6a6dca516345fb14a83f1bea1694a5d0dc930d`. The order is MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER. Each task uses 8,000 training examples and 1,000 evaluation examples, except SST-2 with 872. The frozen data manifest SHA256 is `ec8f2c32e77261e009527ef8c2e166b1a158c0726de38b03fef73cb4d49a6c10`; examples, labels and source revisions are shared across methods and seeds.

LoRA uses rank/alpha 32/32, dropout 0.05, q/v/up/down projection targets, batch 8, maximum length 256, LR 5e-5, and four epochs per task. Full FT uses two epochs and LR 2e-5, so it is a reference with a different optimization budget. The two Stacked branches differ only in the orthogonal term: effective-update squared Frobenius cosine, weight 0.03 with a linear schedule. This implementation is not a formal reproduction of O-LoRA. All accumulated adapters are active at evaluation with gates fixed to one; task-prefix isolation is not used.

Encoder/adapter training is BF16, heads and classification evaluation are FP32, with math SDPA and TF32 disabled. The audit covers 12 runs, 72 stage checkpoints and 252 triangular evaluation cells. All reload checks passed and training exits were zero; the error scan found no matching failures. A Triton default-fusion warning was recorded. These checks establish traceability and execution integrity, rather than proving the implementation is free of every possible methodological error.

## Aggregate results

| Method | Accuracy % | F acquired pp | F best pp | BWT pp |
|---|---|---|---|---|
| Full FT | 73.27 ± 2.30 | 5.26 ± 2.97 | 5.28 ± 2.95 | -5.26 ± 2.97 |
| Single LoRA | 72.16 ± 0.91 | 6.20 ± 1.72 | 6.20 ± 1.72 | -6.20 ± 1.72 |
| Stacked, no orth | 74.30 ± 0.44 | 2.95 ± 0.80 | 3.13 ± 0.69 | -2.95 ± 0.80 |
| Stacked, orth | 74.43 ± 0.21 | 2.94 ± 1.06 | 3.04 ± 1.01 | -2.94 ± 1.06 |

Values are means ± sample standard deviations across three training seeds (ddof=1), not standard errors or confidence intervals. Accuracy is an equal-weight mean over six tasks within each seed. Forgetting and BWT average the first five tasks: the final task has no subsequent training exposure.

For stage accuracy R[t,i] and T=6, F_acquired=mean(R[i,i]−R[T,i]); F_best=mean(max_{t=i..T}R[t,i]−R[T,i]); BWT=−F_acquired. Thus BWT and acquired forgetting are the same evidence with opposite signs.

Relative to Single, Stacked without the penalty gains 2.13 percentage points of accuracy and reduces acquired forgetting by 3.25 points. Stacked with the penalty gains 2.27 points and reduces forgetting by 3.26 points. Its paired accuracy advantages over Single are +2.074, +1.465 and +3.265 points for seeds 42–44. The consistent direction supports an empirical advantage in this configuration, but does not establish an advantage after matching capacity or isolate orthogonality as its cause.

## What does the orthogonal penalty add?

The paired accuracy differences, orthogonal minus nonorthogonal Stacked, are −0.117, +0.064 and +0.457 points: +0.135 ± 0.293 on average. The corresponding acquired-forgetting difference is −0.005 ± 0.268 points, and best-to-final forgetting differs by −0.089 ± 0.365 points. Two seeds improve in accuracy and one worsens. These results do not justify claiming a significant or consistently beneficial reduction in forgetting from the penalty.

The orthogonal branch has a smaller observed accuracy SD, 0.21 versus 0.44. With three seeds this is descriptive, not evidence of a reliable variance reduction. Nor does the small effect prove that orthogonality is ineffective generally. Inspect the raw penalty, weighted penalty relative to cross-entropy, and gradient contribution before deciding whether the current strength or schedule warrants another experiment.

## Seed variation and the Full FT comparison

| Seed | Full FT | Single LoRA | Stacked, no orth | Stacked, orth |
|---|---|---|---|---|
| 42 | 70.619 | 72.588 | 74.778 | 74.662 |
| 43 | 74.493 | 72.781 | 74.182 | 74.246 |
| 44 | 74.700 | 71.118 | 73.926 | 74.383 |

The lower Full FT mean is strongly influenced by seed 42, whose final MNLI accuracy is 56.6%. Full FT final MNLI averages 69.53 ± 11.26%. Orthogonal Stacked exceeds Full FT by 4.043 points at seed 42 but trails it by 0.247 and 0.317 points at seeds 43 and 44. Consequently, “higher average accuracy with lower observed training-seed dispersion” is defensible; “better than Full FT for every seed” is false. Retain seed 42 unless a concrete error is established; do not replace it merely because it performed poorly.

Different epochs, learning rates, update counts and parameter scopes prevent a matched-compute or best-tuned comparison with Full FT. Audit its seed-42 MNLI loss/accuracy trajectory and prediction distribution first. Any correction should follow a documented error-based rule applied to all affected runs.

## Acquisition versus retention

| Method | MNLI | QQP | SST-2 | SIQA | WinoGrande | FEVER |
|---|---|---|---|---|---|---|
| Full FT | 69.53 ± 11.26 | 83.57 ± 0.47 | 90.29 ± 2.33 | 66.73 ± 1.59 | 59.30 ± 1.01 | 70.20 ± 1.01 |
| Single LoRA | 70.57 ± 2.76 | 80.50 ± 4.08 | 89.64 ± 3.21 | 66.87 ± 1.76 | 56.53 ± 3.41 | 68.87 ± 0.42 |
| Stacked, no orth | 76.57 ± 1.23 | 83.00 ± 1.65 | 91.97 ± 1.49 | 69.07 ± 1.16 | 56.43 ± 2.47 | 68.73 ± 0.49 |
| Stacked, orth | 77.00 ± 2.43 | 83.33 ± 0.91 | 92.05 ± 1.33 | 69.83 ± 0.65 | 55.43 ± 2.48 | 68.93 ± 0.91 |

| Method | MNLI acquired → final | WinoGrande acquired → final |
|---|---|---|
| Full FT | 84.53 → 69.53 | 59.60 → 59.30 |
| Single LoRA | 83.13 → 70.57 | 60.17 → 56.53 |
| Stacked, no orth | 83.13 → 76.57 | 57.50 → 56.43 |
| Stacked, orth | 83.13 → 77.00 | 57.43 → 55.43 |

MNLI contributes the largest forgetting: its acquisition-to-final drops are 15.00, 12.57, 6.57 and 6.13 points for Full, Single, Stacked without orthogonality and Stacked with orthogonality. Both Stacked branches have the same initial MNLI acquisition mean, 83.13%, making their subsequent divergence useful for interference diagnostics.

WinoGrande also exposes a plasticity limitation. Its acquisition accuracy is 60.17% for Single but only 57.50%/57.43% for the two Stacked branches; final accuracy is 56.53% versus 56.43%/55.43%. Orthogonality loses 1.00 final WinoGrande point relative to nonorthogonal Stacked while gaining 0.77 points on SIQA. A small average gain therefore hides task-specific trade-offs. Less forgetting alone is insufficient when initial acquisition is weaker; report the diagonal R[i,i] alongside final accuracy.

These patterns motivate hypotheses about accumulated updates and plasticity, but do not identify a causal mechanism. Task order, frozen old adapters, cumulative capacity and task differences remain intertwined.

## Resource costs and fairness

| Method | Wall min / seed | Peak allocated GiB | All-stage checkpoints GiB / seed | Final adapter M |
|---|---|---|---|---|
| Full FT | 27.10 ± 0.57 | 11.51 | 13.909 | 0.00 |
| Single LoRA | 39.93 ± 1.22 | 7.30 | 0.252 | 13.89 |
| Stacked, no orth | 96.99 ± 1.56 | 7.30 | 0.641 | 83.36 |
| Stacked, orth | 97.86 ± 2.58 | 7.30 | 0.641 | 83.36 |

Each LoRA branch has about 13.90M trainable parameters at the final stage. Single retains 13.89M adapter parameters, whereas Stacked retains 83.36M, a sixfold difference. Full updates about 1,235.82M parameters. Equal current-stage trainable counts do not imply equal final capacity or forward cost.

The two Stacked branches take about 2.43/2.45 times as long as Single. The orthogonal branch averages an extra 0.87 minutes, approximately 0.9%, over nonorthogonal Stacked; serial-run variability prevents interpreting this as a precise penalty overhead. All 12 runs total about 13.09 GPU hours and 46.33 GiB of stage checkpoint files. Storage in the table sums all six stages per seed, rather than one final checkpoint; shared base weights are excluded from LoRA storage. Peak memory is training-time torch allocated memory, excluding reload peaks, other processes and total device usage.

## Limits on interpretation

The experiment uses one model, one order, one fixed split and three training seeds. The reported SD excludes resampling and order variation. Task-known separate heads do not establish performance with unknown task identity, shared heads, or generative continual instruction learning. No Dolma NLL/PPL has yet been measured under this frozen protocol, so pretrained-language-model retention remains unknown. Historical PPL is motivation, not a compatible additional result. There is no unlearning evidence: classification forgetting is not targeted removal of training information. Since these evaluation results inform next-step choices, subsequent hyperparameter selection should use prespecified rules and independent final evaluation data.

## Recommended sequence

1. **Analyze existing evidence before training.** Audit Full seed-42 MNLI, WinoGrande acquisition, and orthogonal-loss/gradient magnitudes. Keep all seeds. Export stage-level acquisition and retention decomposition. Prediction-distribution analysis may require read-only reevaluation if per-example outputs were not retained. Acceptance: distinguish weak acquisition, later interference and identifiable implementation problems.
2. **Evaluate a common Dolma token cache first.** Verify corpus provenance and exclusion from pretraining. Freeze documents, tokenizer, token IDs, masks, windows, context length, token count and hashes. If exclusion cannot be established, call this a fixed Dolma capability probe rather than held-out generalization. Start with the base plus 12 final models (13 configurations), then extend to the base plus 72 stage checkpoints (73 configurations). Evaluate the shared base once. Aggregate NLL by valid predicted tokens and compute PPL as exp(NLL); do not average document PPLs. Benchmark a smoke evaluation before estimating time. Acceptance: a classification-versus-language-model-retention table across seeds.
3. **Add a capacity control.** A proposed Single rank-192 adapter with alpha=192 preserves alpha/r=1 and approximately matches the final adapter capacity of six rank-32 Stacked adapters. Keep projection targets, data, LR, dropout, epochs and evaluation fixed. Preflight seed 42 for memory/throughput, then extend to 43 and 44 if feasible. This matches final capacity only: Single has more early-stage capacity and more trainable parameters, so it is not a matched-stage or matched-compute control. A progressively growing shared-adapter control is a later option if stronger capacity claims are needed.
4. **Freeze one additional order.** A proposed reverse order is FEVER → WinoGrande → SIQA → SST-2 → QQP → MNLI. Compare the two Stacked branches first with the same data and three training seeds under a separate order protocol. This checks sensitivity, not optimal-order selection. To generalize Stacked-versus-Single claims to that order, include Single as well. Using observed throughput, the Stacked pair across three seeds is about 9.74 GPU hours and 3.85 GiB additional stage storage; including Single gives approximately 11.74 hours and 4.61 GiB. Preflight because order can change runtime. Report orders separately rather than treating them as six exchangeable seed repeats.
5. **Expand orthogonality only when justified.** If implementation checks pass and another order still shows little benefit, accept “no meaningful extra benefit observed in this setting” as a valid result and retain nonorthogonal Stacked as a main baseline. Before adding seeds or weights, prespecify a practically relevant effect and selection rule, use independent development data, and disclose every attempted setting. Restrict later intruder/spectral analysis to a concrete question such as MNLI retention or WinoGrande plasticity; prespecify modules and thresholds and avoid causal claims from correlations.

Before any additional run, check disk capacity and preserve at least 8 GiB of headroom. Keep formal checkpoints, frozen data and the base model; remove only previously authorized disposable weights. New controls may require additional storage or backup. This report proposes the next work; no additional training or evaluation service was started and the frozen protocol was not modified.

## Relationship to the project TODO

The current evidence covers the frozen main protocol, four branches, three training seeds, stage metrics and resource recording. Capacity controls, another task order, the shared Dolma probe and its trade-off analysis, targeted spectral diagnosis and literature-baseline verification remain pending. The older immediate-unlearning schedule should remain deferred under the newer continual-learning priority. This report does not silently change historical plans or TODO checkboxes.

Sources: [protocol](../PROTOCOL.md), [complete summary](../three_seed_results/SUMMARY.md), [per-seed metrics](../three_seed_results/per_seed_metrics.csv), [audit](../three_seed_results/audit.json), and [project TODO](../../../TODO.md). New derived tables: [acquisition and retention](acquisition_and_retention.csv), [paired accuracy comparisons](paired_accuracy_comparisons.csv). All numerical claims use the current exported CSVs, without mixing historical evaluation protocols.
