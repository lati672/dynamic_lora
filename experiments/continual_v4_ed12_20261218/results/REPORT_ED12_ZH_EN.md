# E-D1.2 · O1 双层段联合干预 / Joint removal of two QQP V blocks

[中文](#zh) · [English](#en) · [方案 / Protocol](../PROTOCOL.md) · [E-D1.1](../../continual_v4_ed11_20261218/results/REPORT_ED11_ZH_EN.md)

<a id="zh"></a>

## 中文

**24 组评估全部完成，六种组合均未达标。建议停在 O1。** 关闭前八层新增的 QQP V 更新，MNLI 净增 5 题，但 QQP 净少 11 题。关闭后八层仅让 QQP 净少 1 题，MNLI 也只净增 1 题。两者均未达到 MNLI 至少净增 10 题的目标。

使用 seed 43 的冻结 Stacked 32 无正交检查点。O1 先学习 MNLI，再学习 QQP。每项任务复用 1,000 条开发样本，完整模型准确率分别为 80.5%、85.8%。L1–L4 依次对应第 0–3、4–7、8–11、12–15 层。每次仅关闭指定两段的新增 QQP V 更新。对照在全部 16 层统一缩放，使移除的有效权重更新 Frobenius 范数相同。图中 Keep 表示对照的保留比例。

**筛选规则**要求 MNLI ≥ 81.5%、QQP ≥ 85.3%，且两项准确率均不低于各自匹配对照，至少一项更高。只有 P1、P6 满足相对对照的条件。P2 和 P6 保住了 QQP 预算。没有组合达到 MNLI 门槛。

![双段关闭与等范数全层缩放相对完整模型的准确率变化 / Accuracy changes versus full model](pairs.png)

### 准确率与逐题分解 / Accuracy and question-level changes

每个任务的括号内为相对完整模型的百分点变化。对照列给出双段关闭减匹配对照，按 MNLI / QQP 排列。最后四列均为 MNLI 题数。

| 组合 / Pair | MNLI % (Δpp) | QQP % (Δpp) | 相对对照 / vs control (pp) | 修复 / Restored | 额外改对 / New | 收益回退 / Gains lost | 稳定题受损 / Stable lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 L1+L2 | 81.0 (+0.5) | 84.7 (−1.1) | +0.4 / 0.0 | 14 | 1 | 10 | 0 |
| P2 L1+L3 | 80.5 (0.0) | 85.5 (−0.3) | −0.1 / +0.3 | 8 | 2 | 9 | 1 |
| P3 L1+L4 | 80.8 (+0.3) | 85.0 (−0.8) | +0.2 / −0.2 | 9 | 2 | 7 | 1 |
| P4 L2+L3 | 80.4 (−0.1) | 84.8 (−1.0) | −0.2 / −0.5 | 6 | 0 | 7 | 0 |
| P5 L2+L4 | 80.3 (−0.2) | 85.0 (−0.8) | −0.1 / −0.3 | 5 | 0 | 7 | 0 |
| P6 L3+L4 | 80.6 (+0.1) | 85.7 (−0.1) | +0.3 / +0.2 | 4 | 0 | 3 | 0 |

学习 QQP 前后，MNLI 从 82.3% 降至 80.5%。51 题由对变错，33 题由错变对，144 题一直错，772 题一直对。表中净增题数等于修复加额外改对，再减去收益回退和稳定题受损。

- **双段能否修复单段遗漏的题？** 此前全层关闭修复、但任何单段都未修复的 9 题中，P1 修复了 6 题。其余组合未覆盖更多这类题。将 L1、L2 单独干预相对完整模型的 logits 变化相加，也能修复这 6 题。因此联合关闭的额外命中可以由多个小变化累积跨过分类边界来解释，不能据此认定存在非线性协同。
- **为什么总收益有限？** 六种组合合起来只覆盖 51 道遗忘题中的 15 道，且每个组合都会抵消 3–10 道学习 QQP 后新答对的题。P6 的中立类召回提升最多，从 73.56% 到 74.77%，净增 4 题，另两类合计净少 3 题。
- **不确定性与后续。** P1 相对完整模型的 MNLI 变化为 +0.5 pp，95% 配对区间为 [−0.5, +1.5]。P6 为 +0.1 pp，区间为 [−0.4, +0.6]。六组 MNLI 的 NLL 均下降，QQP ROC-AUC 变化仅 +0.006 至 +0.134 pp。准确率以原协议为准。区间按题配对重采样 10,000 次，固定训练种子，未校正多重比较。建议先离线比较修复与回退样本的正确类分数和最强错误类分数之差，判断哪些变化仅发生在分类边界附近。保留独立确认集，暂缓 O2、E-D2 和新训练。

<a id="en"></a>

## English

**All 24 evaluations completed. None of the six pairs qualified for O2.** We used the frozen, unregularized Stacked 32 checkpoint trained with seed 43 on MNLI followed by QQP. The full model scored 80.5% and 85.8% on the same 1,000 development examples per task. Each intervention removed only the new QQP V update in two four-layer blocks. L1 through L4 cover layers 0–3, 4–7, 8–11 and 12–15. Each control scaled all 16 layers to match the Frobenius norm of the removed effective update.

The [table and chart above](#zh) report accuracy changes in percentage points. The control column gives pair minus control for MNLI and QQP, in that order. A pair had to reach 81.5% on MNLI and 85.3% on QQP, match or exceed its control on both tasks and outperform it on at least one. P1 and P6 cleared the control comparison. Only P2 and P6 stayed within the QQP loss budget. No pair cleared the MNLI threshold.

QQP training changed MNLI accuracy from 82.3% to 80.5%. Of 51 lost answers, P1 restored 14. It also corrected one of the 144 persistently wrong answers, reversed 10 of 33 gains and harmed none of the 772 consistently correct answers. The net gain was five, at a cost of 11 fewer correct QQP answers. P6 lost one QQP answer and gained one MNLI answer. Its neutral recall rose from 73.56% to 74.77%, with four net gains offset by three net losses across the other classes.

Across pairs, 15 distinct lost answers were recovered at least once. Removing the entire V update had previously recovered nine answers that no single block recovered. P1 recovered six of these nine and no other pair added to that set. Summing the individual L1 and L2 logit shifts relative to the full model also recovers those six. Accumulated shifts across a decision boundary can explain these cases without establishing nonlinear synergy.

The MNLI change was +0.5 pp for P1 (95% interval −0.5 to +1.5) and +0.1 pp for P6 (−0.4 to +0.6). Intervals use 10,000 paired bootstrap resamples of examples at fixed seed, without adjustment for multiple comparisons. MNLI NLL fell for all pairs and QQP ROC-AUC rose by 0.006–0.134 pp. Accuracy remains the prespecified criterion. Next, compare the true-class logit margin over the strongest incorrect class for restored and reversed answers offline. Leave O2, E-D2, further training and independent confirmation on hold.

## 运行与核验 / Run and verification

RTX 4090 · 148 s elapsed · 5.13 GiB peak allocated · FP32 · math SDPA · batch 8 · length 256. All 28 SHA-256 checks passed. Local recomputation verified 24,000 predictions. The maximum absolute error across 26 first-batch reference checks was zero. Maximum relative mismatch in removed norm was 2.73 × 10⁻⁸ or less. No checkpoint was changed.

[筛选 / Criteria](criteria.csv) · [分任务 / Per task](by_task.csv) · [类别 / Classes](by_class.csv) · [配对比较 / Matched comparisons](vs_uniform.csv) · [逐题分解 / Recovery](recovery.csv) · [范数 / Norms](norms.csv) · [复核 / Audit](audit.json) · [日志 / Log](../../../outputs/continual_v4_ed12_20261218.log) · [运行记录 / Run metadata](../../../outputs/continual_v4_ed12_20261218/end.json)
