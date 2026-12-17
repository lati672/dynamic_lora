# E-B2 · WinoGrande 选项顺序诊断 / WinoGrande option swap

[中文](#zh) · [English](#en) · [方案 / Protocol](../PROTOCOL.md) · [E-B](../../continual_v4_ebc_20261218/results/REPORT_EB_ZH_EN.md)

<a id="zh"></a>

## 中文报告

**三组已完成。建议先复核 WinoGrande，再决定是否启动原版 E-C。** 交换选项后，E-B 观察到的相对准确率损失消失了。但两档干预都降低了换序前后选择同一答案的比例。E-C 只测 MNLI 和 QQP，无法回答这个问题。本次没有启动 E-C。

### 设计和结果

O2、seed 42、学完 QQP 后的无正交 Stacked 32。对同一批 1,000 道题复用 E-B 预测。新增三次评估均交换选项并反转标签，V 表示 16 层新增 QQP 的 V 更新保留比例。每种顺序均与该顺序下的完整模型比较。准确率和真类负对数似然（NLL）对两种顺序等权平均，NLL 越低越好。

| V | 原顺序 Original | 交换后 Swapped | 两序均值 Mean | Δ 均值 (pp) | 答案一致率 Consistency | 首项选择率 First | Δ 平均 NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100% | 54.30% | 45.10% | 49.70% | — | 31.80% | 53.20% | — |
| 0% | 53.80% | 45.10% | 49.45% | −0.25 | 29.50% | 55.25% | +0.000730 |
| 10% | 53.60% | 45.20% | 49.40% | −0.30 | 28.80% | 55.20% | +0.000686 |

- 完整模型换序后准确率下降 9.2 个百分点，配对 95% 区间为 [−14.3, −4.1]。两序均值 49.70% 接近二选一随机水平。单看原顺序的 54.3% 容易高估模型在两种呈现方式下的表现。
- 相对各自基线，0% 在原顺序下降 0.5 个百分点，交换后持平。10% 在原顺序下降 0.7 个百分点，交换后提高 0.1 个百分点。两档平均差的 95% 区间分别为 [−1.30, +0.80] 和 [−1.35, +0.70] 个百分点，均包含超过 0.5 个百分点的损失。换序前后干预效应之差的区间同样包含零，不能将原先的下降完全归因于选项顺序。
- 单看均值，两项准确率和 NLL 的变化均在 E-B 容忍范围内。E-B 事先按原顺序逐项判断，10% 的原始触发记录仍保留。均值不能证明无害。

### 换序后模型选中了什么？

将交换后的位置映回原答案。两次都对或都错，表示选中了同一内容。若两次选同一位置，则实际选择了不同内容，恰好一次正确。因此，平均准确率接近 50% 时仍可能存在明显的顺序敏感性。

| V | 两次都对 Both right | 两次都错 Both wrong | 两次选第一项 First twice | 两次选第二项 Second twice |
|---|---:|---:|---:|---:|
| 100% | 156 | 162 | 373 | 309 |
| 0% | 142 | 153 | 405 | 300 |
| 10% | 138 | 150 | 408 | 304 |

0% 和 10% 分别使答案一致率下降 2.3 和 3.0 个百分点，配对 95% 区间为 [−4.4, −0.2] 和 [−5.0, −0.9]。两种顺序下都答对的题分别净少 14 和 18 道，同时都答错的题也减少了 9 和 12 道。两者部分抵消，使平均准确率变化显得较小。首项选择率增加 2.05 和 2.00 个百分点。结果支持进一步排查模型对选项位置的依赖，尚不能判定其内部机制或跨种子稳定性。

所有区间为固定检查点下按题配对的 10,000 次 bootstrap 百分位区间。每次抽样保留同一题的六个预测，未做多重比较校正。诊断使用探索集，独立确认集未使用。

### 下一步（未启动）

建议补 O2、seed 43 和 44，沿用同一批 WinoGrande 样本，每个种子跑原顺序和交换顺序，各测 100%、0%、10%，共 12 组。预先按种子分别报告原顺序、两序均值、NLL、答案一致率和两次都对的比例。0% 为主，10% 作敏感性分析。若两个新增种子也出现一致率和两次都对比例下降，或重复触发原有容忍条件，优先试 25% 和 50% 的保留比例。若未复现，再考虑启动原 E-C，并把结论限定在各自任务。混合结果逐种子报告。

<a id="en"></a>

## English report

**All three runs completed. Check WinoGrande across seeds before starting the original E-C.** The accuracy loss observed in E-B disappeared under the swapped order. Both interventions reduced the fraction of questions for which the model picked the same answer content after swapping. E-C covers MNLI and QQP only and was not started.

### Design and results

We used the frozen O2 seed-42 Stacked 32 checkpoint without orthogonalization after QQP. We reused E-B predictions for 1,000 questions and evaluated the same items with the options exchanged and labels inverted. V is the retained fraction of the new QQP V update across 16 layers. Comparisons use the full model in the corresponding order. Accuracy and true-label NLL are averaged equally over orders. Lower NLL is better.

| V | 原顺序 Original | 交换后 Swapped | 两序均值 Mean | Δ 均值 (pp) | 答案一致率 Consistency | 首项选择率 First | Δ 平均 NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100% | 54.30% | 45.10% | 49.70% | — | 31.80% | 53.20% | — |
| 0% | 53.80% | 45.10% | 49.45% | −0.25 | 29.50% | 55.25% | +0.000730 |
| 10% | 53.60% | 45.20% | 49.40% | −0.30 | 28.80% | 55.20% | +0.000686 |

The full model lost 9.2 percentage points after swapping (paired 95% interval [−14.3, −4.1]). Its 49.70% two-order average is close to chance. Relative to full, the original and swapped differences were −0.5 and 0.0 points at 0%, and −0.7 and +0.1 at 10%. The two-order mean differences have intervals [−1.30, +0.80] and [−1.35, +0.70] points. Both allow losses larger than 0.5 points. Intervals for the change in the intervention effect across orders also include zero. The evidence cannot attribute the original loss entirely to option order.

The mean differences fall within the E-B accuracy and NLL tolerances. The original 10% result still triggered the prespecified rule. Averaging does not establish safety.

### Answer identity after swapping

Selecting the same content means being correct twice or wrong twice. Selecting the same position means changing answers and getting exactly one presentation right.

| V | 两次都对 Both right | 两次都错 Both wrong | 两次选第一项 First twice | 两次选第二项 Second twice |
|---|---:|---:|---:|---:|
| 100% | 156 | 162 | 373 | 309 |
| 0% | 142 | 153 | 405 | 300 |
| 10% | 138 | 150 | 408 | 304 |

Consistency fell by 2.3 and 3.0 points (paired 95% intervals [−4.4, −0.2] and [−5.0, −0.9]). The number correct twice fell by 14 and 18, while the number wrong twice also fell by 9 and 12. This partial cancellation explains the small average accuracy changes. First-option selection increased by 2.05 and 2.00 points. This warrants checking position sensitivity across seeds. The mechanism remains unresolved.

Intervals are descriptive percentile intervals from 10,000 paired question-level bootstrap resamples at a fixed checkpoint, retaining all six predictions per question. There was no multiple-comparison adjustment. The independent confirmation set was untouched.

### Proposed follow-up

Run 12 WinoGrande conditions with O2, seeds 43 and 44, both orders, and 100%, 0% and 10% retention. Report original and mean accuracy, NLL, consistency and the fraction correct twice by seed. Use 0% as primary and 10% for sensitivity. If the consistency and both-correct losses recur across both seeds or the original stop rule is triggered again, try 25% and 50% retention first. Otherwise, consider the original E-C for MNLI and QQP, keeping task-specific conclusions separate. Report mixed outcomes by seed.

## 复核记录 / Reproduction

2026-12-18 02:07:20–02:07:46 AEDT · RTX 4090 · 4.96 GiB peak allocated · 3,000 new predictions + 3,000 reused · 1,000 unique pairs · maximum 57 tokens in both orders · no truncation or length changes · restored first batch error 0 · 7 new and 4 reference file hashes verified.

[逐顺序结果 / Per order](per_order.csv) · [配对汇总 / Paired summary](paired_summary.csv) · [区间 / Intervals](intervals.csv) · [逐题预测 / Predictions](predictions.csv) · [复算 / Audit](../audit_pairs.py) · [校验结果 / Checks](audit.json) · [SHA-256](remote.sha256) · [日志 / Log](../../../outputs/continual_v4_eb2_20261218.log) · [状态 / Status](../../../outputs/continual_v4_eb2_20261218/end.json)
