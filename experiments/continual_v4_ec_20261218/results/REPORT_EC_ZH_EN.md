# E-C · QQP 的 V 更新与跨种子任务干扰 / QQP V updates across seeds

[中文](#zh) · [English](#en) · [评估方案 / Protocol](../PROTOCOL.md) · [Seed 42](../../continual_v4_vscale_20261218/results/REPORT_VSCALE_ZH_EN.md) · [WinoGrande](../../continual_v4_wino_seeds_20261218/results/REPORT_WINO_ZH_EN.md)

<a id="zh"></a>

## 中文

**减弱新增 QQP 的 V 更新可重复提高 MNLI 准确率，但 QQP 的代价不稳定。建议暂缓正式训练。** 关闭新增 V 时，三种子和两种顺序的六个组合全部提高了 MNLI 准确率。新增的四个组合中，只有 seed 44 的 O2 同时满足两项准确率要求。保留 10% 时结论相同。

### 1. 两个新增种子

在无正交 Stacked 32 学完 QQP 的冻结检查点上，调整 16 层新增 QQP 适配器的 V 更新。原有适配器、基座 V、其他投影和分类头均保留。O1 在第 2 阶段加入 QQP，O2 在第 5 阶段加入。两者的历史任务也不同，不能把差异单独归因于位置。

100% 为同一顺序、种子、任务下的完整模型，0% 为主分析，10% 为敏感性检查。MNLI 和 QQP 开发集各 1,000 条，冻结样本、FP32、batch 8、最大长度 256。未使用独立确认集。下表 Δ 为干预减完整模型，准确率差单位为百分点，负对数似然 NLL 越低越好。Both 表示 MNLI 提高至少 1 个百分点且 QQP 下降不超过 0.5 个百分点。NLL 单独报告。seed 42 为探索结果，沿用原始预测。

- **O1** 关闭新增 V，seed 43、44 的 MNLI 增益为 0.5、0.6，QQP 分别损失 1.1、1.5。两项标准均未达到。
- **O2** 两个新种子的 MNLI 均超过目标，平均提高 1.75。QQP 则分别下降 1.5、提高 0.7。均值下降 0.4，掩盖了 seed 43 的损失。
- 新增四个组合的两个任务在两档下 NLL 都降低。原 seed 42 的 O2 上 QQP NLL 略增，未在新增种子复现。

![两个准确率目标的逐种子比较](accuracy.png)

| Seed | Order | V | MNLI Δpp | QQP Δpp | MNLI ΔNLL | QQP ΔNLL | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | O1 | 0% | +1.5 | +0.4 | −0.03484 | −0.03421 | ✓ |
| 42 | O1 | 10% | +1.3 | +0.4 | −0.03174 | −0.03210 | ✓ |
| 42 | O2 | 0% | +1.4 | +0.4 | −0.02291 | +0.00342 | ✓ |
| 42 | O2 | 10% | +1.6 | +0.2 | −0.02098 | +0.00251 | ✓ |
| 43 | O1 | 0% | +0.5 | −1.1 | −0.02401 | −0.02744 | × |
| 43 | O1 | 10% | +0.2 | −0.9 | −0.02209 | −0.02510 | × |
| 43 | O2 | 0% | +1.7 | −1.5 | −0.01988 | −0.01599 | × |
| 43 | O2 | 10% | +1.8 | −1.5 | −0.01822 | −0.01482 | × |
| 44 | O1 | 0% | +0.6 | −1.5 | −0.02391 | −0.02506 | × |
| 44 | O1 | 10% | +0.7 | −1.3 | −0.02185 | −0.02316 | × |
| 44 | O2 | 0% | +1.8 | +0.7 | −0.02393 | −0.00660 | ✓ |
| 44 | O2 | 10% | +1.5 | +0.7 | −0.02226 | −0.00700 | ✓ |

### 2. 三种子汇总

均值 ± 种子间样本标准差。每个种子内先与自身完整模型配对，再按顺序汇总。两顺序不作为独立种子。

| Order | Task | V | Accuracy (%) | Δpp | ΔNLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| O1 | MNLI | 100% | 79.57 ± 1.70 | — | — |
| O1 | MNLI | 0% | 80.43 ± 1.16 | +0.87 ± 0.55 | −0.02759 ± 0.00628 |
| O1 | MNLI | 10% | 80.30 ± 1.25 | +0.73 ± 0.55 | −0.02523 ± 0.00564 |
| O1 | QQP | 100% | 85.53 ± 0.25 | — | — |
| O1 | QQP | 0% | 84.80 ± 1.05 | −0.73 ± 1.00 | −0.02890 ± 0.00475 |
| O1 | QQP | 10% | 84.93 ± 0.95 | −0.60 ± 0.89 | −0.02679 ± 0.00470 |
| O2 | MNLI | 100% | 78.47 ± 1.00 | — | — |
| O2 | MNLI | 0% | 80.10 ± 1.20 | +1.63 ± 0.21 | −0.02224 ± 0.00211 |
| O2 | MNLI | 10% | 80.10 ± 0.95 | +1.63 ± 0.15 | −0.02049 ± 0.00206 |
| O2 | QQP | 100% | 85.83 ± 0.99 | — | — |
| O2 | QQP | 0% | 85.70 ± 1.08 | −0.13 ± 1.19 | −0.00639 ± 0.00971 |
| O2 | QQP | 10% | 85.63 ± 0.97 | −0.20 ± 1.15 | −0.00644 ± 0.00868 |

按题配对重采样 10,000 次，三种子 0% 的平均准确率差在 O1 下的 95% 区间为 MNLI [+0.20, +1.50]、QQP [−1.37, −0.13]，O2 下为 MNLI [+0.97, +2.30]、QQP [−0.70, +0.47]。同一题在各模型中共用抽样索引。这些区间只反映固定模型下的题目不确定性。O2 的 QQP 区间仍允许超过预算的损失，三个种子不足以证明普遍安全。

### 3. 为什么 NLL 下降，QQP 却可能答错更多？

以下是对已保存预测的事后分析，未用于重新选档。

- 主分析中超出 QQP 成本上限的三个组合共改变了 79 次答案，其中 70 次位于各自完整模型两类 logit 差距最小的 10% 样本内。按模型分别计数，相同题目可能重复出现。三个组合各自都出现了预测类别未变的样本拉低 NLL、翻转样本拉高 NLL 的现象。
- 例如 seed 43 的 O2 共改变 23 个答案，19 个由对转错、4 个由错转对。未翻转样本对全体平均 NLL 变化贡献 −0.02085，翻转样本贡献 +0.00486，合计 −0.01599。概率质量和最终选对多少题衡量的是不同现象。
- seed 43 的 O2 仅净少预测 1 条重复问句，两类召回率却分别下滑 1.10 和 2.20 个百分点。seed 44 的 O1 则净少预测 13 条重复问句，该类召回率下降 3.85 个百分点。没有统一的单类偏移能解释所有结果。
- O2 三种子的 QQP ROC-AUC 在 0% 下分别下降 0.19、0.26、0.25 个百分点。排序也有轻微变化，仅移动分类阈值无法恢复原排序。O2 的 MNLI 在 0% 下三个类别、三个种子的召回率都提高，其中中立类分别提高 2.13、3.95、3.04 个百分点。

### 4. 下一步（建议，未运行）

1. 先补齐较温和的保留比例。seed 43、44 × O1、O2 × 25%、50%，共 8 个配置、16 组任务评估。复用完整模型和 seed 42 相同档位，保持划分和标准不变。固定同时报告两档，逐种子检查是否以较低的 QQP 成本保留 MNLI 增益。seed 42 的 50% 在两顺序中也只提高了 0.8、0.9 个百分点，可能出现保护不足。
2. 若仍有冲突，优先在开发数据内做交叉拟合的 QQP 阈值诊断，完整模型和干预模型用相同分折及同等调参预算。比较召回率、ROC-AUC、NLL 和原始准确率。保留原始结果，诊断不追溯改变 E-C 判断。若必须使用任务标签才能实施控制，单列任务已知的假设。
3. 在候选方案和判据固定前保留独立确认集，暂缓 E0–E4 正式训练。另行排查 SIQA 加入后 WinoGrande 的选项位置偏好。E-C 只支持 MNLI 和 QQP 的结论，不检验训练时删除 V 或旧任务特定方向的优势。

<a id="en"></a>

## English

**Reducing the new QQP V update reproducibly improved MNLI accuracy, but the cost to QQP varied by seed. Hold off on training.** With 0% retained, MNLI accuracy increased in all six seed–order combinations. Of the four new combinations, only seed 44 under O2 met both accuracy criteria. Retaining 10% gave the same pass pattern.

### 1. New seeds

We evaluated frozen Stacked 32 checkpoints without orthogonalization immediately after learning QQP. Only the new QQP V update across 16 layers was scaled. Base projections, older adapters, other updates and task heads were unchanged. QQP was introduced at stage 2 in O1 and stage 5 in O2. Task history also differs, so the order effect cannot be attributed to position alone.

The full model (100%) is the matched reference, 0% the primary intervention and 10% a sensitivity check. We kept the same 1,000 development examples per task, FP32, batch size 8 and maximum length 256. No confirmation examples were evaluated. Each delta is intervention minus full. Both denotes an MNLI gain of at least 1 percentage point and a QQP loss no larger than 0.5 points. Lower true-label NLL is better. Seed 42 used archived exploratory predictions.

- **O1** At 0%, MNLI gained 0.5 and 0.6 points for seeds 43 and 44, while QQP lost 1.1 and 1.5 points. Neither target was met.
- **O2** Both new seeds beat the MNLI target, averaging +1.75 points. QQP lost 1.5 points for seed 43 and gained 0.7 for seed 44. The mean of −0.4 hides the loss for seed 43.
- NLL decreased for both tasks at both levels in all four new combinations. The slight QQP NLL increase seen for seed 42 under O2 did not recur.

| Seed | Order | V | MNLI Δpp | QQP Δpp | MNLI ΔNLL | QQP ΔNLL | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | O1 | 0% | +1.5 | +0.4 | −0.03484 | −0.03421 | ✓ |
| 42 | O1 | 10% | +1.3 | +0.4 | −0.03174 | −0.03210 | ✓ |
| 42 | O2 | 0% | +1.4 | +0.4 | −0.02291 | +0.00342 | ✓ |
| 42 | O2 | 10% | +1.6 | +0.2 | −0.02098 | +0.00251 | ✓ |
| 43 | O1 | 0% | +0.5 | −1.1 | −0.02401 | −0.02744 | × |
| 43 | O1 | 10% | +0.2 | −0.9 | −0.02209 | −0.02510 | × |
| 43 | O2 | 0% | +1.7 | −1.5 | −0.01988 | −0.01599 | × |
| 43 | O2 | 10% | +1.8 | −1.5 | −0.01822 | −0.01482 | × |
| 44 | O1 | 0% | +0.6 | −1.5 | −0.02391 | −0.02506 | × |
| 44 | O1 | 10% | +0.7 | −1.3 | −0.02185 | −0.02316 | × |
| 44 | O2 | 0% | +1.8 | +0.7 | −0.02393 | −0.00660 | ✓ |
| 44 | O2 | 10% | +1.5 | +0.7 | −0.02226 | −0.00700 | ✓ |

### 2. Three-seed results

Mean ± sample SD across seeds. Differences were paired within seed and order before aggregation.

| Order | Task | V | Accuracy (%) | Δpp | ΔNLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| O1 | MNLI | 100% | 79.57 ± 1.70 | — | — |
| O1 | MNLI | 0% | 80.43 ± 1.16 | +0.87 ± 0.55 | −0.02759 ± 0.00628 |
| O1 | MNLI | 10% | 80.30 ± 1.25 | +0.73 ± 0.55 | −0.02523 ± 0.00564 |
| O1 | QQP | 100% | 85.53 ± 0.25 | — | — |
| O1 | QQP | 0% | 84.80 ± 1.05 | −0.73 ± 1.00 | −0.02890 ± 0.00475 |
| O1 | QQP | 10% | 84.93 ± 0.95 | −0.60 ± 0.89 | −0.02679 ± 0.00470 |
| O2 | MNLI | 100% | 78.47 ± 1.00 | — | — |
| O2 | MNLI | 0% | 80.10 ± 1.20 | +1.63 ± 0.21 | −0.02224 ± 0.00211 |
| O2 | MNLI | 10% | 80.10 ± 0.95 | +1.63 ± 0.15 | −0.02049 ± 0.00206 |
| O2 | QQP | 100% | 85.83 ± 0.99 | — | — |
| O2 | QQP | 0% | 85.70 ± 1.08 | −0.13 ± 1.19 | −0.00639 ± 0.00971 |
| O2 | QQP | 10% | 85.63 ± 0.97 | −0.20 ± 1.15 | −0.00644 ± 0.00868 |

For 0%, paired 95% intervals in percentage points were [+0.20, +1.50] for MNLI and [−1.37, −0.13] for QQP under O1, and [+0.97, +2.30] and [−0.70, +0.47] under O2. The 10,000 question-level bootstrap resamples shared indices across seeds. These intervals describe example uncertainty conditional on the checkpoints. The O2 QQP interval still allows losses beyond the tolerance.

### 3. Why accuracy and NLL diverged

The following diagnostics were exploratory and did not affect the selection rule.

- Across the three primary comparisons exceeding the QQP cost tolerance, 70 of 79 changed predictions fell in the lowest decile of the full model's logit gap. Counts are per model and can include the same question multiple times.
- For O2 seed 43, 19 answers became incorrect and four became correct. Unchanged predictions contributed −0.02085 to the overall mean NLL change and flips contributed +0.00486, giving −0.01599.
- O2 seed 43 predicted just one fewer duplicate, yet recall declined by 1.10 points for non-duplicates and 2.20 for duplicates. O1 seed 44 predicted 13 fewer duplicates and duplicate recall dropped by 3.85 points. A single class preference does not explain all losses.
- Under O2, full removal reduced QQP ROC-AUC by 0.19, 0.26 and 0.25 points across seeds. Threshold changes alone cannot restore the original ranking. MNLI recall improved for every class in all three O2 seeds, with neutral gains of 2.13, 3.95 and 3.04 points.

### 4. Proposed follow-up, not started

Complete the 25% and 50% retention comparisons for seeds 43 and 44 under both orders, adding eight configurations and 16 task evaluations. Reuse the full references and seed-42 runs. Keep both levels and the same targets. Seed 42 gained only 0.8 and 0.9 MNLI points at 50%, so milder scaling could sacrifice too much benefit.

If the conflict remains, compare cross-fitted QQP thresholds within development data using the same folds and tuning budget for full and scaled models. Preserve the original E-C outcome. Report any task-identity assumption. Keep independent confirmation and E0–E4 training on hold. Investigate the SIQA-related WinoGrande position effect separately. These evaluations do not establish that removing V during training helps or that old-task-specific directions are superior.

## 运行记录与数据 / Run and evidence

2026-12-18 02:18:00–02:20:42 AEDT · RTX 4090 · 162 s · peak allocated 5.29 GiB. All four checkpoints passed restoration checks. 28 new files verified. Recomputed 24,000 new predictions and 12,000 archived predictions over 2,000 development examples. No weights were written.

[原始结果 / Raw](../../../outputs/continual_v4_ec_20261218/metrics.csv) · [运行日志 / Log](../../../outputs/continual_v4_ec_20261218.log) · [逐种子 / By seed](by_seed.csv) · [判据 / Criteria](criteria.csv) · [汇总 / Summary](summary.csv) · [区间 / Intervals](intervals.csv) · [类别 / Classes](by_class.csv) · [翻转 / Flips](changes.csv) · [QQP ranking](qqp_ranking.csv) · [审计 / Audit](audit.json) · [Recompute](../audit_ec.py) · [SHA-256](remote.sha256) · [SVG](accuracy.svg)
