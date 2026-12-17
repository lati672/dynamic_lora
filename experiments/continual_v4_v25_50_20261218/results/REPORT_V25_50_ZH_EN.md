# QQP V 更新的五档对照 / Five retention levels for the QQP V update

[中文](#zh) · [English](#en) · [方案 / Protocol](../PROTOCOL.md) · [E-C](../../continual_v4_ec_20261218/results/REPORT_EC_ZH_EN.md) · [层级实验建议 / Layer pilot](../LAYER_PILOT.md)

<a id="zh"></a>

## 中文

**建议启动小规模层级干预预检，暂缓正式训练。** 补测 25% 和 50% 后，新增种子在四个干预比例下的通过情况完全相同。seed 44 的 O2 同时达标，其余三个组合在所有已测比例下都没有同时达标。现有数据支持检验层的位置是否重要，尚不能确定哪一层有害。

### 1. 本次补测

冻结无正交 Stacked 32，O1 在第 2 阶段、O2 在第 5 阶段学完 QQP。只缩放新增 QQP 适配器在全部 16 层的 V 更新。100% 为同种子、同顺序的完整基线，0% 关闭该增量。O1、O2 同时改变历史任务和学习位置。先看新增的 seed 43、44，再与此前探索的 seed 42 合并。

每行的 Δ 为干预减完整模型，准确率以百分点计，真类负对数似然（NLL）越低越好。Both 表示 MNLI 提高至少 1 个百分点且 QQP 下降不超过 0.5 个百分点。seed 42 使用已保存的预测。

| Seed | Order | V | MNLI Δpp | QQP Δpp | MNLI ΔNLL | QQP ΔNLL | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | O1 | 50% | +0.8 | +0.1 | −0.01858 | −0.02060 | × |
| 42 | O1 | 25% | +1.0 | +0.1 | −0.02695 | −0.02835 | ✓ |
| 42 | O2 | 50% | +0.9 | +0.3 | −0.01258 | −0.00000031 | × |
| 42 | O2 | 25% | +1.0 | +0.4 | −0.01797 | +0.00134 | ✓ |
| 43 | O1 | 50% | −0.2 | −0.2 | −0.01362 | −0.01464 | × |
| 43 | O1 | 25% | +0.1 | −0.6 | −0.01908 | −0.02136 | × |
| 43 | O2 | 50% | +1.3 | −0.7 | −0.01092 | −0.00904 | × |
| 43 | O2 | 25% | +1.5 | −1.3 | −0.01562 | −0.01285 | × |
| 44 | O1 | 50% | +0.4 | −0.6 | −0.01292 | −0.01419 | × |
| 44 | O1 | 25% | +0.6 | −1.0 | −0.01864 | −0.02006 | × |
| 44 | O2 | 50% | +1.0 | +0.4 | −0.01419 | −0.00607 | ✓ |
| 44 | O2 | 25% | +1.4 | +0.1 | −0.01952 | −0.00711 | ✓ |

新增 16 组的 NLL 均低于各自的完整基线，但两个比例都只在四个新增组合中的一个组合同时满足准确率要求。seed 43 的 O2 从 25% 改为 50%，QQP 损失从 1.3 缩小到 0.7 个百分点，仍超过预算。seed 43 的 O1 在 50% 下保住了 QQP，却没有恢复 MNLI。

### 2. 三种子合并

同一训练种子内配对，准确率变化报告均值 ± 种子间样本标准差。ΔNLL 报告三种子均值。Both 表示该行同时达标的种子数。绿色区域为目标范围，折线只连接实测点。

![五档干预与逐种子结果](doses.png)

| Order | V | MNLI Δpp | QQP Δpp | MNLI ΔNLL | QQP ΔNLL | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O1 | 0% | +0.87 ± 0.55 | −0.73 ± 1.00 | −0.02759 | −0.02890 | 1/3 |
| O1 | 10% | +0.73 ± 0.55 | −0.60 ± 0.89 | −0.02523 | −0.02679 | 1/3 |
| O1 | 25% | +0.57 ± 0.45 | −0.50 ± 0.56 | −0.02156 | −0.02325 | 1/3 |
| O1 | 50% | +0.33 ± 0.50 | −0.23 ± 0.35 | −0.01504 | −0.01648 | 0/3 |
| O2 | 0% | +1.63 ± 0.21 | −0.13 ± 1.19 | −0.02224 | −0.00639 | 2/3 |
| O2 | 10% | +1.63 ± 0.15 | −0.20 ± 1.15 | −0.02049 | −0.00644 | 2/3 |
| O2 | 25% | +1.30 ± 0.26 | −0.27 ± 0.91 | −0.01770 | −0.00621 | 2/3 |
| O2 | 50% | +1.07 ± 0.21 | 0.00 ± 0.61 | −0.01256 | −0.00504 | 1/3 |

- **O1 的主要限制是 MNLI 收益不足。** 即使关闭新增 V，三种子平均增益也只有 0.87 个百分点。seed 43、44 的最佳实测增益分别为 0.5、0.7 个百分点。
- **O2 的主要限制是 QQP 成本随种子波动。** 50% 下三种子平均 MNLI +1.07、QQP 0.00。seed 42 的 MNLI 只有 +0.9，seed 43 的 QQP 为 −0.7，只有 seed 44 通过。每任务 1,000 条样本，前两种子分别距离对应标准 1 条、2 条，边界附近不宜作强结论。
- **跨两顺序看**，0%、10%、25% 均有 3/6 个组合同时达标，50% 为 1/6。前三档通过的组合完全相同。不能由四个离散点排除所有未测比例，但继续微调统一比例容易把开发集波动当成效果。

O2、50% 的配对 95% 区间为 MNLI [+0.63, +1.53]、QQP [−0.40, +0.40] 个百分点。固定三组模型，同一题在各模型间共用重采样索引，按题 bootstrap 10,000 次。该区间不包括重新训练产生的种子不确定性。均值和逐种子判据分别报告。

### 3. QQP 分类阈值能否解决冲突？

使用保存的 QQP logits 做事后诊断。所有模型共用一次分层五折划分。每轮在另外四折选取重复类与非重复类 logit 差的阈值，在留出折预测。候选值为 −1 到 1，步长 0.05，优先准确率最高、最接近零的值。完整模型也单独调阈值。该结果不改变原始判据。

- seed 43、O2 在 25% 和 50% 下，QQP 相对完整模型的折外准确率差分别为 −1.5 和 −0.6 个百分点，仍超预算。两档下模型均只净多预测 1 条重复问句，但两类召回率均下降。
- seed 44、O1 的 50% 档在阈值调整后从 −0.6 改为 −0.2 个百分点，MNLI 仍仅提高 0.4。O2 的 QQP ROC-AUC 在两档、三个种子中均小幅下降，幅度约 0.02 至 0.16 个百分点。没有证据表明单独调整阈值能稳定解决两任务冲突。

### 4. 下一步

优先做[层级预检](../LAYER_PILOT.md)。固定 seed 43，把 16 层分成四个连续区段，每次仅关闭一个区段新增的 QQP V 更新，再与移除更新量相等的全层缩放比较。两种任务顺序合计 32 组评估。先看同等干预强度下能否额外保护 MNLI 并控制 QQP 损失。若有候选，固定区段后复核 seed 42、44。此次未启动预检、正式训练或确认集评估。

<a id="en"></a>

## English

**Proceed to a small layer intervention pilot. Keep training on hold.** Across the four tested interventions, the same single new combination met both accuracy targets, seed 44 under O2. The results motivate an experiment on layer location. They do not identify harmful layers.

### 1. Additional evaluations

We scaled only the new QQP V update across all 16 layers of frozen Stacked 32 checkpoints without orthogonalization. QQP was learned at stage 2 in O1 and stage 5 in O2. The orders differ in both position and history. We evaluated seeds 43 and 44 and reused archived seed-42 predictions. All deltas use the matched 100% reference. Accuracy changes are percentage points. Lower NLL is better. Both indicates that MNLI gained at least 1 point and QQP lost at most 0.5 points.

| Seed | Order | V | MNLI Δpp | QQP Δpp | MNLI ΔNLL | QQP ΔNLL | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | O1 | 50% | +0.8 | +0.1 | −0.01858 | −0.02060 | × |
| 42 | O1 | 25% | +1.0 | +0.1 | −0.02695 | −0.02835 | ✓ |
| 42 | O2 | 50% | +0.9 | +0.3 | −0.01258 | −0.00000031 | × |
| 42 | O2 | 25% | +1.0 | +0.4 | −0.01797 | +0.00134 | ✓ |
| 43 | O1 | 50% | −0.2 | −0.2 | −0.01362 | −0.01464 | × |
| 43 | O1 | 25% | +0.1 | −0.6 | −0.01908 | −0.02136 | × |
| 43 | O2 | 50% | +1.3 | −0.7 | −0.01092 | −0.00904 | × |
| 43 | O2 | 25% | +1.5 | −1.3 | −0.01562 | −0.01285 | × |
| 44 | O1 | 50% | +0.4 | −0.6 | −0.01292 | −0.01419 | × |
| 44 | O1 | 25% | +0.6 | −1.0 | −0.01864 | −0.02006 | × |
| 44 | O2 | 50% | +1.0 | +0.4 | −0.01419 | −0.00607 | ✓ |
| 44 | O2 | 25% | +1.4 | +0.1 | −0.01952 | −0.00711 | ✓ |

NLL improved in all 16 new task evaluations. Only one of four new seed–order combinations met both accuracy criteria at each level. O2 seed 43 reduced its QQP cost from 1.3 to 0.7 points at 50% retention, still beyond the tolerance. O1 seed 43 preserved QQP at 50% but lost MNLI accuracy.

### 2. Paired changes across three seeds

Accuracy deltas show means ± sample standard deviations across training seeds. NLL deltas are means. Both counts seeds satisfying both criteria.

| Order | V | MNLI Δpp | QQP Δpp | MNLI ΔNLL | QQP ΔNLL | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| O1 | 0% | +0.87 ± 0.55 | −0.73 ± 1.00 | −0.02759 | −0.02890 | 1/3 |
| O1 | 10% | +0.73 ± 0.55 | −0.60 ± 0.89 | −0.02523 | −0.02679 | 1/3 |
| O1 | 25% | +0.57 ± 0.45 | −0.50 ± 0.56 | −0.02156 | −0.02325 | 1/3 |
| O1 | 50% | +0.33 ± 0.50 | −0.23 ± 0.35 | −0.01504 | −0.01648 | 0/3 |
| O2 | 0% | +1.63 ± 0.21 | −0.13 ± 1.19 | −0.02224 | −0.00639 | 2/3 |
| O2 | 10% | +1.63 ± 0.15 | −0.20 ± 1.15 | −0.02049 | −0.00644 | 2/3 |
| O2 | 25% | +1.30 ± 0.26 | −0.27 ± 0.91 | −0.01770 | −0.00621 | 2/3 |
| O2 | 50% | +1.07 ± 0.21 | 0.00 ± 0.61 | −0.01256 | −0.00504 | 1/3 |

Under O1 the largest mean MNLI gain was 0.87 points. Seeds 43 and 44 never exceeded 0.5 and 0.7 points respectively. Under O2, retaining 50% gave mean changes of +1.07 on MNLI and 0.00 on QQP, but only seed 44 met both targets. Seed 42 fell one correct answer short on MNLI. Seed 43 lost two more correct QQP answers than allowed. The small margins warrant caution.

For O2 at 50%, paired 95% intervals were [+0.63, +1.53] for MNLI and [−0.40, +0.40] for QQP. The 10,000 question-level bootstrap draws shared indices across models. They capture sample uncertainty at fixed checkpoints. No tested fraction solved the trade-off consistently. Untested levels remain possible.

### 3. Exploratory QQP threshold check

All models shared the same stratified five folds. For each held-out fold, the other four selected the duplicate-minus-nonduplicate logit threshold maximizing accuracy on a grid from −1 to 1 in steps of 0.05, favoring ties closest to zero. Full and scaled models received equal tuning budgets. Original decisions were preserved.

O2 seed 43 still lost 1.5 and 0.6 points at 25% and 50% against the cross-fitted baseline. Both class recalls fell at the original threshold despite a net shift of just one extra duplicate prediction. For O1 seed 44 at 50%, threshold fitting reduced the QQP cost to 0.2 points but the MNLI gain remained 0.4. QQP ROC-AUC fell by about 0.02–0.16 points under O2 across the three seeds and both levels. Threshold fitting alone did not consistently resolve the conflict.

### 4. Follow-up

Use seed 43 for a diagnostic comparison of four contiguous blocks, each paired with a uniform control matched on the norm of the removed update. This requires 32 task evaluations across both orders. Freeze any candidate before checking seeds 42 and 44. The layer pilot, training and confirmation evaluation have not started.

## 复核 / Evidence

2026-12-18 02:24:53–02:26:48 AEDT · RTX 4090 · 115 s · peak 5.29 GiB · 19 files verified · 16 new + 44 reused evaluations · 60,000 predictions on 2,000 distinct development items · 24 first-batch checks, maximum logit error 0.

[汇总 / Summary](summary.csv) · [逐种子 / By seed](by_seed.csv) · [判据 / Criteria](criteria.csv) · [类别 / Recall](by_class.csv) · [翻转 / Flips](changes.csv) · [ROC-AUC](qqp_ranking.csv) · [五折 / Cross-fit](qqp_crossfit.csv) · [校验 / Audit](audit.json) · [复算 / Recompute](../audit_mid.py) · [原始指标 / Metrics](../../../outputs/continual_v4_v25_50_20261218/metrics.csv) · [日志 / Log](../../../outputs/continual_v4_v25_50_20261218.log) · [图 / SVG](doses.svg)
