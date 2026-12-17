# E-D1.1 · 学习 QQP 前后的 MNLI 遗忘 / MNLI forgetting across the QQP transition

[中文](#zh) · [English](#en) · [方案 / Protocol](../PROTOCOL.md) · [E-D1](../../continual_v4_ed1_20261218/results/REPORT_ED1_ZH_EN.md)

<a id="zh"></a>

## 中文

**建议继续 E-D1.2 的 O1 双层段预检，共 24 组。** O1 的观测净损失为 18 题，超过原来设定的 10 题恢复目标。关闭全部新增 V 更新能修复部分单段无法修复的实际错误，也会抵消一部分学习 QQP 后的收益。双段实验可以检验这两种变化能否分开。E-D1.2 尚未启动，原 E-D1 的筛选结论不变。

### 两次新增评估

使用 seed 43、冻结无正交 Stacked 32，在完全相同的 1,000 个 MNLI 开发样本上评估学习 QQP 前的两个检查点，学习后复用 E-C 完整模型预测。O1 的前序模型只学过 MNLI，O2 已依次学过 MNLI、WinoGrande、SST-2、SIQA。每个阶段启用当时全部累计适配器，使用原 MNLI 分类头。FP32、math SDPA、batch 8、长度 256。未训练、修改权重或评估独立确认集。

| 顺序 / Order | 阶段 / Stage | 学习前 / Before | 学习后 / After | 遗忘 / Drop (pp) | 95% CI (pp) | ΔNLL | 对→错 / Lost | 错→对 / Gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| O1 | 1 → 2 | 82.3% | 80.5% | 1.8 | [0.0, 3.6] | +0.0748 | 51 | 33 |
| O2 | 4 → 5 | 81.0% | 78.4% | 2.6 | [0.7, 4.5] | +0.0575 | 61 | 35 |

遗忘 = 学习前准确率减学习后准确率。ΔNLL = 学习后真类负对数似然减学习前，正值表示变差。O1 另有 10 题在错误类别间切换，O2 有 8 题。只衡量 QQP 这一步的变化。

- O1 的 NLL 从 0.5280 升至 0.6028，变化的 95% 区间为 [0.0326, 0.1167]。O2 从 0.5240 升至 0.5815，变化区间为 [0.0218, 0.0924]。
- 两顺序的遗忘差 O2 − O1 为 +0.8 个百分点，区间 [−1.3, +2.9]。O1 准确率损失区间下界也触及零。结果足以支持一次开发集诊断，不能据此断言 O2 一定遗忘更多。按题进行 10,000 次配对 bootstrap，跨顺序使用相同题号，固定训练种子。
- 净损失主要集中在中立类。O1 中立类召回从 79.64% 降至 73.56%，净少答对 20 题，蕴含类净增 2 题，矛盾类持平。O2 中立类从 79.33% 降至 72.95%，净少答对 21 题，另两类分别净少 1 和 4 题。

### 对照上轮干预

复用 E-C 中关闭全部 16 层新增 QQP V 更新的预测，以及 E-D1 中四次单段关闭的预测。将学习前正确、学习后错误、干预后重新正确记为真正修复。每题只计算一次。

| 逐题分解 | O1 | O2 |
|---|---:|---:|
| 学习后由对转错 | 51 | 61 |
| 任一单段能修复的不同题数 | 9 | 20 |
| 全层关闭修复的原遗忘题 | 16 | 22 |
| 其中无单段能单独修复的题 | 9 | 4 |
| 全层关闭额外改对学习前后都错的题 | 1 | 3 |
| 全层关闭抵消学习 QQP 后新增的正确答案 | 12 | 8 |
| 全层关闭破坏学习前后都正确的题 | 0 | 0 |
| 全层关闭净增正确答案 | 5 | 17 |

上轮发现 O1 有 9 题在全层关闭时改对，任何一个单段都未改对。本轮确认这 9 题在学习 QQP 前全部答对，其中 5 题为中立类。O2 相应的 6 题中有 4 题是真正修复。该现象也可能来自多个较小变化累积后越过分类边界，尚不足以证明层间协同。

### E-D1.2 建议

1. 先限定 O1、seed 43。用 0–3、4–7、8–11、12–15 四个层段的全部六种两两组合。每对比较联合关闭和等移除权重范数的全层缩放，两任务共 24 组。基线继续复用 E-C。
2. 沿用原判据。相对完整模型 MNLI 净增至少 10 题、QQP 净损失至多 5 题。相对匹配对照两任务均不下降，至少一项提高。O1 相应准确率门槛为 MNLI ≥ 81.5%、QQP ≥ 85.3%。
3. 单列 51 道遗忘题中的修复数、33 道新增正确题中的回退数、稳定正确题损失及分类型召回。追踪 9 题用于解释，避免将事后挑出的题作为选优依据。只有符合标准的组合才固定后复核 O2，再考虑其他种子。

<a id="en"></a>

## English

**Proceed with a 24-evaluation O1 block-pair pilot.** The observed net loss of 18 items exceeds the ten-item recovery target. Prior interventions suggest that some losses can be reversed while gains from learning QQP may also be undone. E-D1.2 has not started. The original E-D1 decision stands.

### Paired transition

We evaluated the two pre-QQP frozen Stacked 32 checkpoints without orthogonalization for seed 43. We reused E-C full-model predictions after QQP and matched the same 1,000 MNLI development items. O1 had learned MNLI only. O2 had learned MNLI, WinoGrande, SST-2 and SIQA. All adapters available at each stage were active. The MNLI head, FP32, math SDPA, batch size 8 and length 256 were unchanged. No training or confirmation evaluation took place.

| 顺序 / Order | 阶段 / Stage | 学习前 / Before | 学习后 / After | 遗忘 / Drop (pp) | 95% CI (pp) | ΔNLL | 对→错 / Lost | 错→对 / Gained |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| O1 | 1 → 2 | 82.3% | 80.5% | 1.8 | [0.0, 3.6] | +0.0748 | 51 | 33 |
| O2 | 4 → 5 | 81.0% | 78.4% | 2.6 | [0.7, 4.5] | +0.0575 | 61 | 35 |

Forgetting is pre- minus post-QQP accuracy. NLL change is post minus pre. Wrong-to-wrong switches affected ten items in O1 and eight in O2. The estimates describe the immediate QQP transition.

- NLL increased from 0.5280 to 0.6028 in O1 and from 0.5240 to 0.5815 in O2. The paired 95% intervals for the increases were [0.0326, 0.1167] and [0.0218, 0.0924].
- The O2 minus O1 difference in forgetting was +0.8 points [−1.3, +2.9]. The O1 accuracy interval touches zero. The 10,000 paired bootstrap draws shared item indices between orders and condition on a single training seed. There is insufficient evidence to rank the two orders.
- Neutral recall fell from 79.64% to 73.56% in O1 and from 79.33% to 72.95% in O2. These correspond to net losses of 20 and 21 correct neutral answers.

### What did the V interventions recover?

A recovered item was correct before QQP, wrong afterwards and correct again after intervention. In O1, removing the entire new QQP V update recovered 16 of 51 lost items and corrected one item previously wrong at both stages. It also reversed 12 of the 33 gains and damaged no consistently correct items, yielding five net gains. In O2 the corresponding counts were 22 recoveries, three other corrections and eight reversals, yielding 17 net gains.

All nine O1 corrections achieved by full V removal but missed by each single block were genuine recoveries. Five were neutral. Four of six such O2 corrections were recoveries. This motivates testing block pairs, although cumulative shifts across a decision boundary could also explain this pattern.

### Proposed E-D1.2

Test all six pairs of the four blocks in O1, seed 43, with one matched uniform control per pair and both tasks. Retain the original targets of MNLI ≥ 81.5% and QQP ≥ 85.3% for this checkpoint. Require no loss versus the matched control on either task and improvement on at least one. Report recoveries, reversals, damage to consistently correct items and class recalls. Keep the nine post hoc items descriptive. Only carry qualifying fixed pairs to O2 before considering other seeds.

## 记录 / Evidence

2026-12-18 02:43:49–02:44:14 AEDT · 25 s · RTX 4090 · peak 5.23 GiB · 5 new files verified · maximum replay error 0.

[阶段变化 / Transitions](transitions.csv) · [逐类 / Classes](by_class.csv) · [干预分解 / Interventions](interventions.csv) · [重叠 / Overlap](overlap.csv) · [逐题 / Items](by_item.csv) · [复核 / Audit](audit.json) · [复算 / Script](../audit_ed11.py) · [运行日志 / Log](../../../outputs/continual_v4_ed11_20261218.log) · [原始指标 / Metrics](../../../outputs/continual_v4_ed11_20261218/metrics.csv)
