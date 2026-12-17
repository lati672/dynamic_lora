# E-D1 · QQP V 更新的层级干预 / Layer interventions on the QQP V update

[中文](#zh) · [English](#en) · [预设判据 / Protocol](../PROTOCOL.md) · [五档对照 / Uniform doses](../../continual_v4_v25_50_20261218/results/REPORT_V25_50_ZH_EN.md)

<a id="zh"></a>

## 中文

**暂不进入原定 E-D2。** 32 组前向评估完成。没有一个层段在任一顺序中同时满足对完整模型与对匹配对照的要求。O2 有局部改善，但迁移至 O1 的证据不足。未启动其他种子、训练或独立确认评估。

### 1. 判据与测量

沿用 seed 43 冻结的无正交 Stacked 32。O1、O2 分别在第 2、5 阶段学完 QQP。历史和位置都不同。层号从 0 开始，分段关闭仅指将选中层内新增 QQP 的 V 增量置零。基座、旧适配器、其他投影和分类头保持不变。每项使用相同的 1,000 条 MNLI 或 QQP 开发样本。完整模型的 MNLI / QQP 准确率在 O1 为 80.5% / 85.8%，O2 为 78.4% / 86.3%。

U 为全 16 层统一保留 γ 的对照。两种操作移除的有效 V 更新具有相同的 Frobenius 范数。第一张表的 Δ 为分段关闭相对完整模型的准确率变化，vs U 为分段关闭相对 U 的准确率变化，单位为百分点。逐顺序必须同时满足以下要求，同一层段需在两种顺序均达标。

1. 相对完整模型，MNLI 净增至少 10 道正确答案，QQP 净损失不超过 5 道。
2. 相对 U，两任务均不下降，且至少一项提高。

![不同层段与等量全层缩放](blocks.png)

| Order | Layers | γ | MNLI Δ | QQP Δ | MNLI vs U | QQP vs U | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O1 | 0–3 | 37.81% | +0.2 | −0.8 | +0.4 | −0.4 | × |
| O1 | 4–7 | 42.33% | −0.1 | −0.7 | +0.1 | −0.2 | × |
| O1 | 8–11 | 57.65% | 0.0 | −0.1 | +0.2 | +0.3 | × |
| O1 | 12–15 | 68.18% | 0.0 | 0.0 | 0.0 | +0.5 | × |
| O2 | 0–3 | 37.73% | +1.1 | −0.3 | −0.3 | +1.0 | × |
| O2 | 4–7 | 41.05% | +1.5 | −0.6 | +0.1 | +0.7 | × |
| O2 | 8–11 | 58.75% | +1.0 | −0.2 | −0.4 | +0.4 | × |
| O2 | 12–15 | 69.23% | +0.4 | −0.1 | −0.8 | +0.2 | × |

### 2. 结果解读

- **O1 的瓶颈在 MNLI。** 关闭 0–3 层最多净增 2 题，还差 8 题。关闭 8–11 层比 U 分别提高 0.2、0.3 个百分点，但 MNLI 相对完整模型持平。关闭 12–15 层只改变 2 条 MNLI 预测，QQP 预测完全不变。
- **O2 的 0–3 和 8–11 层满足两项绝对目标。** 相对 U，分别少恢复 3、4 道 MNLI，多保留 10、4 道 QQP。它们改变了取舍，尚未在两任务同时胜过等量缩放。作为额外参照，O2 在匹配 12–15 层的统一保留 69.23% 档本身也能得到 +1.2 / −0.3。将获得绝对收益直接归功于特定位置需要谨慎。
- **O2 的 4–7 层距离通过最近。** MNLI 从 78.4% 升至 79.9%，QQP 从 86.3% 降至 85.7%，净损失 6 题，比上限多 1 题。相比 U 多答对 1 道 MNLI 和 7 道 QQP。逐题配对的 95% 区间分别为 [−0.6, +0.8]、[+0.1, +1.4] 个百分点。相对完整模型的区间分别为 [+0.7, +2.4]、[−1.2, 0.0]。O1 同一层段则为 −0.1 / −0.7。保留原判据，不将单顺序的接近达标改写为通过。
- **强度与位置仍需分开。** 前 8 层占全部新增 V 更新平方范数的 71.94%（O1）和 73.52%（O2）。范数匹配的最大相对误差小于 7×10⁻⁸。权重变化量匹配不保证各层输入引发的激活变化量相等。

### 3. 逐题与辅助指标

下表相对完整模型。ΔNLL 为真类负对数似然变化，越低越好。ΔAUC 是 QQP ROC-AUC 的百分点变化。+ 和 − 分别表示由错转对、由对转错的题数。

| Order | Layers | MNLI ΔNLL | QQP ΔNLL | QQP ΔAUC | MNLI + | MNLI − | QQP + | QQP − |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O1 | 0–3 | −0.00999 | +0.01125 | +0.000 | 10 | 8 | 8 | 16 |
| O1 | 4–7 | −0.00873 | −0.01881 | +0.128 | 5 | 6 | 2 | 9 |
| O1 | 8–11 | −0.00780 | −0.01392 | +0.035 | 4 | 4 | 0 | 1 |
| O1 | 12–15 | −0.00096 | −0.00529 | +0.007 | 1 | 1 | 0 | 0 |
| O2 | 0–3 | −0.00231 | +0.00472 | −0.041 | 16 | 5 | 6 | 9 |
| O2 | 4–7 | −0.01455 | −0.00684 | −0.087 | 17 | 2 | 2 | 8 |
| O2 | 8–11 | −0.00335 | −0.01031 | −0.036 | 11 | 1 | 1 | 3 |
| O2 | 12–15 | −0.00106 | −0.00381 | −0.006 | 4 | 0 | 0 | 1 |

O2 的 4–7 层提高了 MNLI 三类召回率，其中中立类提高 2.43 个百分点。QQP 预测为重复问句的总数不变，但两类召回率分别下降 0.47、0.82 个百分点。该层段相对 U 的 QQP 准确率高 0.7 个百分点，NLL 却高 0.00363。指标对取舍的描述不同。

使用 10,000 次配对 bootstrap，区间只反映此模型上的样本不确定性，未校正多重比较。seed 43 是根据此前冲突选出的诊断案例，两种顺序不代表两个独立种子。

### 4. 是否继续 E-D2

**暂缓全部 64 组跨种子验证。** 先用最少的额外评估查明 O1 的问题。以下均为建议，尚未运行。

1. 在相同开发集补测 seed 43 两种顺序加入 QQP 前的 MNLI，合计 2 次前向评估。当前的正增益仅表示优于加入 QQP 后的模型。先量化加入 QQP 时实际失去多少准确率，再解释 1 个百分点的目标。若 O1 原始损失很小，应单列其作为低干扰案例，保留 E-D1 的原判定。
2. O1 全层关闭能改对 17 道 MNLI，同时改错 12 道。其中 9 道改对的题在四个单段干预中都没改对。O2 有 6/25 道。多个小变化累积跨过分类边界也可能造成这一现象，不能据此认定层间协同。若 O1 确有值得恢复的损失，建议先在 O1 比较四个层段的六种两两组合，每种带匹配对照，两任务共 24 组。保留每一组结果，避免仅挑一个接近门槛的层段。
3. 若 O1 出现满足原标准的组合，先固定组合在 O2 检验，再考虑 seed 42、44。对有希望的组合补充输出扰动 RMS 对照。若没有候选，暂停扩大区段搜索，转查投影间干扰。

<a id="en"></a>

## English

**Hold the planned E-D2 replication.** All 32 evaluations completed. No block met both the full-model targets and the matched-control requirement even within one order. No additional seeds, training or confirmation evaluations were launched.

### Design and results

We tested frozen seed-43 Stacked 32 checkpoints without orthogonalization immediately after QQP, at stage 2 in O1 and stage 5 in O2. Both task history and position differ. Only the new QQP V update in one zero-indexed four-layer block was removed. U retained a uniform fraction γ across all 16 layers, matching the Frobenius norm of the removed effective weight updates. Each task reused the same 1,000 development examples. Full MNLI / QQP accuracy was 80.5% / 85.8% in O1 and 78.4% / 86.3% in O2.

Δ is the block change versus full, and vs U compares the block with its own matched control. Units are percentage points. A candidate had to gain at least 10 correct MNLI answers and lose at most five on QQP versus full, while matching or exceeding U on both tasks and improving at least one. The same block had to pass both orders.

| Order | Layers | γ | MNLI Δ | QQP Δ | MNLI vs U | QQP vs U | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O1 | 0–3 | 37.81% | +0.2 | −0.8 | +0.4 | −0.4 | × |
| O1 | 4–7 | 42.33% | −0.1 | −0.7 | +0.1 | −0.2 | × |
| O1 | 8–11 | 57.65% | 0.0 | −0.1 | +0.2 | +0.3 | × |
| O1 | 12–15 | 68.18% | 0.0 | 0.0 | 0.0 | +0.5 | × |
| O2 | 0–3 | 37.73% | +1.1 | −0.3 | −0.3 | +1.0 | × |
| O2 | 4–7 | 41.05% | +1.5 | −0.6 | +0.1 | +0.7 | × |
| O2 | 8–11 | 58.75% | +1.0 | −0.2 | −0.4 | +0.4 | × |
| O2 | 12–15 | 69.23% | +0.4 | −0.1 | −0.8 | +0.2 | × |

- **O1** gained at most two correct MNLI responses. Layers 8–11 outperformed U on both tasks but left MNLI accuracy unchanged versus full. Removing layers 12–15 changed only two MNLI predictions and no QQP predictions.
- **O2** layers 0–3 and 8–11 met both absolute targets. They retained 10 and four additional correct QQP answers versus U at a cost of three and four MNLI answers respectively. Uniform retention at 69.23%, the control for layers 12–15, also met the absolute targets at +1.2 / −0.3 points.
- **O2 layers 4–7** gained 15 correct MNLI answers and lost six QQP answers versus full, missing the tolerance by one. Versus U they gained one and seven answers. Paired 95% intervals in points were [−0.6, +0.8] and [+0.1, +1.4] versus U, and [+0.7, +2.4] and [−1.2, 0.0] versus full. The same block gave −0.1 / −0.7 points in O1.
- The first eight layers accounted for 71.94% and 73.52% of squared V update norm in O1 and O2. Maximum relative mismatch was below 7×10⁻⁸. Matched weight norms do not ensure matched activation changes.

### Additional diagnostics

Changes are relative to full. Lower NLL is better. QQP ROC-AUC changes use percentage points. The + and − columns count corrected and newly incorrect items.

| Order | Layers | MNLI ΔNLL | QQP ΔNLL | QQP ΔAUC | MNLI + | MNLI − | QQP + | QQP − |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| O1 | 0–3 | −0.00999 | +0.01125 | +0.000 | 10 | 8 | 8 | 16 |
| O1 | 4–7 | −0.00873 | −0.01881 | +0.128 | 5 | 6 | 2 | 9 |
| O1 | 8–11 | −0.00780 | −0.01392 | +0.035 | 4 | 4 | 0 | 1 |
| O1 | 12–15 | −0.00096 | −0.00529 | +0.007 | 1 | 1 | 0 | 0 |
| O2 | 0–3 | −0.00231 | +0.00472 | −0.041 | 16 | 5 | 6 | 9 |
| O2 | 4–7 | −0.01455 | −0.00684 | −0.087 | 17 | 2 | 2 | 8 |
| O2 | 8–11 | −0.00335 | −0.01031 | −0.036 | 11 | 1 | 1 | 3 |
| O2 | 12–15 | −0.00106 | −0.00381 | −0.006 | 4 | 0 | 0 | 1 |

For O2 layers 4–7, recall improved in all MNLI classes, including +2.43 points for neutral. The duplicate prediction count was unchanged but both QQP recalls fell. QQP accuracy was 0.7 points higher than U while NLL was 0.00363 higher. Intervals use 10,000 paired item bootstraps at fixed checkpoints with no multiplicity correction. Seed 43 was selected for a known conflict.

### Proposed next steps

Defer the 64-run replication. First measure MNLI on the same development items immediately before QQP in both orders for seed 43. This takes two evaluations and establishes how much accuracy was lost at that transition. Preserve the original decision if O1 had little interference.

Among the 17 O1 MNLI items corrected by removing all new V updates, nine were not corrected by any single block. O2 had six such items out of 25. Accumulated small changes can cross a classification boundary without any special interaction. If the O1 deficit warrants further investigation, test all six block pairs in O1 with matched controls on both tasks, totaling 24 evaluations. Freeze candidates before testing O2, then consider seeds 42 and 44. Check RMS activation perturbations for promising pairs. These follow-ups have not started.

## 运行与复核 / Evidence

2026-12-18 02:34:21–02:37:58 AEDT · RTX 4090 · 217 s · peak 5.29 GiB · 37 new files verified · 32,000 new and 4,000 reference predictions · 36 first-batch checks with zero maximum logit error.

[判据 / Criteria](criteria.csv) · [分任务 / Metrics](by_task.csv) · [匹配对照 / Matched differences](vs_uniform.csv) · [范数 / Norms](norms.csv) · [分类别 / Recall](by_class.csv) · [逐题重叠 / Overlap](overlap.csv) · [复核 / Audit](audit.json) · [复算脚本 / Script](../audit_ed1.py) · [日志 / Log](../../../outputs/continual_v4_ed1_20261218.log) · [原始指标 / Raw metrics](../../../outputs/continual_v4_ed1_20261218/metrics.csv) · [图 / SVG](blocks.svg)
