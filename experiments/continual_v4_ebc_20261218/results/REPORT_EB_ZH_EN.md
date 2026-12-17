# E-B · 减弱 QQP 的 V 更新对其他旧任务的影响 | Effects on other retained tasks

[中文](#zh) · [English](#en) · [运行规则 / Protocol](../PROTOCOL.md) · [上一轮 / Previous run](../../continual_v4_vscale_20261218/results/REPORT_VSCALE_ZH_EN.md)

<a id="zh"></a>

## 中文报告

**9 组评估完成，按预设条件暂停 E-C。** 唯一触发停止的比较是 WinoGrande 在 10% 保留档比完整模型少答对 7/1,000 条，降幅 0.7 个百分点。没有发现运行故障。现有证据不足以断定该下降能跨种子复现，也不能据此认定 0% 安全。

### 设计与判断

使用 O2、seed 42、学完 QQP 后的无正交 Stacked 32 检查点。仅在前向计算时，将 16 层新增 QQP 的 V 更新分别保留 100%（full）、0% 和 10%。保留基座、其他投影、旧适配器及对应任务头。沿用原冻结评估样本。没有打开 E 的独立确认集。

运行前设定了暂停条件。任一干预下，只要有一个旧任务相对 full 的准确率下降**超过 0.5 个百分点**，或真类负对数似然（NLL）上升**至少 0.01**，就暂停 E-C。该规则只用于决定是否继续运行。旧 E 筛选使用的准确率预算在此按任务应用，NLL 限额为此次新增。括号内为相对 full 的准确率差，单位为百分点。ΔNLL 为干预减 full，负值更好。“加入前”来自相同样本上的前一阶段检查点。

| 任务 | 样本 | 加入前 | full | 0% | 10% | 0% ΔNLL | 10% ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 872 | 92.66% | 91.40% | 92.32% (+0.92) | 92.32% (+0.92) | −0.010798 | −0.010129 |
| SIQA | 1,000 | 65.40% | 66.20% | 66.20% (0.00) | 66.10% (−0.10) | −0.002672 | −0.002760 |
| WinoGrande | 1,000 | 54.20% | 54.30% | 53.80% (−0.50) | **53.60% (−0.70)** | −0.000561 | −0.000494 |

- **SST-2** 两档都净增 8 条正确预测。加入 QQP 时净损失 11 条，干预后仍比加入前少 3 条。
- **SIQA** 关闭新增 V 后仍保留了 +0.80 个百分点的正迁移。净准确率不变的背后有 22 条改对、22 条改错，另有 9 条在错误选项之间变化。
- **WinoGrande** 0% 净损失 5 条，恰好在容忍边界。10% 净损失 7 条，比容许损失多 2 条。两个配置相对加入 QQP 前分别低 0.4、0.6 个百分点。所有六项 NLL 均改善。

### WinoGrande 的预测发生了什么变化？

按[输入与标签映射](../../../intruder_experiment/data.py)，类别 0 对应选项 1。下表按正确答案的位置拆分，相对 full 统计纠正和损害。

| V 保留 | 选择选项 1 次数 | 正确项为 1 时答对 | 正确项为 2 时答对 | 错转对 | 对转错 |
|---|---:|---:|---:|---:|---:|
| 100% | 541 | 297/510 (58.24%) | 246/490 (50.20%) | 0 | 0 |
| 0% | 574 | 311/510 (60.98%) | 227/490 (46.33%) | 27 | 32 |
| 10% | 572 | 309/510 (60.59%) | 227/490 (46.33%) | 24 | 31 |

1. **响应高度相似。** 10% 改变了 55 条预测，全部包含在 0% 改变的 59 条中，两档仅 4 条答案不同。10% 相对 full 在选项 1 正确的样本中多答对 12 条，在选项 2 正确的样本中少答对 19 条。选择第一项的次数增加了 31 次。是否由选项位置造成，仍需交换选项复测。
2. **翻转集中在分类边界。** 10% 改变的 55 条中有 39 条位于 full 前两名 logit 差值最小的 10% 样本内。翻转样本的差值中位数为 0.025，全体为 0.222。类别未变的样本对全体平均 NLL 贡献 −0.000756，翻转样本贡献 +0.000262，合计 −0.000494。这解释了平均损失改善与准确率下降同时出现。
3. **不确定性。** 固定模型，对样本做 10,000 次配对 bootstrap。相对 full，0% 与 10% 准确率差的描述性 95% 区间分别为 [−2.0, +1.0] 和 [−2.1, +0.7] 个百分点。区间均跨零。单个种子的阈值触发足以暂停本轮 E-C，不能证明有稳定损害，也不能证明无害。

### 建议的下一步，尚未运行

优先做 WinoGrande 选项互换诊断。保留相同句子，将两个候选答案互换并同时翻转标签。重用已有原序预测，只需 3 个新的交换顺序条件（full、0%、10%）。把交换后的类别映回原答案，比较同一语义答案的一致率、两种排列平均准确率、选项 1 选择率和真类 NLL。保持 batch、样本顺序、模板和长度设置，检查交换是否引起截断变化。

若两种排列平均后损失消失、同时语义一致率下降，优先研究选项位置敏感性。若两种排列均受损，优先试更温和的 25%、50% 保留或按任务控制。若仍不确定，另立针对 WinoGrande 的多种子诊断。原 E-C 只覆盖 MNLI 和 QQP，无法单独验证此次阻塞项。先修订验证范围，再决定是否扩展。保持独立确认集及 E0–E4 正式训练暂停。

---

<a id="en"></a>

## English report

**All nine evaluations finished. E-C was held under the precommitted rule.** Only one comparison triggered the stop. At 10% retention, WinoGrande lost seven correct responses per 1,000 examples relative to full, a decline of 0.7 percentage points. Execution completed normally. This single seed cannot establish a reproducible loss or certify zero retention as safe.

### Design and decision

We evaluated unregularised Stacked 32 after QQP in O2 with training seed 42. During inference, only the new QQP V update across 16 layers was retained at 100% (full), 0% or 10%. The base model, other projections, earlier adapters and task heads remained active. The evaluation used the original frozen examples. The independent E confirmation set stayed closed.

The operating rule stopped E-C if any intervention on any retained task lost **more than 0.5 percentage points** of accuracy or increased true-label negative log-likelihood (NLL) by **at least 0.01** relative to full. We extended the earlier accuracy budget to individual tasks and added the NLL criterion for this run. This rule allocates compute and does not test significance. Parentheses give accuracy changes in percentage points. Negative ΔNLL favours the intervention. Before denotes the pre-QQP checkpoint on the same examples.

| Task | N | Before | Full | 0% | 10% | 0% ΔNLL | 10% ΔNLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| SST-2 | 872 | 92.66% | 91.40% | 92.32% (+0.92) | 92.32% (+0.92) | −0.010798 | −0.010129 |
| SIQA | 1,000 | 65.40% | 66.20% | 66.20% (0.00) | 66.10% (−0.10) | −0.002672 | −0.002760 |
| WinoGrande | 1,000 | 54.20% | 54.30% | 53.80% (−0.50) | **53.60% (−0.70)** | −0.000561 | −0.000494 |

- **SST-2** regained eight of the eleven net correct responses lost after adding QQP under either setting.
- **SIQA** retained the 0.80-point positive transfer at zero retention. The unchanged net score masked 22 corrections, 22 newly incorrect responses and nine switches between incorrect options.
- **WinoGrande** lost five net correct responses at 0%, exactly at the boundary. At 10% the net loss of seven exceeded the allowance by two. Relative to the pre-QQP model, the drops were 0.4 and 0.6 points respectively. All six NLL comparisons improved.

### WinoGrande prediction changes

The [label mapping](../../../intruder_experiment/data.py) assigns class 0 to option 1. Corrections and newly incorrect answers are relative to full.

| V retained | Option 1 choices | Correct when 1 is true | Correct when 2 is true | Corrected | Newly incorrect |
|---|---:|---:|---:|---:|---:|
| 100% | 541 | 297/510 (58.24%) | 246/490 (50.20%) | 0 | 0 |
| 0% | 574 | 311/510 (60.98%) | 227/490 (46.33%) | 27 | 32 |
| 10% | 572 | 309/510 (60.59%) | 227/490 (46.33%) | 24 | 31 |

1. **Overlap.** All 55 changes at 10% were among the 59 changes at 0%. Only four predictions differed between settings. Relative to full, 10% gained 12 correct responses when option 1 was true and lost 19 when option 2 was true. The model selected option 1 an additional 31 times. A swap test is needed to isolate position effects.
2. **Decision margins.** Of 55 changes at 10%, 39 fell in the lowest decile of the full model’s top-two logit margin. The median margin was 0.025 for flips and 0.222 overall. Unchanged predictions contributed −0.000756 to the average NLL change and flips contributed +0.000262, giving −0.000494 overall. This explains the simultaneous improvement in mean loss and decline in accuracy.
3. **Uncertainty.** With the checkpoint fixed, 10,000 paired example bootstraps gave descriptive 95% intervals of [−2.0, +1.0] and [−2.1, +0.7] percentage points for 0% and 10% versus full. Both include zero. Crossing the operating threshold warrants the pause without establishing either persistent harm or safety.

### Proposed follow-up, not started

Swap WinoGrande options and invert the labels while keeping each sentence fixed. Reuse original predictions and run only the three swapped settings (full, 0%, 10%). Map predictions back to answer identity. Compare semantic consistency, accuracy averaged across both permutations, option 1 frequency and true-label NLL. Keep batch size, sample order, template and length fixed. Check whether truncation changes.

If averaging permutations removes the loss while answer consistency drops, investigate position sensitivity first. If both permutations deteriorate, try retaining 25% or 50% or explore task-dependent scaling. If uncertain, design a separate multi-seed WinoGrande diagnostic. The original E-C covers only MNLI and QQP and cannot directly test this concern. Revisit the scope before expanding. Keep confirmation and E0–E4 training on hold.

## 数据与复核 / Evidence

悉尼时间 2026-12-18 02:00:02–02:01:14。RTX 4090，峰值分配显存 5.05 GiB。三项基线的最大 logit 误差均为 0。14 份文件通过 SHA-256 核验，独立复算 8,616 次预测，共 2,872 条不同任务样本。模型权重未写回。

Runtime was 72 seconds. All three full replays matched the stored logits exactly. Local checks verified 14 file hashes and recomputed 8,616 predictions over 2,872 task examples. No checkpoint was modified.

[Run log](../../../outputs/continual_v4_ebc_20261218.log) · [Gate](../../../outputs/continual_v4_ebc_20261218/gate.json) · [Status](../../../outputs/continual_v4_ebc_20261218/end.json) · [Verified metrics](B_verified.csv) · [Class counts](B_per_class.csv) · [Prediction changes](B_prediction_changes.csv) · [Audit](audit.json) · [Checksums](remote.sha256) · [Recompute](../audit.py)
