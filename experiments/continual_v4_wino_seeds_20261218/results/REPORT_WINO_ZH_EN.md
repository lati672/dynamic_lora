# WinoGrande 跨种子复核 / Cross-seed WinoGrande check

[中文](#zh) · [English](#en) · [实验方案 / Protocol](../PROTOCOL.md) · [E-B2](../../continual_v4_eb2_20261218/results/REPORT_EB2_ZH_EN.md)

<a id="zh"></a>

## 中文

**建议继续原 E-C，限于探索 MNLI 和 QQP 的跨种子表现。E-C 尚未启动。** 两个新增种子没有触发原顺序的暂停条件，也没有同时复现答案一致率和两次都答对比例下降。保留 seed 42 在 10% 档的历史告警。WinoGrande 的位置偏好限制了这次复核能提供的证据，不能据此宣称所有旧任务都受到保护。

### 研究设计

O2 第五阶段，冻结无正交 Stacked 32。仅改变新增 QQP 适配器在 16 层的 V 更新。seed 43 和 44 各做原顺序与交换选项两种评估，每种各保留 100%、0%、10%，共 12 组。0% 为主分析，10% 为敏感性分析。复用 seed 42 的六组预测。三种子均使用相同的 1,000 道题，交换后反转标签，按答案内容对齐。未训练或写回权重，未使用独立确认集。

### 新增种子

- **Seed 43** 原顺序准确率持平或提高 0.2 个百分点，两序平均分别提高 0.50 和 0.70 个百分点。但选择第一项的比例从 63.75% 升至 73.55% 和 72.55%，平均 NLL 也略升。准确率上升不能单独说明理解能力有提升。
- **Seed 44** 两档干预下，两个顺序均没有一道题改变预测。完整模型在 2,000 次作答中选了 1,997 次第二项。换序后同一答案的选择率只有 0.1%，两次都答对的题为零。这个基线几乎只选一个位置，很难用准确率检测进一步损害。
- 查阅 [D 的阶段记录](seed44_history.csv)，seed 44 在原顺序 1,000 题中选择第二项的次数依次为 273（学完 WinoGrande）、565（SST-2）、999（SIQA）、999（QQP）。在加入 QQP 前已经出现极端偏好。阶段间比较只能定位变化时间。建议单独对 SIQA 加入前后做双顺序复测，再测试停用新增 SIQA 适配器能否恢复一致率。

### 三种子配对差值

下表所有差值均为相对同种子、同顺序 100% 的变化。准确率、一致率和两次都答对的比例以百分点计。NLL 越低越好。平均准确率为每题两个顺序等权平均。一致率衡量换序后是否仍选同一答案。汇总行展示种子均值 ± 样本标准差。

| Seed | V | Δ 原顺序 Original | Δ 两序均值 Mean | Δ 一致率 Consistency | Δ 两次都对 Both correct | Δ 平均 NLL |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0% | -0.50 | -0.25 | -2.30 | -1.40 | +0.000730 |
| 43 | 0% | 0.00 | +0.50 | 0.00 | +0.50 | +0.002034 |
| 44 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | -0.001687 |
| 42 | 10% | -0.70 | -0.30 | -3.00 | -1.80 | +0.000686 |
| 43 | 10% | +0.20 | +0.70 | +0.20 | +0.80 | +0.001822 |
| 44 | 10% | 0.00 | 0.00 | 0.00 | 0.00 | -0.001309 |
| 42/43/44 | 0% | -0.17 ± 0.29 | +0.08 ± 0.38 | -0.77 ± 1.33 | -0.30 ± 0.98 | +0.000359 ± 0.001888 |
| 42/43/44 | 10% | -0.17 ± 0.47 | +0.13 ± 0.51 | -0.93 ± 1.79 | -0.33 ± 1.33 | +0.000400 ± 0.001585 |

三种子两序平均准确率差的配对 95% 区间在 0% 下为 [−0.45, +0.63]，10% 下为 [−0.38, +0.67] 个百分点。原顺序的区间分别为 [−0.93, +0.63] 和 [−0.90, +0.57]，仍包含超过 0.5 个百分点的损失。10,000 次 bootstrap 按题重采样，跨条件和种子共用题号，仅描述固定检查点下的样本不确定性。三种子间的波动见表中标准差。

### E-C 如何继续

遵循[原方案](../../continual_v4_ebc_20261218/PROTOCOL.md)，使用 seed 43、44 × O1、O2 × 100%、0%、10%，评估 MNLI、QQP。先分种子、顺序检查 MNLI 能否提高至少 1 个百分点、QQP 是否下降超过 0.5 个百分点及其 NLL 是否恶化。建议同时记录类别预测频率，检查偏好变化。保留全部种子，独立报告 WinoGrande 的限制，暂不把干预推广到训练。

### 数据完整性

12 组在远端执行完毕。脚本末尾的文件路径写法错误导致哈希校验中断，原始状态保留为 failed。修正路径后，独立验证每份预测与生成时的 SHA-256 一致。两种子原顺序完整模型均精确复现 D 的 logits，干预恢复后两种顺序首批输出误差均为零。本地校验 16 份新文件和 21 份参考文件，重新计算 18,000 条预测的指标。没有重复运行 GPU 评估。

<a id="en"></a>

## English

**Proceed with E-C as an exploratory MNLI and QQP evaluation only. It has not started.** Neither new seed triggered the original-order rule or reproduced the joint decline in consistency and the proportion correct twice. The original seed-42 flag at 10% remains. Strong position preferences limit what WinoGrande can establish about task preservation.

### Design and results

We evaluated frozen O2 stage-five Stacked 32 checkpoints without orthogonalization. Only the new QQP V updates across 16 layers were scaled. Seeds 43 and 44 each covered both option orders and 100%, 0% and 10% retention. We reused the six sets of seed-42 predictions on the same 1,000 questions. Labels were inverted for the swapped order and predictions mapped back to answer identity. No training, checkpoint edits or confirmation-set evaluation took place.

- **Seed 43** showed mean accuracy gains of 0.50 and 0.70 points, but first-option selection rose from 63.75% to 73.55% and 72.55%, and mean NLL increased slightly. Accuracy alone is insufficient evidence of improved reasoning.
- **Seed 44** changed no predicted labels under either intervention. Full chose the second position in 1,997 of 2,000 presentations. Only 0.1% of answers were consistent across orders and none were correct twice. This baseline has little sensitivity to further loss.
- In the [historical D outputs](seed44_history.csv), seed 44 chose option two on 273, 565, 999 and 999 original-order items after WinoGrande, SST-2, SIQA and QQP respectively. The extreme preference predates QQP. Compare both permutations immediately before and after SIQA, then test removal of the new SIQA adapter to investigate causality.

### Paired differences

Each row compares with 100% within the same seed and order. Rates are in percentage points. Mean accuracy and NLL weight both presentations equally. Consistency measures selection of the same answer content. Lower NLL is better. Summary rows show the seed mean ± sample standard deviation.

| Seed | V | Δ 原顺序 Original | Δ 两序均值 Mean | Δ 一致率 Consistency | Δ 两次都对 Both correct | Δ 平均 NLL |
|---|---:|---:|---:|---:|---:|---:|
| 42 | 0% | -0.50 | -0.25 | -2.30 | -1.40 | +0.000730 |
| 43 | 0% | 0.00 | +0.50 | 0.00 | +0.50 | +0.002034 |
| 44 | 0% | 0.00 | 0.00 | 0.00 | 0.00 | -0.001687 |
| 42 | 10% | -0.70 | -0.30 | -3.00 | -1.80 | +0.000686 |
| 43 | 10% | +0.20 | +0.70 | +0.20 | +0.80 | +0.001822 |
| 44 | 10% | 0.00 | 0.00 | 0.00 | 0.00 | -0.001309 |
| 42/43/44 | 0% | -0.17 ± 0.29 | +0.08 ± 0.38 | -0.77 ± 1.33 | -0.30 ± 0.98 | +0.000359 ± 0.001888 |
| 42/43/44 | 10% | -0.17 ± 0.47 | +0.13 ± 0.51 | -0.93 ± 1.79 | -0.33 ± 1.33 | +0.000400 ± 0.001585 |

The 95% paired intervals for three-seed mean accuracy changes were [−0.45, +0.63] and [−0.38, +0.67] points for 0% and 10%. Original-order intervals were [−0.93, +0.63] and [−0.90, +0.57], so losses larger than the 0.5-point tolerance remain plausible. The 10,000 paired bootstrap draws used the same question indices across all conditions and seeds. They measure question uncertainty at fixed checkpoints.

### E-C scope and integrity

Use the [original design](../../continual_v4_ebc_20261218/PROTOCOL.md) for seeds 43 and 44, both task orders and three V levels. Check MNLI gains against 1 point, QQP costs against 0.5 points and QQP NLL by seed and order. Also inspect class frequencies. Retain all seeds and keep the WinoGrande limitation separate.

All 12 outputs were saved before a path error interrupted the final checksum pass. The original failed status is preserved. An independent check verified all 12 files against their recorded hashes after the path fix. Historical logits matched exactly and first-batch restoration errors were zero. The local audit verified 16 new and 21 prior files and recomputed metrics for 18,000 predictions. No GPU rerun was necessary.

## 数据与复核 / Files

2026-12-18 02:11:41–02:13:11 AEDT · RTX 4090 · 4.97 GiB peak allocated

[逐组 / Per order](per_order.csv) · [绝对值 / Levels](levels.csv) · [配对差 / Deltas](deltas.csv) · [汇总 / Summary](summary.csv) · [区间 / Intervals](intervals.csv) · [预测 / Predictions](predictions.csv) · [复算 / Audit](audit.json) · [校验 / Verification](../../../outputs/continual_v4_wino_seeds_20261218/verification.json) · [日志 / Log](../../../outputs/continual_v4_wino_seeds_20261218.log) · [原始状态 / Original status](../../../outputs/continual_v4_wino_seeds_20261218/end.json) · [复算脚本 / Recompute](../audit_wino.py)
