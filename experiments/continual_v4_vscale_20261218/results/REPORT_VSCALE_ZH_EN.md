# 实验 E 补充 · 新增 V 更新的幅度 | Attenuating the new V update

[中文](#zh) · [English](#en) · [实验设计 / Design](../PROTOCOL.md) · [上一轮 / Previous screen](../../continual_v4_20261217/results/REPORT_E_DEV_ZH_EN.md)

<a id="zh"></a>

## 中文报告

**建议把关闭新增 V 更新作为下一轮主要对照，保留 10% 作为敏感性检查。** 在 seed 42 开发集上，两种顺序都能通过简单缩放恢复 MNLI 准确率。关闭新增 V 更新时，MNLI 真类负对数似然（NLL）最低。O2 的 QQP NLL 略有上升，其他旧任务尚未检查，暂不把关闭 V 设为默认，更不据此删除权重。

### 1. 八个新增条件

使用无正交 Stacked 32。每层只把新增 QQP 适配器在 v_proj 的输出乘以 γ。0% 时保留基座 V、旧任务 V、其他 QQP 更新和分类头。100% 指未经干预的 full，两个顺序均先重放并逐样本验收。上轮的“100% 投影”保留了旧 A 行空间内的分量，与本轮 100% 保留或 0% 关闭都不同。

O1 在第 2 阶段加入 QQP，O2 在第 5 阶段加入。每个顺序新增四档，使用同一批 MNLI、QQP 开发样本，每任务 1,000 条。准确率单位为 %，NLL 越低越好。

| 顺序 | V 保留比例 | MNLI 准确率 | MNLI NLL | QQP 准确率 | QQP NLL |
|---|---:|---:|---:|---:|---:|
| O1 | 100% | 77.60 | 0.674283 | 85.50 | 0.432206 |
| O1 | 50% | 78.40 | 0.655708 | 85.60 | 0.411602 |
| O1 | 25% | 78.60 | 0.647333 | 85.60 | 0.403859 |
| O1 | 10% | 78.90 | 0.642545 | 85.90 | 0.400108 |
| O1 | **0%** | **79.10** | **0.639444** | **85.90** | **0.397993** |
| O2 | 100% | 77.50 | 0.642547 | 86.50 | 0.366902 |
| O2 | 50% | 78.40 | 0.629963 | 86.80 | 0.366901 |
| O2 | 25% | 78.50 | 0.624577 | 86.90 | 0.368240 |
| O2 | **10%** | **79.10** | 0.621563 | 86.70 | 0.369413 |
| O2 | **0%** | 78.90 | **0.619636** | **86.90** | 0.370326 |

![V 更新幅度与两任务的准确率、损失变化](dose.svg)

图中为相对 full 的准确率增量和 NLL 降幅，纵轴越高越好。横轴按测试条件等距排列。

### 2. 干扰发生在哪里？

- **旧任务恢复。** 保留比例逐档降低时，两个顺序的 MNLI NLL 均逐档下降。0% 相对 full 的准确率分别提高 1.5 / 1.4 个百分点（pp），对应 O1 改对 26 条、改错 11 条，O2 改对 22 条、改错 8 条。加入 QQP 前 MNLI 为 80.9% / 80.2%，因此仍有 1.8 / 1.3 pp 未恢复。25%、10%、0% 在两个顺序中均满足原先的两项准确率要求，50% 恢复不足 1 pp。本轮只考察幅度，未重新开启方向筛选。
- **分类边界。** 0% 相对 full 改变了 40 / 34 条 MNLI 的预测类别。其中原模型最高与次高 logit 差值中位数为 0.250 / 0.252，全样本为 3.059 / 2.381。预测翻转集中在原先更难区分的样本。预测类别保持不变的样本也贡献了约 68% / 69% 的总 NLL 降幅。
- **QQP 的取舍。** 0% 在两个顺序都净增 4 条正确预测。O1 的 QQP NLL 降低 0.034213，O2 却增加 0.003424。O2 中未翻转样本对全体平均 NLL 的贡献为 +0.005910，翻转样本贡献 −0.002486。类别判断改善与真类概率变差可以同时发生。这个差异还不能归因于任务位置，因为历史也发生了变化。
- **0% 和 10% 的差别。** MNLI 两者只在 3 / 4 条样本上给出不同类别。O1 的 0% 多答对两条，O2 的 10% 多答对两条。QQP 在 O1 的类别完全一致，O2 有四条不同。优先选 0% 作对照，依据是两个顺序的 MNLI NLL 都最低且不需要逐层校准。单看准确率无法选出稳定赢家。

### 3. 与旧方向和随机方向比较

下表比较 NLL。old 为旧 A 方向，scale 逐层匹配其输出 RMS，random 为三个匹配随机方向分别计分后的均值。三者均取上轮 V 完整投影条件。固定 10% 不依赖旧任务校准数据。

| 方法 | O1 MNLI | O2 MNLI | O1 QQP | O2 QQP |
|---|---:|---:|---:|---:|
| 0% | 0.639444 | 0.619636 | 0.397993 | 0.370326 |
| 10% | 0.642545 | 0.621563 | 0.400108 | 0.369413 |
| E · old | 0.640792 | 0.621112 | 0.398864 | 0.369356 |
| E · scale | 0.643361 | 0.622115 | 0.400406 | 0.368748 |
| E · random × 3 | 0.640256 | 0.620608 | 0.398664 | 0.369486 |

0% 的 MNLI NLL 比 old 低 0.001348 / 0.001475，比随机均值低 0.000812 / 0.000972。固定 10% 的 MNLI NLL 则略高于 old。结果支持“减弱这组 V 更新足以复现主要准确率收益”。尚不能证明旧方向毫无作用、所有任务都应关掉 V，或训练时从不安装 V 也会得到相同结果。

**不确定性。** 固定模型和方向，以同一任务的样本为单位做 10,000 次配对 bootstrap。0% 相对 full 的 MNLI 准确率增益 95% 描述区间为 [0.3, 2.7] / [0.4, 2.5] pp，QQP 为 [−0.7, 1.5] / [−0.6, 1.4] pp。O2 的 QQP NLL 差区间为 [−0.009352, +0.016130]。区间不反映训练种子与多次选参带来的变动，无法保证 QQP 下降不超过 0.5 pp。

### 4. 下一步建议，尚未启动

1. **先检查同一检查点的其他旧任务。** 固定 O2、seed 42、QQP 加入后，比较 full、0%、10% 对 SST-2、SIQA、WinoGrande 的影响，共 9 个任务与幅度组合。用原有评估数据做探索。D1 历史数据中，三者在加入 QQP 后分别变化 −1.26、+0.80、+0.10 pp。这组对照能检查保护 MNLI 时是否破坏原本的正迁移。另加一个只关闭新 Q 的条件可进一步区分位置效应。
2. **再验证种子稳定性。** 若未发现明显附带损害，固定主对照为 0%，10% 仅作敏感性比较。沿用同一开发集，seed 43、44 × O1、O2 × 两档，共 8 项干预，另重放四个 full。按种子分报两任务准确率和 NLL，检查 QQP 的损失方向。若其他任务受损，转向按任务或层控制幅度。
3. **最后再决定训练。** 独立确认集保留至新假设和成本阈值冻结。只有跨任务、跨种子稳定后，再比较训练期移除 V、训练后关闭 V 和完整 LoRA。原 E0–E4 方向正则仍暂缓。

---

<a id="en"></a>

## English report

**Use zero retention of the new V update as the primary follow-up control and 10% as a sensitivity check.** On the seed-42 development set, scalar attenuation recovered MNLI accuracy in both orders. Zero retention gave the lowest MNLI true-label negative log-likelihood (NLL). QQP NLL rose slightly in O2 and the remaining old tasks have yet to be checked. Keep the original weights and defaults.

### 1. Eight new conditions

In unregularised Stacked 32 we multiplied only the new QQP adapter's v_proj contribution by γ at each layer. At 0%, the base V, earlier adapters, other QQP projections and classification heads remain intact. We replayed the unmodified 100% reference in both orders and verified each example. The previous 100% projection retained the component in the old A row space. It differs from both full and zero retention here.

QQP was second in O1 and fifth in O2. Each order added four conditions using the same 1,000 development examples per task. Higher accuracy and lower NLL are better.

| Order | V retained | MNLI % | MNLI NLL | QQP % | QQP NLL |
|---|---:|---:|---:|---:|---:|
| O1 | 100% | 77.60 | 0.674283 | 85.50 | 0.432206 |
| O1 | 50% | 78.40 | 0.655708 | 85.60 | 0.411602 |
| O1 | 25% | 78.60 | 0.647333 | 85.60 | 0.403859 |
| O1 | 10% | 78.90 | 0.642545 | 85.90 | 0.400108 |
| O1 | **0%** | **79.10** | **0.639444** | **85.90** | **0.397993** |
| O2 | 100% | 77.50 | 0.642547 | 86.50 | 0.366902 |
| O2 | 50% | 78.40 | 0.629963 | 86.80 | 0.366901 |
| O2 | 25% | 78.50 | 0.624577 | 86.90 | 0.368240 |
| O2 | **10%** | **79.10** | 0.621563 | 86.70 | 0.369413 |
| O2 | **0%** | 78.90 | **0.619636** | **86.90** | 0.370326 |

![Accuracy gain and loss reduction relative to full across V retention settings](dose.svg)

The figure shows gains in accuracy and reductions in NLL relative to full. Higher is better throughout. The horizontal axis spaces tested conditions equally.

### 2. Where did interference change?

- **Retention.** MNLI NLL fell monotonically as the retained fraction decreased in each order. At zero retention MNLI gained 1.5 / 1.4 percentage points (pp) relative to full. In O1, 26 examples became correct and 11 became incorrect. The corresponding counts were 22 and eight in O2. Pre-QQP accuracy was 80.9% / 80.2%, leaving a 1.8 / 1.3 pp gap. Retaining 25%, 10% or 0% met both earlier accuracy requirements in both orders. Retaining 50% recovered less than 1 pp. The original direction screen remains closed.
- **Decision boundaries.** Zero retention changed 40 / 34 MNLI predictions. Their median top-two logit margin under full was 0.250 / 0.252, compared with 3.059 / 2.381 overall. Flips concentrated on closer decisions. Examples with unchanged predicted classes still accounted for approximately 68% / 69% of the total NLL decrease.
- **QQP trade-off.** Zero retention gained four correct predictions in each order. QQP NLL fell by 0.034213 in O1 and rose by 0.003424 in O2. In O2, unchanged predictions contributed +0.005910 to the overall NLL change and flips contributed −0.002486. More correct classifications can coincide with worse true-label probabilities. Task position and preceding history changed together.
- **Zero versus 10%.** MNLI predictions differed on only three / four examples. Zero got two more correct in O1 and 10% got two more correct in O2. QQP predictions were identical in O1 and differed on four examples in O2. Zero is the simpler primary control because it gave the lowest MNLI NLL in both orders and needs no layer-wise calibration. Accuracy alone does not identify a consistent winner.

### 3. Comparison with original and random directions

NLL values below use the previous full-dose V projection for old (MNLI A row space), scale (layer-wise RMS matching) and random (mean scores over three matched random directions). Fixed 10% retention requires no old-task calibration.

| Condition | O1 MNLI | O2 MNLI | O1 QQP | O2 QQP |
|---|---:|---:|---:|---:|
| 0% | 0.639444 | 0.619636 | 0.397993 | 0.370326 |
| 10% | 0.642545 | 0.621563 | 0.400108 | 0.369413 |
| E · old | 0.640792 | 0.621112 | 0.398864 | 0.369356 |
| E · scale | 0.643361 | 0.622115 | 0.400406 | 0.368748 |
| E · random × 3 | 0.640256 | 0.620608 | 0.398664 | 0.369486 |

Zero retention reduced MNLI NLL by 0.001348 / 0.001475 relative to old and by 0.000812 / 0.000972 relative to the random mean. Fixed 10% gave slightly higher MNLI NLL than old. Attenuation alone reproduced the main accuracy gains here. Direction may still matter elsewhere. Generalising to every task or removing V during training requires separate tests.

**Uncertainty.** With the models and directions fixed, 10,000 paired example bootstraps yielded descriptive 95% intervals for zero versus full accuracy gains of [0.3, 2.7] / [0.4, 2.5] pp on MNLI and [−0.7, 1.5] / [−0.6, 1.4] pp on QQP. The O2 QQP NLL difference interval was [−0.009352, +0.016130]. These intervals omit training-seed variability and repeated selection. They cannot guarantee a QQP cost below 0.5 pp.

### 4. Proposed next steps, not started

1. On the same O2 seed-42 post-QQP checkpoint, evaluate full, 0% and 10% on SST-2, SIQA and WinoGrande, giving nine exploratory task-by-setting combinations. In D1, adding QQP changed their accuracy by −1.26, +0.80 and +0.10 pp respectively. This checks for loss of positive transfer. A Q-only shutdown control can further isolate the effect of location.
2. If collateral costs are acceptable, fix 0% as primary and 10% as a sensitivity check. Run both on the current development set for seeds 43 and 44 in both orders, giving eight interventions plus four full replays. Report per-seed accuracy and NLL. If other tasks suffer, investigate task- or layer-dependent attenuation.
3. Keep confirmation untouched until the new hypothesis and cost thresholds are fixed. Only after consistent cross-task and cross-seed results compare training without V, disabling V after training and full LoRA. Defer E0–E4 direction regularisation.

## 复核与数据 / Verification and data

悉尼时间 2026-12-18 01:46:30–01:48:48，RTX 4090，峰值分配 5.29 GiB。两个顺序、两个任务的 full 重放最大 logit 误差均为 0。已核对 12 个文件的 SHA-256，复算 8 项共 16,000 次预测，复用同一批样本。未更新权重，未使用确认集。

The run took 138 seconds on one RTX 4090 with 5.29 GiB peak allocation. Both tasks replayed exactly in both orders. Local checks covered 12 file hashes and 16,000 predictions including repeated examples. There were no weight updates or confirmation-set evaluations.

[Protocol](../PROTOCOL.md) · [Prior D1 controls](../../continual_v3_20261217/results/summary/behavior.csv) · [Metrics](../../../outputs/continual_v4_vscale_20261218/metrics.csv) · [Log](../../../outputs/continual_v4_vscale_20261218.log) · [Status](../../../outputs/continual_v4_vscale_20261218/end.json) · [Hashes](remote.sha256) · [Comparison](comparison.csv) · [Paired intervals](paired.csv)

```bash
python3 -B experiments/continual_v4_vscale_20261218/analyze.py
python3 -B experiments/continual_v4_vscale_20261218/plot.py
```
