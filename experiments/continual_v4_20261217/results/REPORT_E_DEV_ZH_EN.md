# 实验 E 第一阶段 · V 投影为什么未过筛选？ | Why the V intervention missed the screen

[中文](#zh) · [English](#en) · [筛选协议 / Protocol](../PROTOCOL.md) · [运行记录 / Run](../DEV_RUN.md) · [D1–D2](../../continual_v3_20261217/results/REPORT_D_ZH_EN.md)

<a id="zh"></a>

## 中文报告

**暂缓独立确认和 E0–E4 正式训练，优先检查减弱新增 V 更新本身能解释多少收益。** 单个训练种子 42 上，局部干预确实恢复了部分 MNLI 表现，但旧任务 A 行空间在预设的主指标上没有优于同幅度随机投影。保留这次负结果，维持原门槛。

### 1. 具体卡在哪一条？

在无正交 Stacked 32 学完 QQP 后，以全部适配器启用的模型（full）为基准。每次只改变新增 QQP 模块在 16 层的 q_proj 或 v_proj。old 把新增 A 往旧 MNLI 的 A 行空间投影，100% 表示只保留投影分量，仍有输出。scale 直接缩小更新。random 使用三个同秩随机方向，报告各自评分的均值。后两者逐层逐档匹配 old 在 64 条固定 MNLI 训练样本上的输出 RMS。

O1 在第 2 阶段加入 QQP，O2 在第 5 阶段加入。协议仅允许用 O1 选位置和强度，并要求在 O2 原样通过。每个顺序的 41 个条件包括 full 与 2 个位置 × 4 档强度 × 5 种处理。实际候选是每个顺序 8 个 old 设置。

- **准确率门槛。** MNLI 须比 full 至少恢复 1 个百分点（pp），QQP 最多下降 0.5 pp。Q 各档最多恢复 0.6 pp。V 仅 100% 通过这两项。
- **方向门槛。** 同位置、同档强度下，old 的 MNLI 真类负对数似然（NLL，越低越好）须同时低于 scale 与随机均值，还须优于 QQP 成本上限内各自的最佳档及 full。在 V 100%，old 比 scale 低 0.002569 / 0.001003，却比随机均值高 0.000536 / 0.000503（O1 / O2）。预算内最佳随机档也恰为 100%，所以同一对比触发了两条失败记录。
- **正式判定。** O1 为 0/8，未选出候选。筛选文件中 selection 和 transfer 均为空。O2 同样为 0/8，仅作描述，未发生正式迁移验证。汇总时曾出现同名脚本错误，已恢复并通过独立复算，与筛选失败无关。

### 2. 减弱 V 更新的效果

下表为 100% 档，每任务 1,000 条开发样本，准确率单位为 %。此前 MNLI 在加入 QQP 前为 80.9% / 80.2%，干预只恢复了部分损失。随机对照按方向分别评分后平均，不对 logits 做集成。

| 顺序 | 方法 | MNLI 准确率 | QQP 准确率 | MNLI NLL | QQP NLL |
|---|---|---:|---:|---:|---:|
| O1 | full | 77.60 | 85.50 | 0.674283 | 0.432206 |
| O1 | scale | 78.70 | 85.70 | 0.643361 | 0.400406 |
| O1 | **old** | **78.90** | **85.90** | 0.640792 | 0.398864 |
| O1 | random × 3 | 78.77 | 85.87 | **0.640256** | **0.398664** |
| O2 | full | 77.50 | 86.50 | 0.642547 | **0.366902** |
| O2 | scale | 79.00 | 86.80 | 0.622115 | 0.368748 |
| O2 | **old** | **79.00** | **86.80** | 0.621112 | 0.369356 |
| O2 | random × 3 | 78.93 | 86.80 | **0.620608** | 0.369486 |

O1 中 old 相对 full 将 23 条 MNLI 从错改对，也让 10 条由对变错，净增 13 条。O2 则是 21 条改对、6 条改错，净增 15 条。QQP 分别净增 4、3 条。O2 的 QQP NLL 同时上升了 0.002454，因此不宜仅凭准确率断言新任务完全无损。

**强度曲线**　下表的准确率变化相对 full，单位 pp。随机差为同档随机均值 NLL 减 old NLL，正数有利于 old。

| V 强度 | O1 MNLI | O1 QQP | O1 随机差 | O2 MNLI | O2 QQP | O2 随机差 |
|---|---:|---:|---:|---:|---:|---:|
| 25% | +0.3 | +0.1 | +0.000218 | +0.2 | +0.2 | +0.000196 |
| 50% | +0.7 | +0.1 | +0.000420 | +0.8 | +0.3 | +0.000354 |
| 75% | +0.9 | −0.1 | +0.000618 | +0.8 | +0.4 | +0.000487 |
| 100% | **+1.3** | **+0.4** | **−0.000536** | **+1.5** | **+0.3** | **−0.000503** |

![V 投影的准确率恢复与随机对照差值，绿色区域为单项达标范围](v_dose.svg)

25%–75% 时，old 在同档随机对照上略有优势，但恢复不足 1 pp，且不及预算内更强的对照。到 100% 时，准确率过线，随机差却变号。直接把阈值改为 0.9 pp 仍无法使 75% 通过预算内的最佳对照。

### 3. 准确率与 NLL 为什么给出不同排序？

- **预测类别几乎一致。** 在 V 100%，old 分别与三个随机方向比较，每千条 MNLI 中只有 5–6 条（O1）和 2–4 条（O2）预测类别不同。old 比随机均值的准确率只高 0.13 / 0.07 pp。NLL 还考虑模型分给真实类别的概率，即使预测类别相同，损失也可以变化。
- **概率差决定了排名。** 将每个方向的 NLL 差按两模型预测是否一致拆开，再对方向取平均。O1 的同预测部分贡献约 −0.000638，不同预测部分约 +0.000102，合计 −0.000536。O2 分别约 −0.000493 和 −0.000010。O1 的三个方向、O2 的两个方向在 MNLI NLL 上胜过 old。
- **方向差很小。** 固定该训练种子和三个方向，对开发样本做 10,000 次配对 bootstrap。随机差的描述性 95% 区间在 O1 为 [−0.001673, +0.000613]，O2 为 [−0.001524, +0.000501]。两者都跨零。规则要求观测均值严格胜出，因此未通过。数据也不足以断言随机方向稳定更优或两者等效。区间未覆盖训练种子、方向抽样和事后选择的不确定性。
- **幅度解释值得优先验证。** V 100% 在校准集的逐层输出 RMS 相对原 QQP 的 V 更新，中位数仅为 10.5% / 10.8%。等幅缩放本身就恢复 1.1 / 1.5 pp。不同方向带来的额外收益很小。D1 原评估集的[逐种子配对表](../../continual_v3_20261217/results/summary/paired_controls.csv)也显示，在相同任务对和 V 单独干预下，三个种子、两个顺序的六个比较均未胜过当时的单一匹配随机方向。两轮样本与方向数不同，不能合并作独立重复。

### 4. 建议的下一步

先做一个小型的**幅度对照实验**，将“V 位置是否重要”和“旧方向是否特殊”分开。此为后续建议，尚未运行。

1. 继续使用现有开发集与冻结检查点。只处理新 QQP 模块的 V 更新，比较原始幅度、固定保留 50%、25%、10% 和 0%。0% 只关闭新 V，保留其余模块和分类头。10% 是对本轮校准中位数的近似，和已有逐层 scale 分开报告。
2. 对比已有的 old、scale、三个随机方向和 full。在两个顺序画出 MNLI 恢复、QQP 成本与二者 NLL 的关系。保留 Q 作为位置参照。先用 seed 42，不读取确认集。若 0% 与 10% 都有效，再用相同强度在控制任务对测试过度抑制的风险。
3. 若简单缩放已复现收益，优先研究何时、何处降低模块响应。若存在超出幅度对照的方向优势，另行预注册激活基与随机基的同位置比较。若 QQP 概率损失明显恶化，先检查置信度和分类边界。新假设单独登记，不改写本轮结论。原确认集和种子 43、44 尚未用于本轮确认。

---

<a id="en"></a>

## English report

**Decision.** Defer confirmation and formal E0–E4 training. First measure how much of the gain can be reproduced by attenuating the new V update alone. On training seed 42, the intervention restored part of the MNLI performance, but the old task’s A row space failed to outperform RMS-matched random projections on the prespecified primary metric. Keep the original decision rule.

### 1. Which check failed?

The reference is unregularised Stacked 32 with all adapters active after QQP training (full). Each intervention modifies only the new QQP adapter at either q_proj or v_proj across 16 layers. The old condition interpolates the new A matrix towards its projection onto the MNLI A row space. At 100% the projected component remains active. Scale attenuates the update directly. Random averages separately scored results for three equal-rank random directions. Both controls match the output RMS of old for each layer and dose on 64 fixed MNLI training examples.

QQP entered at stage 2 in O1 and stage 5 in O2. Only O1 could select a site and dose. The same setting then had to pass in O2. Each order covered full plus 2 sites × 4 doses × 5 modes, giving 41 conditions including eight old-direction candidates.

- **Accuracy requirements.** Recover at least 1 percentage point (pp) on MNLI relative to full while losing at most 0.5 pp on QQP. The best Q recovery was 0.6 pp. Only the 100% V intervention met both thresholds.
- **Direction requirements.** Old must yield lower MNLI true-label negative log-likelihood (NLL) than scale and the random mean at the same site and dose. It must also beat the best dose of each control within the QQP budget, including full as a reference. At 100% V, NLL was 0.002569 / 0.001003 lower than scale but 0.000536 / 0.000503 higher than the random mean (O1 / O2). The strongest eligible random dose was also 100%, so the same comparison failed two checks.
- **Decision.** Zero of eight candidates passed in O1. The selection and transfer fields are both null. O2 also had zero of eight passes. O2 is descriptive because O1 supplied no candidate for a formal transfer test. The earlier reporting import error was recovered and the screen was independently verified.

### 2. Effect of attenuating V

The following table uses the 100% setting on 1,000 development examples per task. MNLI accuracy before QQP was 80.9% / 80.2%, so recovery was partial. Each random direction was scored individually before averaging.

| Order | Method | MNLI % | QQP % | MNLI NLL | QQP NLL |
|---|---|---:|---:|---:|---:|
| O1 | full | 77.60 | 85.50 | 0.674283 | 0.432206 |
| O1 | scale | 78.70 | 85.70 | 0.643361 | 0.400406 |
| O1 | **old** | **78.90** | **85.90** | 0.640792 | 0.398864 |
| O1 | random × 3 | 78.77 | 85.87 | **0.640256** | **0.398664** |
| O2 | full | 77.50 | 86.50 | 0.642547 | **0.366902** |
| O2 | scale | 79.00 | 86.80 | 0.622115 | 0.368748 |
| O2 | **old** | **79.00** | **86.80** | 0.621112 | 0.369356 |
| O2 | random × 3 | 78.93 | 86.80 | **0.620608** | 0.369486 |

Relative to full in O1, old corrected 23 MNLI predictions and broke 10, for a net gain of 13. In O2 it corrected 21 and broke six, for a net gain of 15. QQP gained four and three correct predictions respectively. In O2, QQP NLL also increased by 0.002454. An accuracy gain alone cannot establish preservation of new-task performance.

**Dose response.** Accuracy changes use full as the reference and are expressed in pp. The gap equals matched random mean NLL minus old NLL for MNLI at the same dose. Positive values favour old.

| V dose | O1 MNLI | O1 QQP | O1 gap | O2 MNLI | O2 QQP | O2 gap |
|---|---:|---:|---:|---:|---:|---:|
| 25% | +0.3 | +0.1 | +0.000218 | +0.2 | +0.2 | +0.000196 |
| 50% | +0.7 | +0.1 | +0.000420 | +0.8 | +0.3 | +0.000354 |
| 75% | +0.9 | −0.1 | +0.000618 | +0.8 | +0.4 | +0.000487 |
| 100% | **+1.3** | **+0.4** | **−0.000536** | **+1.5** | **+0.3** | **−0.000503** |

![V intervention dose response and random comparison. Shading marks the target for each check.](v_dose.svg)

At 25–75%, old slightly outperformed the corresponding random mean but recovered less than 1 pp and lost to stronger controls within budget. At 100% the accuracy threshold was met and the direction gap reversed. Even a 0.9 pp recovery threshold would leave the 75% intervention behind the strongest eligible controls.

### 3. Why accuracy and NLL ranked the methods differently

- **Nearly identical predicted classes.** At 100% V, old differed from individual random directions on just 5–6 of 1,000 MNLI predictions in O1 and 2–4 in O2. Its accuracy advantage over their mean was 0.13 / 0.07 pp. NLL also measures probability assigned to the true class when the predicted class stays the same.
- **Probability shifts determined the ranking.** Decomposing the mean paired NLL gap by agreement of the predicted classes gives approximately −0.000638 from agreements and +0.000102 from disagreements in O1, summing to −0.000536. The O2 contributions were approximately −0.000493 and −0.000010. Three of three random directions in O1 and two of three in O2 beat old on MNLI NLL.
- **The direction gap is small.** In 10,000 paired bootstrap resamples of the examples at fixed seed and directions, descriptive 95% intervals for the gap were [−0.001673, +0.000613] in O1 and [−0.001524, +0.000501] in O2. Both include zero. The prespecified rule required an observed win. These data do not establish random superiority or equivalence. The intervals exclude uncertainty from training seeds, direction selection and post-selection.
- **Magnitude merits a direct test.** At 100% V the median layer-wise output RMS on calibration inputs was only 10.5% / 10.8% of the unmodified QQP V update. Matched scaling alone recovered 1.1 / 1.5 pp. The [D1 paired observations](../../continual_v3_20261217/results/summary/paired_controls.csv) also showed that old failed to beat the single matched random direction on the same task pair and V site in all six seed-by-order comparisons. The evaluation examples and direction counts differ across rounds. Do not pool them as independent replications.

### 4. Proposed follow-up

Separate the value of the V site from the value of the old direction with a small magnitude control. This follow-up has not run.

1. On the same development data and frozen checkpoints, retain 100%, 50%, 25%, 10% or 0% of the new QQP V update. Zero disables only the new V contribution. Ten percent approximates the observed RMS median and should be reported separately from layer-wise matching.
2. Compare with existing old, scale, random and full conditions. Plot MNLI recovery, QQP cost and both NLLs in each order. Keep Q as the site reference. Use seed 42 first, leaving confirmation untouched. If both 0% and 10% work, test the same factors on control task pairs for excessive suppression.
3. If scaling reproduces the gains, prioritise where and when to attenuate module responses. If a directional advantage survives, preregister same-site comparisons of activation and random bases. Inspect confidence and decision boundaries if QQP NLL deteriorates. Register the follow-up separately. Seeds 43 and 44 have not been used for confirmation here.

## 数据与复核 / Files and verification

[O1](../../../outputs/continual_v4_20261217/dev/O1.csv) · [O2](../../../outputs/continual_v4_20261217/dev/O2.csv) · [Screen](../../../outputs/continual_v4_20261217/dev/screen.json) · [Gates](gates.csv) · [V 100%](v100.csv) · [Disagreements](disagreements.csv) · [Paired intervals](paired_intervals.csv) · [Audit](audit.json) · [SHA-256](remote.sha256)

本地核对了全部 101 份文件及 82 个条件的逐样本预测。164,000 次预测包含跨条件重复，每任务只有 1,000 条开发样本。复算需在项目根目录运行下列命令，Python 需安装 NumPy。

All 101 files matched their remote hashes. The 164,000 predictions across 82 conditions reuse 1,000 examples per task. To reproduce the checks and figure, run from the project root with NumPy installed.

```bash
python3 -B experiments/continual_v4_20261217/results/analyze_dev.py
python3 -B experiments/continual_v4_20261217/results/plot_dev.py
```
