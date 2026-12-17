# V3 · D1–D2 · Stacked LoRA 的任务干扰与语言建模表现 | Task interference and language modelling in Stacked LoRA

[中文](#zh) · [English](#en) · [V1](../../continual_v1_20261215/reports/REPORT_V1_ZH_EN.md) · [A–C](../../continual_v2_20261216/results/REPORT_ABC_ZH_EN.md)

<a id="zh"></a>

## 中文报告

**实验 D1、D2 · 2026 年 12 月 17 日 · 946/946 项评估完成**

**D1 没有通过预设筛选。** 学完 QQP 后，若每层只保留新适配器在旧任务 A 行空间内的更新，MNLI 准确率相对完整模型回升 3.53 和 2.83 个百分点，但 QQP 分别下降 10.63 和 12.43 个百分点。简单缩放和随机投影也能恢复大部分旧任务表现。现有结果无法把恢复归因于旧任务方向的特殊保护作用。

**D2 在换序后复现了相同的困惑度排序。** Single 192 的最终困惑度比 Stacked 32 高 18.81% 和 21.62%。Single 32 的困惑度最低。结合 [A–C 的分类结果](../../continual_v2_20261216/results/REPORT_ABC_ZH_EN.md)，Stacked 32 相对等最终容量的 Single 192 遗忘更少、语言建模损失更低，但换序后两者最终分类准确率只差 0.06 个百分点。

### 1. 实验问题与比较方法

基座为 `Kt672/Dolma_pretain`，沿用 [V1 冻结版本](../../continual_v1_20261215/PROTOCOL.md)。[输入记录](inputs.json)列出模型版本和数据哈希。Single 32 和 Single 192 在六个任务间共享同一套适配器。Stacked 32 每个任务新增一套秩为 32 的适配器，冻结旧适配器。

D1 检验一个具体机制。新适配器对旧任务的干扰，能否通过去掉旧任务 A 行空间之外的更新来选择性减轻？D2 检查扩大共享适配器容量后，语言建模损失是否也随任务顺序改变。两项都复用冻结检查点，仅做前向评估，没有新增训练。

- **O1**　MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER。
- **O2**　MNLI → WinoGrande → SST-2 → SIQA → QQP → FEVER。
- **主比较**　以无正交正则的 Stacked 32 为主，观察加入 QQP 前后的 MNLI。O1 比较第 1、2 阶段，O2 比较第 4、5 阶段。O1 的 ΔW 正交惩罚分支单列。该训练惩罚与本次推理时的 A 行空间投影是两种不同操作。
- **评估**　已知任务，独立分类头，默认启用所有已学适配器。FP32、math SDPA、批量 8、最大长度 256。每任务固定 1,000 条样本，SST-2 为 872 条。数据种子固定为 42。按训练种子 42、43、44 配对，先求差再报告均值 ± 样本标准差。pp 表示百分点。顺序、层和随机方向都不增加独立种子数。

对每层旧任务 LoRA 矩阵 A 的行空间取正交基 Q，令 P = QQᵀ。把新增模块的输出 u = sBₙAₙx 分解为行空间内分量 p = sBₙAₙPx 和残差 r = u − p。几何统计使用前一阶段的真实输入。干预时，每层按已改变的上游激活重新计算。旧、新任务使用相同方向和缩放系数。

### 2. D1 主结果 · 保住了多少旧任务表现，代价是什么？

下表为三种子均值。ΔNLL 是 MNLI 真类负对数似然相对学习 QQP 前的增量，越低越好。准确率以百分比表示。新任务始终使用训练好的 QQP 头。

| 干预 | O1 MNLI % | O1 ΔNLL | O1 QQP % | O2 MNLI % | O2 ΔNLL | O2 QQP % |
|---|---:|---:|---:|---:|---:|---:|
| full | 79.80 | +0.118699 | 85.57 | 78.10 | +0.072179 | 85.87 |
| off | 83.13 | 0.000000 | 73.83 | 80.63 | 0.000000 | 71.83 |
| **remove_residual** | **83.33** | **+0.001826** | **74.93** | **80.93** | **+0.001410** | **73.43** |
| remove_inside | 80.23 | +0.106139 | 85.83 | 78.33 | +0.061073 | 85.97 |
| scale | 83.07 | +0.005063 | 77.57 | 80.87 | +0.001241 | 76.30 |
| random | 83.23 | +0.000570 | 74.57 | 80.60 | +0.001021 | 72.60 |
| random_matched | 83.40 | +0.000874 | 74.73 | 80.67 | +0.001949 | 72.87 |

- **full / off** 分别启用、关闭新增适配器。**remove_residual** 只保留 p，**remove_inside** 只保留 r。只保留 r 时 QQP 仍接近完整模型，MNLI 的损失增量也保留了大部分。
- **scale** 整体缩小新增更新。**random** 使用同秩随机子空间，**random_matched** 进一步缩放随机投影。scale 和 random_matched 都在旧任务的 64 条固定训练样本上逐层、逐投影匹配 p 的输出均方根（RMS）。
- **逐样本变化**　O1、O2 的 full 平均每千条 MNLI 分别改变 110.33、121.67 个预测，其中对转错 65.33、67.67 个，错转对 32.00、42.33 个。去残差后，旧模型到干预模型的平均 KL 散度从 0.139655、0.132670 降至 0.000680、0.000704。与此同时，QQP 相对 full 的 NLL 增加 0.077890、0.153714。

### 3. 方向选择是否优于同等幅度的抑制？

表内前三列差值均为 **比较条件的 MNLI NLL 减去去残差后的 NLL**，正值有利于去残差。预设条件要求每个顺序中，针对 scale 和 random_matched 的平均差都大于零，且至少两个种子同时胜过两者。QQP 变化相对 full。

| 分支 | 对 full | 对 scale | 对 random_matched | 同时胜出 | QQP Δpp |
|---|---:|---:|---:|---:|---:|
| O1 | +0.116873 ± 0.061358 | +0.003237 ± 0.002292 | −0.000952 ± 0.000704 | 0/3 | −10.63 ± 6.23 |
| O2 | +0.070769 ± 0.045485 | −0.000169 ± 0.002550 | +0.000539 ± 0.000216 | 2/3 | −12.43 ± 4.11 |
| O1 + orth. | +0.117631 ± 0.061531 | +0.003248 ± 0.002311 | −0.000940 ± 0.000655 | 0/3 | −10.77 ± 6.43 |

**O1** 三个种子的匹配随机方向都优于旧任务方向。**O2** 有两个种子同时胜出，但种子 44 对 scale 的差值为 −0.003063，拉低了均值。两个顺序都未通过，O1 加正交惩罚也没有改变判断。

**方向敏感性**　保留原筛选结果，另将三个匹配随机方向先在每个种子内平均。此时对随机方向的差值在 O1 为 −0.000953 ± 0.000669，在 O2 为 −0.000322 ± 0.000913。O2 的均值变号，说明单个随机方向下的微小优势不稳健。三种子结果仅供判断后续投入，无法证明方法等效。

### 4. 其他任务对与局部干预

**自然干扰。** 加入 QQP 后，Single 32 的 MNLI 变化为 −8.33 / −3.10 pp（O1 / O2），Single 192 为 −11.40 / −12.63 pp，Stacked 32 为 −3.33 / −2.53 pp。作为参照，O2 第二阶段加入 WinoGrande 后，Stacked 的 MNLI 仅下降 0.10 pp，但仍有 28/1,000 个预测改变。两个顺序最后加入 FEVER 时，MNLI 分别下降 1.70 和 1.67 pp。

**全部任务对。** 每分支有 15 个旧任务与新增任务的组合，各 3 个种子。去残差相对 full 降低旧任务 NLL 的次数在 O1、O2、O1 加正交惩罚下分别为 29、34、28 次，能同时胜过两种匹配对照的仅有 5、14、5 次。新任务准确率平均变化为 −23.56、−25.04、−23.31 pp。这 45 项共享检查点，按任务对计权，不能解读为六任务最终平均准确率。

**为何整体缩放也有效？** 在 MNLI 与 QQP 的主比较中，每个顺序汇总 16 层 × 4 类投影 × 3 种子的有效 token 统计。旧 A 行空间的输入能量覆盖率中位数仅 1.61% / 1.62%。RMS(p)/RMS(u) 中位数为 0.101 / 0.097，RMS(r)/RMS(u) 为 0.978 / 0.977。只保留 p 会大幅削弱新模块。输出能量还含有交叉项 2⟨p,r⟩，RMS 比值不能直接当作能量占比。

下表只干预指定投影。降幅是相对 full 的 MNLI NLL 降低量，随机差沿用上表定义。QQP 变化相对 full。

| 投影 | O1 降幅 | O1 QQP Δpp | O1 随机差 | O2 降幅 | O2 QQP Δpp | O2 随机差 |
|---|---:|---:|---:|---:|---:|---:|
| q_proj | 0.024323 | +0.27 | −0.000728 | 0.019683 | +0.20 | −0.000845 |
| v_proj | 0.035549 | +0.23 | −0.002202 | 0.022067 | +0.33 | −0.000448 |
| up_proj | 0.066215 | −1.33 | −0.000868 | 0.039807 | −1.10 | −0.000304 |
| down_proj | 0.048793 | −1.10 | −0.000803 | 0.036319 | −1.10 | −0.000566 |

仅干预 q 或 v 投影时，两个顺序的 QQP 均值都没有降低，但对应的匹配随机方向在 MNLI 上仍稍好。逐层扫描中，相对 full 的最大降幅出现在 O1 第 6 层（0.031025）和 O2 第 4 层（0.020473），层号从 0 开始。两处也都未胜过匹配随机方向。这些比较用于定位，尚无独立验证。

### 5. D2 · 固定 Dolma 探针

沿用 1,000 篇文档、373,754 个预测 token。每个检查点先按 token 加权计算 NLL，再取指数得到困惑度（PPL），最后跨种子平均。两项越低越好。O1 的最终结果取自 [A、B](../../continual_v2_20261216/results/all_metrics.csv)。D2 复核了 O1 Stacked 种子 42（PPL 22.81032），补齐 O2 的 9 个最终检查点及 60 次中间阶段评估。

| 分支 | O1 NLL | O1 PPL | O2 NLL | O2 PPL |
|---|---:|---:|---:|---:|
| Single 32 | 3.1174 ± 0.0168 | 22.59 ± 0.38 | 3.1240 ± 0.0176 | 22.74 ± 0.40 |
| Stacked 32 | 3.1371 ± 0.0092 | 23.04 ± 0.21 | 3.1506 ± 0.0056 | 23.35 ± 0.13 |
| Single 192 | 3.3080 ± 0.0569 | 27.36 ± 1.58 | 3.3446 ± 0.0687 | 28.39 ± 1.92 |

- 同种子计算 PPL 比值后汇总。Single 192 相对 Stacked 32 高 **18.81% ± 7.92% / 21.62% ± 8.46%**。Stacked 32 相对 Single 32 高 **1.99% ± 1.58% / 2.71% ± 2.25%**。
- Single 192 的六阶段平均 PPL 在 O1 为 **22.02 → 23.28 → 22.48 → 22.88 → 26.54 → 27.36**，O2 为 **22.02 → 24.39 → 23.27 → 24.56 → 26.96 → 28.39**。两者在第五阶段均明显上升，该位置的任务分别是 WinoGrande 和 QQP。任务与历史同时改变，无法单独归因。
- 探针排除了与重建训练集重合的文档，但原始训练语料无法完整核验。结论仅适用于这一固定探针。

### 6. 运行核验与建议

- 单张 RTX 4090 于悉尼时间 2026-12-17 22:17:12 完成。队列累计运行约 9 小时 2 分 28 秒，剔除中断等待和独立诊断。单项 PyTorch 峰值分配为 5.37 GiB，不含其他进程及预留显存。
- **第 44 项中断。** O1 无正交 Stacked 种子 43 学完 SIQA 后，MNLI 原记录为 794/1,000，重载为 795/1,000。独立复算与续跑的 logits 完全一致。批量测试中有一个接近判别边界的样本发生翻转，但无法确定原记录差异一定来自该样本。仅该单元按核验值放行，原始记录保留。主比较的 QQP 阶段不涉及这个单元。前 43 项通过校验，续跑 903 项正常结束。
- **计数更正。** 协议和计划标注 326 项核心作业。按实际类别，135 项 Stacked、180 项 Single 和 10 项 PPL 合计 **325 项**。第 326 项已是阶段 PPL。另有 60 项阶段 PPL 和 561 项干预扩展，合计 **946 项**，没有缺项或重复计入。
- **复核。** 从 876 份逐样本记录复算准确率、NLL 和正误翻转，核对 3,099 行条件汇总、17,280 行几何统计和 70 份逐文档评分。135 次关闭新增模块均恢复旧任务预测，最大 logits 误差为 0。

**建议暂缓全层去残差训练。** 下一步优先在独立开发集比较仅作用于 q、v 的干预强度曲线，保留同位置缩放与多随机方向对照。先固定可接受的新任务损失，再比较相同代价下的旧任务 NLL。只有旧任务方向在两个顺序都能稳定胜过对照，才有依据推进方向约束训练。

[冻结协议](../PROTOCOL.md) · [作业清单](plan.json) · [中断诊断](../../diagnose_mnli_20261217/evidence/isolation.json) · [例外核验](audited_cell.json) · [终态](end.json) · [复算记录](audit.json)  
[行为数据](summary/behavior.csv) · [配对差值](summary/paired_controls.csv) · [分组统计](summary/paired_stats.csv) · [各阶段 PPL](summary/ppl.csv) · [PPL 配对](summary/ppl_paired.csv) · [返回顶部](#zh)

---

<a id="en"></a>

## English report

**Experiments D1 and D2 · 17 December 2026 · 946/946 evaluations complete**

**D1 failed the prespecified screen.** After QQP training, retaining only the part of each new adapter acting on the old task’s A row space raised MNLI accuracy by 3.53 and 2.83 percentage points relative to the full model. QQP accuracy fell by 10.63 and 12.43 points. Scaling and random projection also restored most of the old performance. The data do not establish that the old task’s directions provide selective protection.

**D2 reproduced the perplexity ranking after reordering.** Single 192 had 18.81% and 21.62% higher final perplexity than Stacked 32. Single 32 had the lowest perplexity. Together with the [classification results in A–C](../../continual_v2_20261216/results/REPORT_ABC_ZH_EN.md), these results show lower forgetting and language modelling loss for Stacked 32 than for Single 192 at matched final adapter capacity. Their final classification accuracies differed by only 0.06 percentage points in the second order.

### 1. Questions and design

The base model was `Kt672/Dolma_pretain` at the [frozen V1 revision](../../continual_v1_20261215/PROTOCOL.md). The [input record](inputs.json) gives the model revision and data hash. Single 32 and Single 192 each share one set of adapters across six tasks. Stacked 32 adds a rank-32 set for each task and freezes earlier adapters.

D1 asks whether removing the part of a new adapter acting outside the old task’s A row space can selectively reduce interference. D2 tests whether task order changes the language modelling cost of enlarging the shared adapter. Both experiments used frozen checkpoints and forward passes only.

- **O1**　MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER.
- **O2**　MNLI → WinoGrande → SST-2 → SIQA → QQP → FEVER.
- **Primary comparison.** We measured MNLI before and after adding QQP to unregularised Stacked 32, from stage 1 to 2 in O1 and stage 4 to 5 in O2. We report the O1 branch trained with a ΔW orthogonality penalty separately. That penalty and the inference-time projection onto the A row space act on different quantities.
- **Evaluation.** Task identity was known. Each task had its own head, with all accumulated adapters active by default. We used FP32, math SDPA, batch size 8 and maximum length 256. Each evaluation used 1,000 fixed examples except SST-2, which had 872. The data seed was 42. We paired differences within training seeds 42, 43 and 44 and report means ± sample standard deviations. Accuracy changes are in percentage points (pp). Orders, layers and random directions do not increase the independent seed count.

At each layer, Q is an orthonormal basis for the row space of the old task’s LoRA matrix A, and P = QQᵀ. The new module contributes u = sBₙAₙx, decomposed into p = sBₙAₙPx and a residual r = u − p. Geometry measurements use inputs from the previous checkpoint. During interventions each layer recomputes its output using the altered upstream activations. The old and new tasks share the same directions and scale factors.

### 2. D1 primary results · Retention and its cost

Each cell is a three-seed mean. ΔNLL measures the change in MNLI true-label negative log-likelihood from the pre-QQP checkpoint. Lower is better. Accuracies are percentages. The trained QQP head remains active in every condition.

| Intervention | O1 MNLI % | O1 ΔNLL | O1 QQP % | O2 MNLI % | O2 ΔNLL | O2 QQP % |
|---|---:|---:|---:|---:|---:|---:|
| full | 79.80 | +0.118699 | 85.57 | 78.10 | +0.072179 | 85.87 |
| off | 83.13 | 0.000000 | 73.83 | 80.63 | 0.000000 | 71.83 |
| **remove_residual** | **83.33** | **+0.001826** | **74.93** | **80.93** | **+0.001410** | **73.43** |
| remove_inside | 80.23 | +0.106139 | 85.83 | 78.33 | +0.061073 | 85.97 |
| scale | 83.07 | +0.005063 | 77.57 | 80.87 | +0.001241 | 76.30 |
| random | 83.23 | +0.000570 | 74.57 | 80.60 | +0.001021 | 72.60 |
| random_matched | 83.40 | +0.000874 | 74.73 | 80.67 | +0.001949 | 72.87 |

- **full / off** enable or disable the new adapter. **remove_residual** retains only p. **remove_inside** retains only r. With r alone, QQP stayed close to full performance and most of the increase in MNLI loss persisted.
- **scale** attenuates the entire update. **random** projects onto a random subspace of equal rank. **random_matched** also rescales that projection. Both scale and random_matched match the root mean square (RMS) output of p separately for each layer and projection on 64 fixed old-task training examples.
- **Prediction changes.** With full adapters, 110.33 and 121.67 predictions changed per 1,000 MNLI examples in O1 and O2. Correct-to-incorrect flips averaged 65.33 and 67.67, while incorrect-to-correct flips averaged 32.00 and 42.33. Residual removal reduced mean KL divergence from the previous model from 0.139655 and 0.132670 to 0.000680 and 0.000704. QQP NLL increased by 0.077890 and 0.153714 relative to full.

### 3. Does direction matter after matching magnitude?

The first three contrasts are **comparator MNLI NLL minus NLL after residual removal**. Positive values favour removal. Within each order, the prespecified screen requires positive mean contrasts against both scale and random_matched, with at least two seeds beating both controls simultaneously. QQP changes are relative to full.

| Branch | vs full | vs scale | vs random_matched | Joint wins | QQP Δpp |
|---|---:|---:|---:|---:|---:|
| O1 | +0.116873 ± 0.061358 | +0.003237 ± 0.002292 | −0.000952 ± 0.000704 | 0/3 | −10.63 ± 6.23 |
| O2 | +0.070769 ± 0.045485 | −0.000169 ± 0.002550 | +0.000539 ± 0.000216 | 2/3 | −12.43 ± 4.11 |
| O1 + orth. | +0.117631 ± 0.061531 | +0.003248 ± 0.002311 | −0.000940 ± 0.000655 | 0/3 | −10.77 ± 6.43 |

In **O1**, the matched random direction outperformed the old-task direction in all three seeds. In **O2**, two seeds beat both controls, but the contrast against scale was −0.003063 for seed 44, pulling the mean below zero. Both orders failed the screen. The O1 orthogonality penalty left this conclusion unchanged.

**Direction sensitivity.** As a separate check, we averaged three matched random directions within each seed. The contrast against random was −0.000953 ± 0.000669 in O1 and −0.000322 ± 0.000913 in O2. The O2 mean changed sign. Its small advantage with one random direction was sensitive to the draw. This three-seed screen guides further work and cannot establish equivalence.

### 4. Other task pairs and local interventions

**Interference with the full model.** Adding QQP changed MNLI accuracy by −8.33 / −3.10 pp for Single 32 (O1 / O2), −11.40 / −12.63 pp for Single 192 and −3.33 / −2.53 pp for Stacked 32. When WinoGrande entered second in O2, Stacked lost only 0.10 pp on MNLI, yet 28 of 1,000 predictions changed. Adding FEVER last reduced MNLI accuracy by 1.70 and 1.67 pp.

**All task pairs.** Each branch covers 15 old-task and new-task pairs across three seeds. Residual removal lowered old-task NLL relative to full in 29, 34 and 28 of 45 observations for O1, O2 and regularised O1 respectively. It beat both matched controls in only 5, 14 and 5 observations. Mean new-task accuracy changed by −23.56, −25.04 and −23.31 pp. These pair-weighted observations share checkpoints and measure a different quantity from final six-task accuracy.

**Why does scaling also work?** For the MNLI–QQP comparison, each order contributes valid-token measurements from 16 layers × 4 projections × 3 seeds. Median input energy coverage of the old A row space was just 1.61% / 1.62%. Median RMS(p)/RMS(u) was 0.101 / 0.097 and RMS(r)/RMS(u) was 0.978 / 0.977. Keeping only p strongly attenuates the new module. Output energy includes the cross term 2⟨p,r⟩, so these RMS ratios cannot be read as energy shares.

Each row below intervenes only on the indicated projection. The drop is the reduction in MNLI NLL relative to full. The random contrast uses the sign convention above. QQP changes are relative to full.

| Projection | O1 drop | O1 QQP Δpp | O1 vs random | O2 drop | O2 QQP Δpp | O2 vs random |
|---|---:|---:|---:|---:|---:|---:|
| q_proj | 0.024323 | +0.27 | −0.000728 | 0.019683 | +0.20 | −0.000845 |
| v_proj | 0.035549 | +0.23 | −0.002202 | 0.022067 | +0.33 | −0.000448 |
| up_proj | 0.066215 | −1.33 | −0.000868 | 0.039807 | −1.10 | −0.000304 |
| down_proj | 0.048793 | −1.10 | −0.000803 | 0.036319 | −1.10 | −0.000566 |

Mean QQP accuracy held up in both orders when intervening on q or v alone. Matched random directions still gave slightly lower MNLI loss. In the layer scan, the largest drops relative to full occurred at zero-based layer 6 in O1 (0.031025) and layer 4 in O2 (0.020473). Neither beat the matched random direction. These exploratory comparisons need independent validation.

### 5. D2 · Fixed Dolma probe

The probe contained 1,000 documents and 373,754 predicted tokens. For each checkpoint we exponentiated token-weighted NLL to obtain perplexity (PPL) before averaging across seeds. Lower is better for both metrics. O1 final results come from [A and B](../../continual_v2_20261216/results/all_metrics.csv). D2 reproduced the O1 Stacked seed 42 score (PPL 22.81032) and added nine O2 final evaluations and 60 intermediate evaluations.

| Branch | O1 NLL | O1 PPL | O2 NLL | O2 PPL |
|---|---:|---:|---:|---:|
| Single 32 | 3.1174 ± 0.0168 | 22.59 ± 0.38 | 3.1240 ± 0.0176 | 22.74 ± 0.40 |
| Stacked 32 | 3.1371 ± 0.0092 | 23.04 ± 0.21 | 3.1506 ± 0.0056 | 23.35 ± 0.13 |
| Single 192 | 3.3080 ± 0.0569 | 27.36 ± 1.58 | 3.3446 ± 0.0687 | 28.39 ± 1.92 |

- Using ratios paired within seed, Single 192 exceeded Stacked 32 by **18.81% ± 7.92% / 21.62% ± 8.46%** in PPL. Stacked 32 exceeded Single 32 by **1.99% ± 1.58% / 2.71% ± 2.25%**.
- Mean Single 192 PPL across the six stages was **22.02 → 23.28 → 22.48 → 22.88 → 26.54 → 27.36** in O1 and **22.02 → 24.39 → 23.27 → 24.56 → 26.96 → 28.39** in O2. Both rose sharply at stage five, occupied by WinoGrande and QQP respectively. The task and preceding history changed together, preventing attribution to a single factor.
- The probe excluded documents overlapping with the reconstructed training set. Disjointness from the original corpus remains unverified. The conclusions apply to this fixed probe.

### 6. Run verification and recommendation

- Evaluation finished on one RTX 4090 at 22:17:12 Sydney time on 17 December 2026. Cumulative queue time was approximately 9 h 2 min 28 s, excluding downtime and separate diagnostics. Peak PyTorch allocation per job was 5.37 GiB, excluding other processes and unused reserved memory.
- **Interruption at job 44.** For unregularised O1 Stacked seed 43 after SIQA, MNLI accuracy was originally 794/1,000 and 795/1,000 on reload. The independent replay and resumed run produced identical logits. One near-tied example flipped in a batch-size test, but the original discrepancy cannot be attributed to that example with certainty. Only this cell used the audited replay value. The original record was retained. The primary QQP comparison does not involve that cell. The first 43 jobs passed verification and the remaining 903 finished normally.
- **Count correction.** The protocol and queue metadata specify 326 core jobs. The actual categories sum to **325** from 135 Stacked, 180 Single and 10 PPL jobs. Job 326 was the first intermediate PPL evaluation. The 60 intermediate PPL jobs and 561 additional interventions bring the total to **946**, with no omissions or double counting.
- **Checks.** We recalculated accuracy, NLL and correctness flips from 876 per-example files and checked 3,099 condition rows, 17,280 geometry records and 70 document-level score files. Disabling the new adapter restored old predictions in all 135 checks, with a maximum logit discrepancy of zero.

**Defer training with all-layer residual removal.** First measure intervention strength curves for q and v on an independent development set. Include scaling and multiple random directions at the same sites. Fix an acceptable new-task cost in advance and compare old-task NLL at that cost. Advance to direction-constrained training only if the old-task direction consistently outperforms the controls in both orders.

[Protocol](../PROTOCOL.md) · [Queue](plan.json) · [Diagnostics](../../diagnose_mnli_20261217/evidence/isolation.json) · [Audited cell](audited_cell.json) · [Run status](end.json) · [Recalculation](audit.json)  
[Behaviour](summary/behavior.csv) · [Paired contrasts](summary/paired_controls.csv) · [Grouped statistics](summary/paired_stats.csv) · [Stage PPL](summary/ppl.csv) · [Paired PPL](summary/ppl_paired.csv) · [Back to English](#en) · [中文](#zh)
