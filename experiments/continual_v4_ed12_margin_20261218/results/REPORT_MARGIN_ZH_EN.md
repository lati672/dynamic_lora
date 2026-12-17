# E-D1.2 · 修复和回退都集中在边界附近 / Recoveries and reversals near the decision boundary

[中文](#zh) · [English](#en) · [双层段实验 / Pair experiment](../../continual_v4_ed12_20261218/results/REPORT_ED12_ZH_EN.md) · [QQP 前后 / QQP transition](../../continual_v4_ed11_20261218/results/REPORT_ED11_ZH_EN.md)

<a id="zh"></a>

## 中文

**靠近分类边界有助于判断哪些答案容易变动，但仅凭这一点难以判断干预会改对还是改错。** 在 O1、seed 43 上，P1 让 28 道 MNLI 题改变了预测类别，其中 26 道回到了学习 QQP 前的类别。10 道收益回退题中，9 道重新选择了原来的错误答案。等范数全层缩放也有类似表现，26 道改判中 24 道回到原类别。因此这项观察不能证明前八层专门存储了有害干扰。

### 样本与测量

沿用冻结 Stacked 32 无正交模型及固定开发集。P1 关闭第 0–7 层新增的 QQP V 更新。下表以**刚学完 QQP、尚未干预**的完整模型为基准，列出各组中位数。每道题的轨迹依次对应学习 QQP 前、学习后、P1 干预后。1,000 题中有 51 道遗忘题和 33 道新增正确题。其余 916 道仍纳入后面的全量回放。

| 分组 / Group | 轨迹 / Correctness | n | 预测置信度 / Confidence | 真类概率 / P(true) | 真类分差 / Margin | 边界距离 / Distance |
|---|---|---:|---:|---:|---:|---:|
| 遗忘修复 / Restored | ✓ → ✗ → ✓ | 14 | 58.4% | 35.0% | −0.564 | 0.399 |
| 未修复 / Still lost | ✓ → ✗ → ✗ | 37 | 72.7% | 17.2% | −1.489 | 1.007 |
| 收益回退 / Reversed | ✗ → ✓ → ✗ | 10 | 51.1% | 51.1% | +0.275 | 0.195 |
| 收益保留 / Retained | ✗ → ✓ → ✓ | 23 | 76.8% | 76.8% | +1.220 | 0.863 |

![P1 逐题分布 / P1 distributions](p1_distributions.png)

- **预测置信度**取最大的 softmax 概率，未做校准。修复组在干预前预测错误，58.4% 是模型对所选错误类别的置信度。真类概率是分配给正确标签的概率。
- **边界距离**取最高和次高 logit 之差除以 √2，即输出分数空间中到最近并列决策面的欧氏距离。该指标无需标签，无法从中推断输入空间或隐藏表示空间的实际距离。
- **真类分差**为正确类别 logit 减最强错误类别 logit，使用了标签，只用于解释。MNLI 有三个类别，真类可能排第三。分差的符号本身已经编码对错，不能拿它选择干预对象。

### 两类样本的差异有多可靠

1. **相对各自的对照组，两类都更接近边界。** 修复组比未修复组近 0.608，95% 区间为 [0.197, 0.830]。回退组比保留组近 0.668，区间为 [0.170, 1.273]。在距离最小的 100 道 MNLI 题中，可找到 14 道修复题中的 10 道和 10 道回退题中的 8 道。
2. **修复与回退两组之间重叠明显。** 修复减回退的置信度差为 +7.29 个百分点，95% 区间 [−2.57, +13.72]。距离差为 +0.204，区间 [−0.053, +0.309]。两项区间均跨零。各组按题独立重采样 20,000 次，以中位数差的百分位数给出区间。固定种子，按已观察到的结果分组，未做多重比较校正。P1 在上轮开发集上表现突出，结果仅供探索。
3. **从学习前到干预后，分差向原方向移动。** 修复组的真类分差中位数为 +2.756 → −0.564 → +0.316，回退组为 −2.352 → +0.275 → −0.459。学习前模型也会出错，因此简单恢复其预测会丢掉部分新收益。

### 单阈值能否通过原筛选

在每个任务全部 1,000 题上，从完整模型与同一个双段干预的已存预测中选择其一。对每种分数穷举共用阈值，一次选择阈值以下或阈值以上的一侧干预。包括全部干预和全部保留。选择时只看完整模型的分数。事后用标签计算开发集上限，不将最优阈值作为验证结果或部署建议。

| P1 干预条件 / Apply P1 to | 不限制 QQP 时 MNLI 最多净增 / Unconstrained | QQP 最多净少 5 题时 / With QQP budget |
|---|---:|---:|
| 低置信度 / Lower confidence | 6 | 5 |
| 高置信度 / Higher confidence | 8 | 6 |
| 近边界 / Nearer boundary | 7 | 2 |
| 远边界 / Farther from boundary | 8 | 7 |

六种组合中没有一种能在上述单阈值规则下让 MNLI 净增 10 题，即使放宽 QQP 限制也不行。满足 QQP 预算时最高净增 7 题，即 81.2%，距离 81.5% 仍差 3 题。由于绝对门槛已失败，未再用匹配对照筛选。该结论只适用于此次回放的规则和数据。

### 跨顺序检查与下一步

O1 的六对干预中，修复组置信度中位数均较高，边界距离有四对较高。不同组合会反复命中同一道题。下面固定为**全层关闭新增 QQP V**，使用已有预测比较两种任务顺序，没有新增 O2 双段实验。

| 顺序 / Order | 修复 / 回退题数 | 修复 / 回退置信度 | 修复 / 回退距离 | 改判中回到原类别 |
|---|---:|---:|---:|---:|
| O1 | 16 / 12 | 58.5% / 50.7% | 0.402 / 0.178 | 30 / 32 |
| O2 | 22 / 8 | 50.9% / 60.3% | 0.103 / 0.385 | 32 / 35 |

两个顺序中修复和回退的相对排序相反。另在三个种子、两个顺序下只看全层关闭前后的“改对”和“改错”，置信度与距离的中位数均为三组正向、三组反向。seed 42、44 缺少学习 QQP 前的逐题输出，不能把这些改判直接算作遗忘修复或收益回退。

**建议下一步只补 4 组学习 QQP 前的 MNLI 评估。** 先核验 seed 42、44 的 O1 第 1 阶段、O2 第 4 阶段检查点。复用 E-C 学习后的完整与全层关闭预测，固定同一开发集和指标。逐种子报告修复率、收益回退率、改判回到原类别的比例，以及两类分别相对未修复和收益保留的距离差。若仅“容易变动”跨种子稳定，后续优先研究 V 更新对竞争类别分数的影响方向，停止搜索单一置信度阈值。暂缓 O2 双段、E-D2 与新训练，保留独立确认集。

<a id="en"></a>

## English

**Proximity to the decision boundary helped identify predictions susceptible to change. It did not reliably separate beneficial changes from harmful ones.** This offline analysis used the same frozen Stacked 32 development outputs. P1 removes the QQP V update in layers 0–7. It changed 28 MNLI predictions and returned 26 to the pre-QQP class, including nine of ten reversed gains. The matched scaling control returned 24 of 26 changes to the original class. This pattern is also consistent with a broad tendency to restore previous decisions.

The [tables and figure](#zh) summarize the full model just after QQP training and before intervention. Confidence is the uncalibrated maximum softmax probability. Distance is the top-two logit gap divided by √2, the Euclidean distance to the nearest decision tie in logit space. Input and hidden-state distances cannot be recovered from these outputs. The true-class margin subtracts the strongest incorrect logit from the true logit. It requires labels and was excluded from routing.

Restored items were closer than unresolved losses by 0.608 (95% interval 0.197 to 0.830). Reversed gains were closer than retained gains by 0.668 (0.170 to 1.273). The closest 100 examples included 10 of 14 restorations and 8 of 10 reversals. Comparing restored against reversed directly, the median confidence difference was +7.29 pp (−2.57 to +13.72) and the distance difference was +0.204 (−0.053 to +0.309). These exploratory percentile intervals use 20,000 independent within-group bootstrap resamples at fixed seed, conditional on observed membership, without multiplicity correction.

For each of six pairs, we replayed every shared one-sided cutoff on either confidence or distance using all 1,000 examples per task. With a budget of five fewer correct QQP answers, the development-set maximum was seven additional correct MNLI answers. Even ignoring QQP, the maximum was eight against a target of ten. These are retrospective upper bounds for this rule family.

With the same all-layer V removal, the ordering of restored and reversed medians flipped between O1 and O2. The next proposed step is four pre-QQP MNLI evaluations for seeds 42 and 44 in both orders. Reuse archived post-QQP full and V-off outputs to distinguish true reversals from other errors. Report each seed separately. No GPU job was started, and independent confirmation data remain untouched.

## 复核 / Reproduction

[分析脚本 / Analysis](../analyze.py) · [绘图 / Plot](../plot.py) · [84 道逐题数据 / Examples](p1_examples.csv) · [分布 / Distributions](distributions.csv) · [组间差异 / Contrasts](contrasts.csv) · [回到原类别 / Returns](returns.csv) · [阈值上限 / Replay bounds](gate_bounds.csv) · [三种子改判 / Three-seed flips](all_v_off_flips.csv) · [核验 / Audit](audit.json)

从本目录运行 `python3 -B ../analyze.py`，需要 NumPy 及原始本地归档。重新绘图运行 `python3 -B ../plot.py`，需要 Pillow 和 macOS 字体。题号对应冻结开发集的 source_index，标签 0、1、2 分别表示蕴含、中立、矛盾。
