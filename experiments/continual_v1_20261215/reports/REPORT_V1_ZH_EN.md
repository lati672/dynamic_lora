# V1 · 六任务持续学习基线 | Six-task continual learning baselines

[中文](#zh) · [English](#en) · [A–C](../../continual_v2_20261216/results/REPORT_ABC_ZH_EN.md) · [D1–D2](../../continual_v3_20261217/results/REPORT_D_ZH_EN.md)

本报告合并了 2026 年 12 月 16 日的[中文原稿](REPORT_ZH.md)和[英文原稿](REPORT_EN.md)。各节保留当时的研究判断。容量、顺序和语言建模对照见后续 A–C，机制干预见 D。

This edition combines both reports dated 16 December 2026. The recommendations reflect the evidence available then. Experiments A–C address capacity, order and language modelling. Experiment D examines interference.

<a id="zh"></a>

## 中文报告

日期：2026-12-16。正式训练于悉尼时间 12:17 完成。训练种子 42、43、44；数据划分固定为 seed=42。

### 主要判断

当前最扎实的结果是：在任务已知、独立分类头、累计全部适配器参与推理的六任务设置下，Stacked LoRA 的平均准确率高于 Single LoRA，且旧任务遗忘更少。正交项在这套配置中的额外收益很小且跨种子方向不一致，尚不足以成为主要方法贡献。下一步应先补语言建模能力保持评估和容量对照，再检验任务顺序敏感性；暂不扩大正交权重搜索或转入 unlearning。

### 实验范围与证据质量

模型为 `Kt672/Dolma_pretain`，revision `af6a6dca516345fb14a83f1bea1694a5d0dc930d`。顺序为 MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER。每任务训练 8,000 条，评估 1,000 条，SST-2 评估 872 条。训练/评估数据 manifest SHA256 为 `ec8f2c32e77261e009527ef8c2e166b1a158c0726de38b03fef73cb4d49a6c10`。所有分支复用冻结样本、标签和来源版本。

LoRA 为 rank=32、alpha=32、dropout=0.05，作用于 q/v/up/down 投影；batch=8、max_length=256、LR=5e-5、每任务 4 epochs。Full FT 为 2 epochs、LR=2e-5，属于不同优化预算的参考。Stacked 有/无正交仅改变正交项，权重 0.03、linear 调度；采用有效更新矩阵平方 Frobenius 余弦惩罚，不能称为正式 O-LoRA 复现。Stacked 每个阶段启用累计全部 adapter，g=1；结果不依赖 task-prefix 隔离。

编码器/LoRA BF16 训练、分类头 FP32、分类评估 FP32，math SDPA，关闭 TF32。审计覆盖 12 个分支运行、72 个阶段 checkpoint 和 252 个三角评估格；重载检查全部通过，退出码均为 0，错误匹配数为 0。存在 Triton 默认融合配置提醒，未发现运行失败。日志扫描和重载检查提供可追踪性，并不能独立证明算法及评估没有任何实现问题。

### 总体结果与指标含义

| Method | Accuracy % | F acquired pp | F best pp | BWT pp |
|---|---|---|---|---|
| Full FT | 73.27 ± 2.30 | 5.26 ± 2.97 | 5.28 ± 2.95 | -5.26 ± 2.97 |
| Single LoRA | 72.16 ± 0.91 | 6.20 ± 1.72 | 6.20 ± 1.72 | -6.20 ± 1.72 |
| Stacked, no orth | 74.30 ± 0.44 | 2.95 ± 0.80 | 3.13 ± 0.69 | -2.95 ± 0.80 |
| Stacked, orth | 74.43 ± 0.21 | 2.94 ± 1.06 | 3.04 ± 1.01 | -2.94 ± 1.06 |

所有 ± 均为三个训练种子的样本标准差（ddof=1），不是标准误或置信区间。准确率先在六任务等权平均，再跨种子汇总。遗忘和 BWT 只平均前五个任务；最后任务没有后续训练，不能为遗忘评估提供信息。

令 R[t,i] 为阶段 t 后任务 i 的准确率，T=6：F_acquired=mean(R[i,i]−R[T,i])；F_best=mean(max_{t=i..T}R[t,i]−R[T,i])；BWT=−F_acquired。BWT 与习得后遗忘完全由同一组差值得出，不能算两份独立证据。

Stacked 无正交相对 Single 准确率提高 2.13 个百分点，F_acquired 降低 3.25 个百分点；有正交相对 Single 提高 2.27 个百分点，遗忘降低 3.26 个百分点。有正交相对 Single 的逐种子准确率差为 +2.074、+1.465、+3.265 个百分点，方向一致。这支持当前设置中的经验优势，但不把优势全部归因于正交，也不证明容量匹配后仍成立。

### 正交项的额外作用

相同种子下，有正交减无正交的最终平均准确率差依次为 −0.117、+0.064、+0.457 个百分点，均值 +0.135 ± 0.293。F_acquired 差为 −0.005 ± 0.268 个百分点，F_best 差为 −0.089 ± 0.365 个百分点；遗忘改善非常有限。三种子里两次准确率提升、一次下降。现有统计不支持“正交显著减少遗忘”或“有正交稳定优于无正交”。

有正交的准确率 SD 0.21 小于无正交的 0.44，可描述为本轮观测离散程度较低；只有三个种子，不能上升为方差稳定降低的结论。也不能由此推断正交实现无效：当前权重、调度和任务序列可能使作用很弱，需先检查未加权惩罚、加权惩罚/CE 比值及梯度，再决定是否做新实验。

### 种子差异与 Full FT 的解释

| Seed | Full FT | Single LoRA | Stacked, no orth | Stacked, orth |
|---|---|---|---|---|
| 42 | 70.619 | 72.588 | 74.778 | 74.662 |
| 43 | 74.493 | 72.781 | 74.182 | 74.246 |
| 44 | 74.700 | 71.118 | 73.926 | 74.383 |

Full FT 的均值较低主要受 seed=42 拉低：其最终 MNLI 为 56.6%，三种子 MNLI 最终均值为 69.53 ± 11.26%。有正交 Stacked 相对 Full FT 在 seed=42 高 4.043 个百分点，在 seed=43、44 反而低 0.247、0.317 个百分点。因此应写“平均结果略高、对该训练随机性的观察更稳定”，不能写“所有种子均优于 Full FT”。不应因为 seed=42 表现低就将其剔除或重跑后替换。

Full FT 与 LoRA 的 epochs、LR、步数及参数更新范围不同，本轮无法判断统一算力预算或充分调参后的优劣。可先对 seed=42 的 MNLI 逐阶段损失、准确率下降、预测标签分布做审计；只有确认具体实现或数据错误才按统一规则修复并记录受影响结果。

### 任务层面的保留与习得

| Method | MNLI | QQP | SST-2 | SIQA | WinoGrande | FEVER |
|---|---|---|---|---|---|---|
| Full FT | 69.53 ± 11.26 | 83.57 ± 0.47 | 90.29 ± 2.33 | 66.73 ± 1.59 | 59.30 ± 1.01 | 70.20 ± 1.01 |
| Single LoRA | 70.57 ± 2.76 | 80.50 ± 4.08 | 89.64 ± 3.21 | 66.87 ± 1.76 | 56.53 ± 3.41 | 68.87 ± 0.42 |
| Stacked, no orth | 76.57 ± 1.23 | 83.00 ± 1.65 | 91.97 ± 1.49 | 69.07 ± 1.16 | 56.43 ± 2.47 | 68.73 ± 0.49 |
| Stacked, orth | 77.00 ± 2.43 | 83.33 ± 0.91 | 92.05 ± 1.33 | 69.83 ± 0.65 | 55.43 ± 2.48 | 68.93 ± 0.91 |

| Method | MNLI acquired → final | WinoGrande acquired → final |
|---|---|---|
| Full FT | 84.53 → 69.53 | 59.60 → 59.30 |
| Single LoRA | 83.13 → 70.57 | 60.17 → 56.53 |
| Stacked, no orth | 83.13 → 76.57 | 57.50 → 56.43 |
| Stacked, orth | 83.13 → 77.00 | 57.43 → 55.43 |

MNLI 是主要遗忘来源：Full、Single、Stacked 无正交、有正交的习得后下降分别为 15.00、12.57、6.57、6.13 个百分点。两个 Stacked 分支在第一个 MNLI 阶段的习得均值相同（83.13%），后续差异因此更适合用于检查旧任务干扰。

WinoGrande 的问题同时涉及新任务习得。Single 初学为 60.17%，两个 Stacked 只有 57.50%/57.43%；其最终分别为 56.53%、56.43%/55.43%。尤其有正交相对无正交最终 WinoGrande 低 1.00 个百分点，而 SIQA 高 0.77 个百分点。平均准确率的小幅提升掩盖了任务间取舍，不能声称所有任务受益。遗忘更小也可能部分来自初学较弱，必须联合查看对角线 R[i,i] 与最终表现。

这些解释仍不能证明具体因果机制。任务顺序、冻结旧 adapter、新 adapter 的可塑性、累积容量和任务差异均可能参与，需要后续对照分离。

### 成本与公平比较

| Method | Wall min / seed | Peak allocated GiB | All-stage checkpoints GiB / seed | Final adapter M |
|---|---|---|---|---|
| Full FT | 27.10 ± 0.57 | 11.51 | 13.909 | 0.00 |
| Single LoRA | 39.93 ± 1.22 | 7.30 | 0.252 | 13.89 |
| Stacked, no orth | 96.99 ± 1.56 | 7.30 | 0.641 | 83.36 |
| Stacked, orth | 97.86 ± 2.58 | 7.30 | 0.641 | 83.36 |

每个 LoRA 分支末阶段约 13.90M 可训练参数；Single 累计 adapter 13.89M，Stacked 为 83.36M，约 6 倍。Full 可训练参数约 1,235.82M。即使当前阶段可训练参数接近，Single 和 Stacked 的最终容量、前向计算量也不相等。

Stacked 无正交/有正交耗时约为 Single 的 2.43/2.45 倍；有正交相对无正交均值多约 0.87 分钟（0.9%），但串行执行的运行时波动使这个差值不能视为精确算法开销。三种子四分支总墙钟约 13.09 GPU 小时；全部阶段 checkpoint 合计约 46.33 GiB。表中存储是每种子的六阶段文件总和，不是单个最终模型体积，LoRA 未重复计入共享基座。训练峰值是 torch allocated，不包含重载峰值、其他进程或整卡总使用量。

### 局限与适用结论

只有一个模型、一个任务顺序、一个固定数据划分和三个训练种子；标准差不包含数据重采样或任务顺序变化。任务已知且独立分类头，不能直接推广到任务未知路由、共享分类头或生成式指令持续学习。当前没有这轮冻结协议下的 Dolma NLL/PPL，因此不能声称预训练能力得到保持；历史 PPL 只能作为动机，不能并入新主表。也没有 unlearning 实验，分类遗忘不等同于定向删除训练知识。若现有评估集已用于判断下一步，它就承担了开发信息作用；后续权重或方法选择应有预先冻结规则和独立最终评估。

### 下一步：按证据缺口排序

1. **先完成低成本分析，不启动新训练。** 审计 Full seed=42 的 MNLI 轨迹及 WinoGrande 习得；导出逐阶段对角线与遗忘分解，检查正交损失/CE 和梯度的量级。保留全部种子，不事后挑选结果。验收：能区分习得弱、后续干扰及明显实现异常。现有汇总不含逐样本预测，标签分布若未留存需要只读重评。
2. **优先补统一 Dolma token 加权 NLL/PPL。** 先核实预训练语料 provenance 和排除关系，冻结相同文档、tokenizer、token IDs、mask、窗口、上下文长度、token 数与 hash。若不能证明未用于预训练，明确称“固定 Dolma 能力探针”，不称 held-out 泛化。先评 base + 12 个最终模型（13 个配置），验证加载和累计 adapter；通过后扩到 base + 72 个阶段模型（73 个配置）。共享 base 只评一次，不将其当三个独立样本。按 sum token NLL / 有效预测 token 数汇总，PPL=exp(NLL)。先 smoke 实测吞吐再给时间预算。验收：分类与语言建模保持联合表，三种子趋势可核查。
3. **容量匹配对照，再决定方法主张。** 建议新增 Single rank=192 对照，alpha=192 保持 alpha/r=1，其余 target、LR、dropout、epochs、数据及评估一致；rank 六倍使最终 adapter 参数量约匹配六任务 stacked rank=32。先 seed=42 预检显存/吞吐，能跑再补 43、44。此对照只匹配最终容量：早期 Single 已拥有更多参数，阶段可训练参数和计算预算仍不同。若需更强的容量结论，再考虑逐阶段增长容量的共享 adapter 对照，避免一次扩展多个新方法。验收：分开报告容量、训练参数与计算成本；暂不把效果都解释为隔离机制。
4. **第二任务顺序验证核心比较。** 提议预先冻结反向顺序 FEVER → WinoGrande → SIQA → SST-2 → QQP → MNLI，优先比较两个 Stacked 分支，沿用同一数据和三个训练种子，并为新顺序写独立协议版本；这是顺序敏感性分析，不做“最优顺序”搜索。如果要推广 Stacked 对 Single 的结论，新顺序也须加入 Single。按旧顺序吞吐估计，两个 Stacked × 三种子约 9.74 GPU 小时，实际时长先通过预检；存储额外约 3.85 GiB。若加 Single，总计约 11.74 GPU 小时、4.61 GiB。验收：分顺序报告，不把顺序和种子合并成六个独立重复。
5. **正交诊断与扩展有条件开展。** 若梯度/惩罚检查正常且新顺序仍无明确增益，就将“本设置未观察到有意义的正交额外收益”作为可接受负结果，保留无正交为主要基线。若需扩大 seed 数或比较新权重，先定义实际关注的效应阈值与选择规则，使用独立开发数据，报告所有尝试；不根据当前小差异做大范围 sweep。intruder/谱分析随后聚焦 MNLI 保留或 WinoGrande 可塑性，先明确模块和阈值，不能把相关性当因果。

执行前先检查远端磁盘并预留至少 8 GiB；现有正式权重、冻结数据和基座均保留。临时权重仅按既定许可清理，新对照可能需要扩容或备份。以上是下一步方案，本次未启动额外训练、评估服务，也未修改冻结协议。

### TODO 对照与交付

P0 冻结协议及 P1 四分支、三种子、逐阶段指标已具备本轮证据；资源记录已补齐。仍待做：容量匹配、另一顺序、统一 Dolma 探针及与分类的取舍分析、围绕现象的谱诊断、正式文献基线核查。旧的 12/15–27 unlearning 日程应按 TODO 中“先完成 continual learning”的优先级后移；本报告不自动改写原 TODO 状态或历史计划。

来源：[冻结协议](../PROTOCOL.md)、[完整结果](../three_seed_results/SUMMARY.md)、[逐种子指标](../three_seed_results/per_seed_metrics.csv)、[审计](../three_seed_results/audit.json)、[项目 TODO](../../../TODO.md)。本报告新增计算：[习得与保留分解](acquisition_and_retention.csv)、[配对准确率差](paired_accuracy_comparisons.csv)。全部数字来自本轮本地导出的 CSV；未混入历史不同协议分数。

---

<a id="en"></a>

## English report

Date: 16 December 2026. Training finished at 12:17 Sydney time. Training seeds: 42, 43, 44. The data split remained fixed at data seed 42.

### Main conclusion

The clearest observation is that Stacked LoRA achieves higher mean accuracy and less old-task forgetting than Single LoRA in this task-known, separate-head setting with all accumulated adapters active. The additional benefit of the orthogonal penalty is small and inconsistent across seeds. It is not yet a convincing standalone method contribution. The next priorities are language-model retention evaluation using existing checkpoints, a capacity control, and task-order sensitivity, rather than a broad penalty sweep or a move to unlearning.

### Scope and evidence

The model is `Kt672/Dolma_pretain`, revision `af6a6dca516345fb14a83f1bea1694a5d0dc930d`. The order is MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER. Each task uses 8,000 training examples and 1,000 evaluation examples, except SST-2 with 872. The frozen data manifest SHA256 is `ec8f2c32e77261e009527ef8c2e166b1a158c0726de38b03fef73cb4d49a6c10`; examples, labels and source revisions are shared across methods and seeds.

LoRA uses rank/alpha 32/32, dropout 0.05, q/v/up/down projection targets, batch 8, maximum length 256, LR 5e-5, and four epochs per task. Full FT uses two epochs and LR 2e-5, so it is a reference with a different optimization budget. The two Stacked branches differ only in the orthogonal term: effective-update squared Frobenius cosine, weight 0.03 with a linear schedule. This implementation is not a formal reproduction of O-LoRA. All accumulated adapters are active at evaluation with gates fixed to one; task-prefix isolation is not used.

Encoder/adapter training is BF16, heads and classification evaluation are FP32, with math SDPA and TF32 disabled. The audit covers 12 runs, 72 stage checkpoints and 252 triangular evaluation cells. All reload checks passed and training exits were zero; the error scan found no matching failures. A Triton default-fusion warning was recorded. These checks establish traceability and execution integrity, rather than proving the implementation is free of every possible methodological error.

### Aggregate results

| Method | Accuracy % | F acquired pp | F best pp | BWT pp |
|---|---|---|---|---|
| Full FT | 73.27 ± 2.30 | 5.26 ± 2.97 | 5.28 ± 2.95 | -5.26 ± 2.97 |
| Single LoRA | 72.16 ± 0.91 | 6.20 ± 1.72 | 6.20 ± 1.72 | -6.20 ± 1.72 |
| Stacked, no orth | 74.30 ± 0.44 | 2.95 ± 0.80 | 3.13 ± 0.69 | -2.95 ± 0.80 |
| Stacked, orth | 74.43 ± 0.21 | 2.94 ± 1.06 | 3.04 ± 1.01 | -2.94 ± 1.06 |

Values are means ± sample standard deviations across three training seeds (ddof=1), not standard errors or confidence intervals. Accuracy is an equal-weight mean over six tasks within each seed. Forgetting and BWT average the first five tasks: the final task has no subsequent training exposure.

For stage accuracy R[t,i] and T=6, F_acquired=mean(R[i,i]−R[T,i]); F_best=mean(max_{t=i..T}R[t,i]−R[T,i]); BWT=−F_acquired. Thus BWT and acquired forgetting are the same evidence with opposite signs.

Relative to Single, Stacked without the penalty gains 2.13 percentage points of accuracy and reduces acquired forgetting by 3.25 points. Stacked with the penalty gains 2.27 points and reduces forgetting by 3.26 points. Its paired accuracy advantages over Single are +2.074, +1.465 and +3.265 points for seeds 42–44. The consistent direction supports an empirical advantage in this configuration, but does not establish an advantage after matching capacity or isolate orthogonality as its cause.

### What does the orthogonal penalty add?

The paired accuracy differences, orthogonal minus nonorthogonal Stacked, are −0.117, +0.064 and +0.457 points: +0.135 ± 0.293 on average. The corresponding acquired-forgetting difference is −0.005 ± 0.268 points, and best-to-final forgetting differs by −0.089 ± 0.365 points. Two seeds improve in accuracy and one worsens. These results do not justify claiming a significant or consistently beneficial reduction in forgetting from the penalty.

The orthogonal branch has a smaller observed accuracy SD, 0.21 versus 0.44. With three seeds this is descriptive, not evidence of a reliable variance reduction. Nor does the small effect prove that orthogonality is ineffective generally. Inspect the raw penalty, weighted penalty relative to cross-entropy, and gradient contribution before deciding whether the current strength or schedule warrants another experiment.

### Seed variation and the Full FT comparison

| Seed | Full FT | Single LoRA | Stacked, no orth | Stacked, orth |
|---|---|---|---|---|
| 42 | 70.619 | 72.588 | 74.778 | 74.662 |
| 43 | 74.493 | 72.781 | 74.182 | 74.246 |
| 44 | 74.700 | 71.118 | 73.926 | 74.383 |

The lower Full FT mean is strongly influenced by seed 42, whose final MNLI accuracy is 56.6%. Full FT final MNLI averages 69.53 ± 11.26%. Orthogonal Stacked exceeds Full FT by 4.043 points at seed 42 but trails it by 0.247 and 0.317 points at seeds 43 and 44. Consequently, “higher average accuracy with lower observed training-seed dispersion” is defensible; “better than Full FT for every seed” is false. Retain seed 42 unless a concrete error is established; do not replace it merely because it performed poorly.

Different epochs, learning rates, update counts and parameter scopes prevent a matched-compute or best-tuned comparison with Full FT. Audit its seed-42 MNLI loss/accuracy trajectory and prediction distribution first. Any correction should follow a documented error-based rule applied to all affected runs.

### Acquisition versus retention

| Method | MNLI | QQP | SST-2 | SIQA | WinoGrande | FEVER |
|---|---|---|---|---|---|---|
| Full FT | 69.53 ± 11.26 | 83.57 ± 0.47 | 90.29 ± 2.33 | 66.73 ± 1.59 | 59.30 ± 1.01 | 70.20 ± 1.01 |
| Single LoRA | 70.57 ± 2.76 | 80.50 ± 4.08 | 89.64 ± 3.21 | 66.87 ± 1.76 | 56.53 ± 3.41 | 68.87 ± 0.42 |
| Stacked, no orth | 76.57 ± 1.23 | 83.00 ± 1.65 | 91.97 ± 1.49 | 69.07 ± 1.16 | 56.43 ± 2.47 | 68.73 ± 0.49 |
| Stacked, orth | 77.00 ± 2.43 | 83.33 ± 0.91 | 92.05 ± 1.33 | 69.83 ± 0.65 | 55.43 ± 2.48 | 68.93 ± 0.91 |

| Method | MNLI acquired → final | WinoGrande acquired → final |
|---|---|---|
| Full FT | 84.53 → 69.53 | 59.60 → 59.30 |
| Single LoRA | 83.13 → 70.57 | 60.17 → 56.53 |
| Stacked, no orth | 83.13 → 76.57 | 57.50 → 56.43 |
| Stacked, orth | 83.13 → 77.00 | 57.43 → 55.43 |

MNLI contributes the largest forgetting: its acquisition-to-final drops are 15.00, 12.57, 6.57 and 6.13 points for Full, Single, Stacked without orthogonality and Stacked with orthogonality. Both Stacked branches have the same initial MNLI acquisition mean, 83.13%, making their subsequent divergence useful for interference diagnostics.

WinoGrande also exposes a plasticity limitation. Its acquisition accuracy is 60.17% for Single but only 57.50%/57.43% for the two Stacked branches; final accuracy is 56.53% versus 56.43%/55.43%. Orthogonality loses 1.00 final WinoGrande point relative to nonorthogonal Stacked while gaining 0.77 points on SIQA. A small average gain therefore hides task-specific trade-offs. Less forgetting alone is insufficient when initial acquisition is weaker; report the diagonal R[i,i] alongside final accuracy.

These patterns motivate hypotheses about accumulated updates and plasticity, but do not identify a causal mechanism. Task order, frozen old adapters, cumulative capacity and task differences remain intertwined.

### Resource costs and fairness

| Method | Wall min / seed | Peak allocated GiB | All-stage checkpoints GiB / seed | Final adapter M |
|---|---|---|---|---|
| Full FT | 27.10 ± 0.57 | 11.51 | 13.909 | 0.00 |
| Single LoRA | 39.93 ± 1.22 | 7.30 | 0.252 | 13.89 |
| Stacked, no orth | 96.99 ± 1.56 | 7.30 | 0.641 | 83.36 |
| Stacked, orth | 97.86 ± 2.58 | 7.30 | 0.641 | 83.36 |

Each LoRA branch has about 13.90M trainable parameters at the final stage. Single retains 13.89M adapter parameters, whereas Stacked retains 83.36M, a sixfold difference. Full updates about 1,235.82M parameters. Equal current-stage trainable counts do not imply equal final capacity or forward cost.

The two Stacked branches take about 2.43/2.45 times as long as Single. The orthogonal branch averages an extra 0.87 minutes, approximately 0.9%, over nonorthogonal Stacked; serial-run variability prevents interpreting this as a precise penalty overhead. All 12 runs total about 13.09 GPU hours and 46.33 GiB of stage checkpoint files. Storage in the table sums all six stages per seed, rather than one final checkpoint; shared base weights are excluded from LoRA storage. Peak memory is training-time torch allocated memory, excluding reload peaks, other processes and total device usage.

### Limits on interpretation

The experiment uses one model, one order, one fixed split and three training seeds. The reported SD excludes resampling and order variation. Task-known separate heads do not establish performance with unknown task identity, shared heads, or generative continual instruction learning. No Dolma NLL/PPL has yet been measured under this frozen protocol, so pretrained-language-model retention remains unknown. Historical PPL is motivation, not a compatible additional result. There is no unlearning evidence: classification forgetting is not targeted removal of training information. Since these evaluation results inform next-step choices, subsequent hyperparameter selection should use prespecified rules and independent final evaluation data.

### Recommended sequence

1. **Analyze existing evidence before training.** Audit Full seed-42 MNLI, WinoGrande acquisition, and orthogonal-loss/gradient magnitudes. Keep all seeds. Export stage-level acquisition and retention decomposition. Prediction-distribution analysis may require read-only reevaluation if per-example outputs were not retained. Acceptance: distinguish weak acquisition, later interference and identifiable implementation problems.
2. **Evaluate a common Dolma token cache first.** Verify corpus provenance and exclusion from pretraining. Freeze documents, tokenizer, token IDs, masks, windows, context length, token count and hashes. If exclusion cannot be established, call this a fixed Dolma capability probe rather than held-out generalization. Start with the base plus 12 final models (13 configurations), then extend to the base plus 72 stage checkpoints (73 configurations). Evaluate the shared base once. Aggregate NLL by valid predicted tokens and compute PPL as exp(NLL); do not average document PPLs. Benchmark a smoke evaluation before estimating time. Acceptance: a classification-versus-language-model-retention table across seeds.
3. **Add a capacity control.** A proposed Single rank-192 adapter with alpha=192 preserves alpha/r=1 and approximately matches the final adapter capacity of six rank-32 Stacked adapters. Keep projection targets, data, LR, dropout, epochs and evaluation fixed. Preflight seed 42 for memory/throughput, then extend to 43 and 44 if feasible. This matches final capacity only: Single has more early-stage capacity and more trainable parameters, so it is not a matched-stage or matched-compute control. A progressively growing shared-adapter control is a later option if stronger capacity claims are needed.
4. **Freeze one additional order.** A proposed reverse order is FEVER → WinoGrande → SIQA → SST-2 → QQP → MNLI. Compare the two Stacked branches first with the same data and three training seeds under a separate order protocol. This checks sensitivity, not optimal-order selection. To generalize Stacked-versus-Single claims to that order, include Single as well. Using observed throughput, the Stacked pair across three seeds is about 9.74 GPU hours and 3.85 GiB additional stage storage; including Single gives approximately 11.74 hours and 4.61 GiB. Preflight because order can change runtime. Report orders separately rather than treating them as six exchangeable seed repeats.
5. **Expand orthogonality only when justified.** If implementation checks pass and another order still shows little benefit, accept “no meaningful extra benefit observed in this setting” as a valid result and retain nonorthogonal Stacked as a main baseline. Before adding seeds or weights, prespecify a practically relevant effect and selection rule, use independent development data, and disclose every attempted setting. Restrict later intruder/spectral analysis to a concrete question such as MNLI retention or WinoGrande plasticity; prespecify modules and thresholds and avoid causal claims from correlations.

Before any additional run, check disk capacity and preserve at least 8 GiB of headroom. Keep formal checkpoints, frozen data and the base model; remove only previously authorized disposable weights. New controls may require additional storage or backup. This report proposes the next work; no additional training or evaluation service was started and the frozen protocol was not modified.

### Relationship to the project TODO

The current evidence covers the frozen main protocol, four branches, three training seeds, stage metrics and resource recording. Capacity controls, another task order, the shared Dolma probe and its trade-off analysis, targeted spectral diagnosis and literature-baseline verification remain pending. The older immediate-unlearning schedule should remain deferred under the newer continual-learning priority. This report does not silently change historical plans or TODO checkboxes.

Sources: [protocol](../PROTOCOL.md), [complete summary](../three_seed_results/SUMMARY.md), [per-seed metrics](../three_seed_results/per_seed_metrics.csv), [audit](../three_seed_results/audit.json), and [project TODO](../../../TODO.md). New derived tables: [acquisition and retention](acquisition_and_retention.csv), [paired accuracy comparisons](paired_accuracy_comparisons.csv). All numerical claims use the current exported CSVs, without mixing historical evaluation protocols.
