# V2 · A–C · 容量、顺序与语言建模 | Capacity, task order and language modelling

[中文](#zh) · [English](#en) · [V1](../../continual_v1_20261215/reports/REPORT_V1_ZH_EN.md) · [D1–D2](../../continual_v3_20261217/results/REPORT_D_ZH_EN.md)

本版保留 [A、B、C 中文原报告](SUMMARY.md)并补入对应英文。原文中待测的 O2 困惑度和后续干预结果现已收录在 D 报告中。

This edition pairs the original Chinese report with its English translation. Experiment D now provides O2 perplexity and the follow-up interventions.

<a id="zh"></a>

## 中文报告

2026 年 12 月 17 日悉尼时间 00:58:59，B、C 训练队列正常退出。00:59:18，自动汇总完成。[实验协议](../PROTOCOL.md)和[运行核验](audit.json)随结果保存。

**主要发现**　当两种方法最终都保留约 8,336 万个适配器参数时，无正交 Stacked 32 在两个顺序的每个种子上都比 Single 192 少遗忘。不过，Single 192 刚学完各任务时往往表现更好。换序后，两个效应几乎抵消，最终准确率只差 0.06 个百分点。

### 设计与统计口径

训练种子 42、43、44，数据 seed 固定为 42。每个顺序单独报告均值 ± 样本标准差（ddof=1）。同一种子内先计算方法差，再跨种子汇总。未做显著性或等效性检验。任务已知、各有独立分类头，Stacked 使用该阶段所有适配器。文中的 Stacked 默认指无正交分支。

- O1 按 MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER 训练。A 复用 v1 的四分支，B 新训 Single 192。
- O2 按 MNLI → WinoGrande → SST-2 → SIQA → QQP → FEVER 训练。C 运行三个分支。每个方法、种子的 MNLI 首阶段准确率均与 O1 一致。
- 最终准确率对六任务等权。习得取每个任务刚学完的准确率，再对六任务等权平均。遗忘 F 取前五个任务的习得减最终，最佳遗忘取历次最高减最终，BWT = −F。后三项单位均为百分点（pp）。准确率和遗忘来自[24 组逐种子记录](all_metrics.csv)，包括复用的 12 组 v1 结果。

### 分类表现

| 顺序 | 方法 | 习得 % | 最终 % | F ↓ | 最佳遗忘 ↓ | BWT ↑ |
|---|---|---:|---:|---:|---:|---:|
| O1 | Full FT | 77.65 ± 0.31 | 73.27 ± 2.30 | 5.26 ± 2.97 | 5.28 ± 2.95 | −5.26 ± 2.97 |
| O1 | Single 32 | 77.33 ± 0.87 | 72.16 ± 0.91 | 6.20 ± 1.72 | 6.20 ± 1.72 | −6.20 ± 1.72 |
| O1 | Single 192 | 78.01 ± 0.22 | 73.77 ± 0.41 | 5.09 ± 0.26 | 5.12 ± 0.30 | −5.09 ± 0.26 |
| O1 | Stacked 32 | 76.75 ± 1.08 | 74.30 ± 0.44 | 2.95 ± 0.80 | 3.13 ± 0.69 | −2.95 ± 0.80 |
| O1 | Stacked 32 有正交 | 76.88 ± 1.09 | 74.43 ± 0.21 | 2.94 ± 1.06 | 3.04 ± 1.01 | −2.94 ± 1.06 |
| O2 | Single 32 | 75.51 ± 0.44 | 71.24 ± 1.19 | 5.13 ± 1.15 | 5.37 ± 1.37 | −5.13 ± 1.15 |
| O2 | Single 192 | 77.44 ± 0.47 | 72.93 ± 1.03 | 5.41 ± 0.68 | 5.43 ± 0.65 | −5.41 ± 0.68 |
| O2 | Stacked 32 | 75.79 ± 0.30 | 72.88 ± 1.28 | 3.49 ± 1.17 | 3.78 ± 1.45 | −3.49 ± 1.17 |

### A 和 B 的语言建模评估

同一固定 Dolma 探针共 1,000 篇，373,754 个有效预测 token。每个模型先按 token 加权计算 NLL，再取指数得 PPL。表中 PPL 是三个种子各自 PPL 的均值，越低越好。O2 未测 PPL。

| O1 模型 | NLL（nats/token） | PPL |
|---|---:|---:|
| 共享基座，单次 | 3.0094 | 20.27 |
| Full FT | 3.6821 ± 0.0472 | 39.76 ± 1.86 |
| Single 32 | 3.1174 ± 0.0168 | 22.59 ± 0.38 |
| Single 192 | 3.3080 ± 0.0569 | 27.36 ± 1.58 |
| Stacked 32 | 3.1371 ± 0.0092 | 23.04 ± 0.21 |
| Stacked 32 有正交 | 3.1368 ± 0.0083 | 23.03 ± 0.19 |

- **A 的主比较**　Stacked 相对 Single 32 的 NLL 增加 0.0196 ± 0.0154，PPL 分别高 1.07%、1.08%、3.81%，均值 +1.99% ± 1.58%。仅 seed 44 越过预设的 2% 关注线，三个种子都超过 1%，均未超过 5%。不能由平均值低于 2% 推断等效。两个 Stacked 分支的配对 PPL 相对差为 −0.03% ± 0.30%，没有观察到一致的正交收益。
- **阶段定位**　Stacked 与 Single 32 在 MNLI 后 PPL 均为 21.19。FEVER 阶段两者的平均 NLL 分别增加 0.0481 和 0.0381，该阶段贡献了最终方法间 NLL 差约一半。Full FT 最大单阶段升幅出现在 WinoGrande 后，PPL 从 26.16 增至 34.20。这里只定位发生变化的阶段，尚未证明任务本身是原因。[逐阶段结果](summary/A_stage_stats.csv)
- **B 的容量代价**　Single 从 rank 32 提到 192，O1 分类最终平均提升 1.61 pp，遗忘平均减少 1.11 pp，但逐种子配对 PPL 平均升高 21.14% ± 7.36%。相对 Stacked，Single 192 的 PPL 也高 18.81% ± 7.92%。B 只测了最终模型，不能据此定位 Single 192 的退化发生在哪个阶段。
- **语料限制**　重建 20,000 篇继续训练文档得到 7,916,148 个预测 token，原记录为 7,826,740。探针与重建集合按 ID 和文本哈希排重，无法确认与原始全部训练文档互斥。结论限于这份固定探针。[缓存清单](dolma/cache_manifest.json)

### B 和 C 的容量与顺序对照

下表中“少遗忘”按 Single 的 F 减 Stacked 的 F 计算，正值有利于 Stacked。最终准确率差按 Stacked 减 Single 计算。[逐种子配对值](paired_classification.csv)采用统一的左减右方向，因此其 forgetting 列符号相反。

| 对照 | O1 少遗忘 pp | O2 少遗忘 pp | O1 最终准确率差 pp | O2 最终准确率差 pp |
|---|---:|---:|---:|---:|
| Single 32 | 3.25 ± 1.65 | 1.63 ± 0.18 | +2.13 ± 0.71 | +1.64 ± 0.60 |
| Single 192 | 2.14 ± 0.60 | 1.91 ± 1.01 | +0.53 ± 0.67 | −0.06 ± 1.07 |

B 的容量匹配对照三次少遗忘 1.46、2.42、2.55 pp，达到预设条件，因此 C 增加 Single 192。换序后三次为 1.06、3.03、1.64 pp。保留优势相对 Single 192 改变 −0.23 ± 0.77 pp，相对 Single 32 改变 −1.62 ± 1.82 pp。相同种子的两种顺序是配对观察，不能算六个独立种子。

**为什么更少遗忘却几乎打平**　最终平均 = 习得平均 − 5F/6。O2 中 Stacked 比 Single 192 的习得平均低 1.65 pp，少遗忘带来约 1.59 pp 的补偿，合计 −0.06 pp。这种收支关系描述分数来源。两种模型只匹配最终适配器容量，Single 192 从首阶段起就能更新约六倍的适配器参数，参数隔离的独立因果效应仍待验证。

**任务层面的差异**　MNLI 的首阶段表现接近。O2 中 Stacked 最终为 76.43%，Single 192 为 70.03%，习得后分别下降 6.70 和 13.23 pp。WinoGrande 从第五位提前到第二位后，Single 32、Single 192、Stacked 的习得准确率从 60.17%、62.27%、57.50% 降至 52.53%、58.17%、54.03%。当前数据不支持“提前即可改善习得”。由于任务位置、前序内容和阶段随机数同时改变，无法单独归因于位置。[逐任务分解](task_breakdown.csv)

### 资源与运行核验

B 三次分类训练与评估合计 2.05 小时，C 九次合计 8.72 小时，新增检查点约 7.70 GiB。此处按分支墙钟时间累计，另有 Dolma 评分和预检耗时。O2 的 Single 32、Single 192、Stacked 每种子分别耗时 38.81、39.81、95.87 分钟，训练峰值分配显存分别为 7.30、7.73、8.47 GiB。Stacked 耗时约为 Single 192 的 2.41 倍。Full FT 采用较少训练轮次，成本不直接可比。

三个 Supervisor 服务均退出码 0。16 份正式运行日志未检出错误，记录了 Triton 默认浮点融合配置提示。首次建库缺少 HTTP 依赖的问题在正式评分前已修复。B、C 新增 12 组训练、288,000 次优化更新、72 个检查点，核查了文件、元数据及训练时重载记录。252 个新增分类评估格完整，已与 v1 的 252 格合并复算。A 的 73 组及 B 的 3 组探针评分均从逐文档记录重新核算了 NLL 和 PPL。

**建议**　下一步先对 O2 的 9 个最终模型复用原探针，确认 Single 192 的语言建模代价能否跨顺序复现。随后可用已有 MNLI 与 WinoGrande 检查点分析预测变化，分别追踪旧任务保留和新任务习得。当前尚未启动这些追加实验。

---

<a id="en"></a>

## English report

The B and C training queue finished at 00:58:59 Sydney time on 17 December 2026. Aggregation finished at 00:59:18. See the [protocol](../PROTOCOL.md) and [run audit](audit.json).

**Main finding.** With approximately 83.36 million final adapter parameters each, Stacked 32 without orthogonal regularisation forgot less than Single 192 in every seed under both orders. Single 192 generally performed better immediately after learning each task. Under the second order these effects nearly cancelled, leaving a 0.06 percentage point gap in final accuracy.

### Design and estimands

Training seeds were 42, 43 and 44, with data seed 42 fixed. Each order is summarised separately as mean ± sample standard deviation. Differences are computed within seed before averaging. No significance or equivalence tests were performed. Task identity was available to choose a separate classification head. All accumulated adapters were active. Unless specified, Stacked denotes the unregularised branch.

- O1 followed MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER. A reused the four v1 branches. B trained Single 192.
- O2 followed MNLI → WinoGrande → SST-2 → SIQA → QQP → FEVER. C trained three branches. For each method and seed, first-stage MNLI accuracy matched O1.
- Final accuracy weights the six tasks equally. Acquisition averages accuracy as each task is first learned. Forgetting F averages initial minus final accuracy over the first five tasks. Best-based forgetting uses the highest historical accuracy in place of the initial score. BWT equals −F. These last three measures are in percentage points (pp). The [24 runs](all_metrics.csv) include the 12 v1 runs.

### Classification results

| Order | Method | Acquisition % | Final % | F ↓ | Best-based F ↓ | BWT ↑ |
|---|---|---:|---:|---:|---:|---:|
| O1 | Full FT | 77.65 ± 0.31 | 73.27 ± 2.30 | 5.26 ± 2.97 | 5.28 ± 2.95 | −5.26 ± 2.97 |
| O1 | Single 32 | 77.33 ± 0.87 | 72.16 ± 0.91 | 6.20 ± 1.72 | 6.20 ± 1.72 | −6.20 ± 1.72 |
| O1 | Single 192 | 78.01 ± 0.22 | 73.77 ± 0.41 | 5.09 ± 0.26 | 5.12 ± 0.30 | −5.09 ± 0.26 |
| O1 | Stacked 32 | 76.75 ± 1.08 | 74.30 ± 0.44 | 2.95 ± 0.80 | 3.13 ± 0.69 | −2.95 ± 0.80 |
| O1 | Stacked 32 + orth. | 76.88 ± 1.09 | 74.43 ± 0.21 | 2.94 ± 1.06 | 3.04 ± 1.01 | −2.94 ± 1.06 |
| O2 | Single 32 | 75.51 ± 0.44 | 71.24 ± 1.19 | 5.13 ± 1.15 | 5.37 ± 1.37 | −5.13 ± 1.15 |
| O2 | Single 192 | 77.44 ± 0.47 | 72.93 ± 1.03 | 5.41 ± 0.68 | 5.43 ± 0.65 | −5.41 ± 0.68 |
| O2 | Stacked 32 | 75.79 ± 0.30 | 72.88 ± 1.28 | 3.49 ± 1.17 | 3.78 ± 1.45 | −3.49 ± 1.17 |

### Language modelling in A and B

The fixed Dolma probe contained 1,000 documents and 373,754 predicted tokens. For each checkpoint, perplexity (PPL) is the exponential of token-weighted negative log-likelihood (NLL). The table averages PPL across seeds. Lower is better. At this stage O2 had no PPL measurements.

| O1 model | NLL (nats/token) | PPL |
|---|---:|---:|
| Shared base, one evaluation | 3.0094 | 20.27 |
| Full FT | 3.6821 ± 0.0472 | 39.76 ± 1.86 |
| Single 32 | 3.1174 ± 0.0168 | 22.59 ± 0.38 |
| Single 192 | 3.3080 ± 0.0569 | 27.36 ± 1.58 |
| Stacked 32 | 3.1371 ± 0.0092 | 23.04 ± 0.21 |
| Stacked 32 + orth. | 3.1368 ± 0.0083 | 23.03 ± 0.19 |

- **Primary comparison in A.** Stacked raised NLL by 0.0196 ± 0.0154 relative to Single 32. The paired PPL increases were 1.07%, 1.08% and 3.81%, averaging 1.99% ± 1.58%. Only seed 44 crossed the prespecified 2% threshold for further attention. All exceeded 1% and none exceeded 5%. A mean below 2% does not establish equivalence. The paired PPL difference between the two Stacked branches was −0.03% ± 0.30%, with no consistent benefit from regularisation.
- **Stage effects.** Both Stacked and Single 32 reached 21.19 PPL after MNLI. At FEVER, mean NLL rose by 0.0481 and 0.0381 respectively. The difference accounts for about half their final NLL gap. Full FT showed its largest increase after WinoGrande, from 26.16 to 34.20 PPL. The [stage measurements](summary/A_stage_stats.csv) locate the changes but cannot isolate the effect of task identity.
- **Capacity cost in B.** Raising Single from rank 32 to 192 improved final accuracy by 1.61 pp and reduced forgetting by 1.11 pp in O1. Paired PPL rose by 21.14% ± 7.36%. Compared with Stacked, Single 192 had 18.81% ± 7.92% higher PPL. B evaluated the final checkpoints only, so the onset of the increase was unknown.
- **Corpus limitation.** Reconstructing 20,000 continued-training documents yielded 7,916,148 predicted tokens, compared with the recorded 7,826,740. Document IDs and text hashes excluded overlaps with the reconstructed set. Disjointness from the original corpus remains unverified. Results refer to this [fixed probe](dolma/cache_manifest.json).

### Capacity and task order in B and C

Forgetting reduction equals F for Single minus F for Stacked. Positive values favour Stacked. Final accuracy differences use Stacked minus Single. The [per-seed file](paired_classification.csv) consistently uses left minus right, so its forgetting column has the opposite sign.

| Comparator | O1 F reduction (pp) | O2 F reduction (pp) | O1 final gap (pp) | O2 final gap (pp) |
|---|---:|---:|---:|---:|
| Single 32 | 3.25 ± 1.65 | 1.63 ± 0.18 | +2.13 ± 0.71 | +1.64 ± 0.60 |
| Single 192 | 2.14 ± 0.60 | 1.91 ± 1.01 | +0.53 ± 0.67 | −0.06 ± 1.07 |

Against Single 192 the O1 forgetting reductions were 1.46, 2.42 and 2.55 pp. This met the predefined condition for including Single 192 in C. The O2 reductions were 1.06, 3.03 and 1.64 pp. From O1 to O2 the retention advantage changed by −0.23 ± 0.77 pp against Single 192 and −1.62 ± 1.82 pp against Single 32. The two orders are paired within seed. There are three independent training seeds.

**Why final accuracy nearly tied.** Final mean accuracy equals mean acquisition minus 5F/6. In O2, Stacked acquired 1.65 pp less than Single 192 and regained about 1.59 pp through lower forgetting, leaving −0.06 pp overall. Only final adapter capacity was matched. Single 192 could update roughly six times as many adapter parameters from the first stage. The contribution of parameter isolation remains unresolved.

**Task-level findings.** The methods started with similar MNLI accuracy. In O2, Stacked finished at 76.43% on MNLI, 6.70 pp below acquisition. Single 192 finished at 70.03%, a 13.23 pp decline. Moving WinoGrande from fifth to second changed acquisition from 60.17%, 62.27% and 57.50% to 52.53%, 58.17% and 54.03% for Single 32, Single 192 and Stacked respectively. Position, preceding tasks and stage-specific random draws changed together. The [task breakdown](task_breakdown.csv) gives no evidence that earlier placement alone improves acquisition.

### Resources and verification

Classification training and evaluation took a combined 2.05 hours across the three B runs and 8.72 hours across the nine C runs. New checkpoints occupied about 7.70 GiB. These are summed branch times, excluding probe scoring and preflight checks. In O2, Single 32, Single 192 and Stacked took 38.81, 39.81 and 95.87 minutes per seed, with peak training allocations of 7.30, 7.73 and 8.47 GiB. Stacked took about 2.41 times as long as Single 192. Full FT used fewer epochs, limiting cost comparisons.

All three Supervisor services exited with code 0. The 16 formal logs contained no detected errors. They did record a Triton floating-point fusion notice. Missing HTTP dependencies were resolved before scoring. B and C added 12 runs, 288,000 optimiser updates and 72 checkpoints. Files, metadata and training-time reload records were checked. The 252 new classification cells were recomputed with the 252 v1 cells. NLL and PPL for all 73 A evaluations and three B evaluations were recalculated from document-level records.

**Recommendation at the time.** Evaluate all nine O2 final models on the same probe to test whether the language-modelling cost of Single 192 persists. Then examine MNLI and WinoGrande prediction changes to separate retention from acquisition. These follow-ups had not yet started when this report was written.
