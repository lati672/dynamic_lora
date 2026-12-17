# Dynamic LoRA 研究路线与实验清单

更新于 2026-12-18（悉尼）。对应 CoC《Bridging Continual Learning and Unlearning in Large Language Models via Modular Parameter Subspaces》。

| 研究阶段 | 核心问题 | 对应实验 | 当前进度 |
|---|---|---|---|
| Research 1 | 模块化参数能否减轻灾难性遗忘？ | V1、A、B、C | 六任务三种子基线、容量和顺序对照已完成 |
| Research 2 | 哪些子空间响应真正导致任务干扰？如何控制？ | D、E | E-D1.2 O1 及边界分析完成。建议补齐另外两个种子的 QQP 前基线，暂缓双段 O2、E-D2 与训练 |
| Research 3 | 能否定向遗忘某个任务，同时保护其他任务？ | F、G | 已有 DPO 代码，待核验后开展选择性遗忘与交错请求实验 |

**下一项工作（建议，未启动）**　[置信度和边界分析](experiments/continual_v4_ed12_margin_20261218/results/REPORT_MARGIN_ZH_EN.md)显示，修复和收益回退都集中在输出分类边界附近。建议仅补 seed 42、44 在 O1、O2 学习 QQP 前的 MNLI 预测，共 4 组。复用 E-C 全层关闭与完整模型输出，检查干预是否倾向恢复旧答案及何时损害新收益。继续留出独立确认集。

## Research 1 · 模块化参数与灾难性遗忘

- [x] [V1 六任务基线](experiments/continual_v1_20261215/reports/REPORT_V1_ZH_EN.md)　O1 中，Stacked 32 比 Single 32 习得后遗忘少 3.25 pp、最终准确率高 2.13 pp。额外 ΔW 正交项仅使遗忘减少 0.005 pp，三种子方向不一致。
- [x] [A、B、C 能力保持、容量和任务顺序](experiments/continual_v2_20261216/results/REPORT_ABC_ZH_EN.md)　与最终适配器容量相同的 Single 192 相比，无正交 Stacked 32 在 O1 / O2 的遗忘少 2.14 / 1.91 pp，最终准确率差为 +0.53 / −0.06 pp。逐阶段可训练容量和算力仍不同。须分开报告旧任务保护和新任务习得。

**共同口径**　沿用 [v1 协议](experiments/continual_v1_20261215/PROTOCOL.md)与 [v2 协议](experiments/continual_v2_20261216/PROTOCOL.md)。O1 为 MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER，O2 交换 QQP 和 WinoGrande。固定模型 revision、data seed 42、独立任务头、FP32 分类评估。主表使用累计全部适配器。每个顺序内按训练 seed 42/43/44 配对，列出原值、差值和均值 ± 样本标准差，顺序分报。层、token、任务或两种顺序都不当作额外种子。pp 指百分点。

## Research 2 · 子空间响应与任务干扰

**D 的结论**　[中英文报告](experiments/continual_v3_20261217/results/REPORT_D_ZH_EN.md)与[复核统计](experiments/continual_v3_20261217/results/audit.json)已归档。悉尼时间 12 月 17 日 22:17:12 正常结束，前 43 项加续跑 903 项，共 946/946。按作业类别为 325 项核心与 621 项扩展，协议标注的第 326 项已属于阶段 PPL。保留原始协议及中断记录。

**方向选择未通过筛选。** 在 O1 / O2，去残差相对 full 恢复 MNLI 3.53 / 2.83 pp，代价是 QQP 下降 10.63 / 12.43 pp。O1 未胜过匹配随机方向，O2 未胜过等幅缩放。先在种子内平均三个随机方向后，O2 对随机方向的差值变号。局部 q 或 v 的 QQP 均值未下降，但仍未稳定胜过匹配随机方向。这是 E 先查局部强度曲线的依据。

### D1 · 行为变化与各层响应

- [x] **排查第 44 项的准确率差异**　O1 无正交 Stacked、seed 43、学完 SIQA 后评估 MNLI。用[两条评估路径](experiments/diagnose_mnli_20261217/replay.py)复算，batch 8 均为 795/1,000。保持输入、权重和 padding 不变，[逐条评估](experiments/diagnose_mnli_20261217/isolate.py)得到 794/1,000，仅源索引 5900 翻转。原始记录无逐样本预测，不能据此认定当时翻转的样本身份。
- [x] **续跑前**　[续跑程序](experiments/continual_v3_resume44_20261217/resume.py)单独记录历史 79.4% 和重载 79.5%。仅该评估格允许使用已核实的重载基线，要求 1,000 条样本的 logits、索引、标签全部匹配。其他评估格沿用严格校验。继承 3,079 秒已用时间，排除中断等待。

- [x] **预检**　O1、seed 42、无正交 Stacked。固定 64 条 MNLI 样本的 hook、投影和重载检查通过。复算全部 1,000 条的原始准确率为 84.1% 和 77.6%。130 个冻结张量一致，关闭新增 QQP 模块后旧头预测全部恢复，logits 最大绝对偏差为 0。
- [x] **比较窗口与行为参照**　QQP 加入时 MNLI 在 O1 第 1→2、O2 第 4→5 阶段分别变化 −3.33 / −2.53 pp。O2 第 2 阶段加入 WinoGrande 时仅下降 0.10 pp，仍改变 28/1,000 个预测。另查最后加入 FEVER 的影响。见[逐条件表](experiments/continual_v3_20261217/results/summary/behavior.csv)和[分任务记录](experiments/continual_v2_20261216/results/task_breakdown.csv)。
- [x] **覆盖与分解**　135 次 Stacked、180 次 Single 任务对和 561 项干预扩展。按[冻结协议](experiments/continual_v3_20261217/PROTOCOL.md)核对 17,280 行分解统计、有效 token 和末 token、RMS、能量交叉项和关闭新模块后的恢复。所有 135 次关闭测试的最大 logit 差均为 0。
- [x] **功能对照与判断**　核对 876 份逐样本记录、3,099 行条件统计，对照旧任务 NLL、KL、正误翻转与新任务准确率代价。已生成[配对表](experiments/continual_v3_20261217/results/summary/paired_controls.csv)和[热图](experiments/continual_v3_20261217/results/summary/heatmap.svg)。筛选未通过，保留负结果。

### D2 · 换序后的语言建模能力

- [x] 补齐 O2 九个最终检查点、O1 回归和 60 项阶段评估。逐文档复算全部 70 份评分。固定 Dolma 探针 1,000 篇、373,754 个预测 token，PPL 为 token 加权 NLL 的指数。原始训练文档互斥性仍未完全核实。
- [x] [配对结果](experiments/continual_v3_20261217/results/summary/ppl_paired.csv)　O1 / O2 中，Single 192 相对 Stacked 32 的 PPL 高 18.81% / 21.62%，Stacked 32 相对 Single 32 高 1.99% / 2.71%。

### E · 先检验局部干预，再决定训练投入

- [x] **留出与预检**　[划分清单](experiments/continual_v4_20261217/evidence/splits.json)为 MNLI、QQP 各保留 1,000 条开发样本和 1,000 条确认样本，排除原样本重叠。两种顺序、三种子共 12 个阶段检查点已核验。seed 42 两个顺序共 82 个小样本条件已通过[远端预检](experiments/continual_v4_20261217/evidence/preflight.json)，没有评估开发集或确认集。
- [x] **E0–E4 梯度预检**　[梯度记录](experiments/continual_v4_20261217/evidence/gradient_probe.json)已验证旧模块冻结、无历史惩罚为零和非零 QQP 更新上的独立梯度路径。末 token 方案秩不足，E3 改用每条样本的有效 token 平均输入构建 32 维基。统一系数 0.03 下 E1 与 E2–E4 相对 CE 的梯度量级相差约 32 倍，正式训练前要用多个批次校准。此次未更新权重。
- [x] **E 开发集执行**　用[独立入口](experiments/continual_v4_20261217/pilot.py)测试 q、v 各四档强度。比较旧 A 方向、逐档匹配 RMS 的缩放、三个匹配随机方向的均值。指定 O1 选择、O2 原样验证。82 项已在远端完成，汇总导入冲突已修复并复核。
- [x] **解读 E 筛选结果**　[本地复算](experiments/continual_v4_20261217/results/audit.json)已核对全部 101 个文件。O1 无合格候选，未进行正式迁移验证。V 100% 是唯一同时满足两项准确率要求的设置，O1 / O2 的 MNLI 分别恢复 1.3 / 1.5 pp，QQP 变化 +0.4 / +0.3 pp。匹配随机均值的 MNLI NLL 仍低 0.000536 / 0.000503。O2 仅作描述。
- [x] **探索 V 更新幅度**　[8 项均完成](experiments/continual_v4_vscale_20261218/results/comparison.csv)，已同步原始预测并逐项复核。seed 42 下，关闭新增 QQP 的 V 更新使 MNLI 提高 1.5 / 1.4 pp，QQP 提高 0.4 / 0.4 pp。O2 的 QQP NLL 增加 0.003424，不能据此推断训练期删除 V 也有效。
- [x] **E-B 检查其他旧任务**　O2、seed 42、学完 QQP 后的[九组结果](experiments/continual_v4_ebc_20261218/results/B_verified.csv)已同步复核。0% / 10% 相对 full，SST-2 均提高 0.92 pp，SIQA 变化 0 / −0.10 pp，WinoGrande 下降 0.50 / 0.70 pp。六项 NLL 均改善。只有 WinoGrande 10% 超出[预设容忍度](experiments/continual_v4_ebc_20261218/PROTOCOL.md)。
- [x] **E-B2 选项互换检查**　[三组已同步并复算](experiments/continual_v4_eb2_20261218/results/paired_summary.csv)。按 100% / 0% / 10% 排列，交换后准确率为 45.1% / 45.1% / 45.2%，两序均值为 49.70% / 49.45% / 49.40%，同一答案的选择比例为 31.8% / 29.5% / 28.8%。保留原 E-B 暂停记录。
- [x] **WinoGrande 跨种子复核**　[新增 12 组已同步并独立复算](experiments/continual_v4_wino_seeds_20261218/results/audit.json)。末尾路径校验错误已修复。新增两种子均未触发原规则。三种子 0% / 10% 两序平均准确率变化 +0.08 / +0.13 pp，一致率变化 −0.77 / −0.93 pp。保留 seed 42 的原始暂停记录。
- [x] **E-C 跨种子验证**　[24 组新评估](experiments/continual_v4_ec_20261218/results/by_seed.csv)已同步。0% 主分析中三种子 O1 / O2 的 MNLI 平均提高 0.87 / 1.63 pp，QQP 平均下降 0.73 / 0.13 pp。0% 与 10% 在新增四个组合中均仅 seed 44 的 O2 同时通过两项标准。保留逐种子结果，不能只看均值。
- [x] **补齐温和缩放对照**　[新增 16 组已同步复算](experiments/continual_v4_v25_50_20261218/results/audit.json)。全部 6 个种子与顺序组合中，0%、10%、25%、50% 分别有 3、3、3、1 个同时达标。开发集五折阈值诊断未稳定化解 QQP 冲突，保留原判据。
- [x] **E-D1 单层段干预预检**　[32 组已复算](experiments/continual_v4_ed1_20261218/results/criteria.csv)。O1 最多提高 MNLI 0.2 pp。O2 的 0–3、8–11 层达到绝对目标，但 MNLI 低于匹配对照。4–7 层两任务均优于对照，QQP 仍比预算多错 1 题。无合格候选。
- [x] **E-D1.1 检查 QQP 前后的 MNLI**　[两组已同步并复算](experiments/continual_v4_ed11_20261218/results/transitions.csv)。O1 82.3% → 80.5%，O2 81.0% → 78.4%。O1 中全层关闭修复了 51 道遗忘题中的 16 道，其中 9 道未被任何单段修复，同时抵消 12 道新增正确答案。O1 的遗忘区间触及零，结果用于诊断。
- [x] **E-D1.2 O1 双层段预检**　seed 43 的 [24 组已同步复算](experiments/continual_v4_ed12_20261218/results/criteria.csv)。要求 MNLI ≥ 81.5%、QQP ≥ 85.3%，两任务相对匹配对照均不下降且至少一项提高。P1 和 P6 满足对照条件，但准确率分别为 81.0% / 84.7% 和 80.6% / 85.7%。六种组合均未达到 MNLI 门槛，未启动 O2。
- [x] **E-D1.2 离线分析**　P1 改判 28 题，其中 26 题回到 QQP 前的类别，含 9 道回退到原错误答案的题。六对双段干预的[单阈值回放](experiments/continual_v4_ed12_margin_20261218/results/gate_bounds.csv)在 QQP 预算内至多让 MNLI 净增 7 题，未达到 10 题。
- [ ] **跨种子复核修复与回退**　核实 seed 42、44 的 O1 第 1 阶段、O2 第 4 阶段检查点及开发集一致性，补齐 4 组学习 QQP 前的 MNLI 评估。按种子和顺序分开报告全层关闭后的修复率、收益回退率、回到原类别比例和各组干预前边界距离，不在开发集继续筛选单阈值。
- [ ] **E-D2 暂缓**　没有单段或双段满足原条件，不启动 64 组跨种子验证。若后续有可复核候选，先固定方案并检查激活扰动 RMS，再考虑 seed 42、44。
- [ ] **单独检查 SIQA 阶段的位置偏好**　[历史记录](experiments/continual_v4_wino_seeds_20261218/results/seed44_history.csv)显示，O2 seed 44 在 SST-2、SIQA、QQP 阶段后分别有 565、999、999 道原顺序题选第二项。先比较 SIQA 前后的双顺序表现，再测试停用新增 SIQA 适配器能否恢复答案一致率。

- [ ] **训练前**　核对 CoC 第 22、41 页与代码的归一化、作用层和调度。保留 V1/V2。训练器须恢复 dropout、验证初始化和冻结梯度，复现 E0/E1，再决定是否运行 E2–E4。硬投影和训练正则分开报告。

#### E0–E4 · 暂缓，保留原有条件性训练设计

- [ ] **最小训练对照**　从相同的 O1 MNLI 检查点分叉，只训练 QQP。先用 seed 42 验证预算、数据和梯度。所有分支使用相同初始化、样本顺序、rank/alpha 32/32、batch 8、4 epochs、LR 5e−5 和训练步数。关闭旧模块梯度，所有模块参与前向。

| 分支 | 干预 | 用途 |
|---|---|---|
| E0 | 无约束 | 验证与已有无正交基线一致 |
| E1 | ΔW 的 Frobenius 余弦平方，沿用 0.03 线性调度 | 复核六任务旧方法 |
| E2 | 对旧 A 与新 A 的行空间重叠加惩罚 | 检验 CoC 的参数约束 |
| E3 | 用旧任务各样本有效 token 均值矩阵的前 32 个右奇异向量替换 E2 的旧参数方向 | 比较同维度下输入覆盖与行为保护 |
| E4 | 固定同维随机正交基，使用 E3 的损失 | 检验收益是否来自方向选择 |

- [ ] **公平比较**　E2–E4 仅改变冻结正交基 Q 的来源。建议统一惩罚为 ‖A_new Q‖²_F / (‖A_new‖²_F + ε)，按层和投影等权平均。此为受控比较，另注明与 CoC 原始损失的差异。两任务窗口每个投影取相同维数，最多 32 维，多任务时冻结相同总维数上限并报告实际秩。E3 每旧任务固定 256 条训练样本建基，按任务等权，不读评估输入。各分支记录旧数据访问量、额外计算与基存储。硬投影单列为 D1 诊断。
- [ ] **选参与留出**　保持 v1 原训练和评估样本不变。复用开发集。训练确认样本须与选参及已使用的确认样本互斥，保存源索引及文本哈希。先用训练批次校准不同损失的梯度尺度，再用 seed 42 和相同开发集试验预算选择 λ。冻结配置后才开启确认集，单列种子 43、44 的结果。
- [ ] **扩展条件**　先复现 E0/E1。新方法投入六任务训练的建议筛选线为相对 E0 的 MNLI 遗忘减少至少 1 pp、QQP 习得下降不超过 0.5 pp，且优于随机基。按开发集筛选后，仅将通过的主方法和必要对照扩至 O1 三种子，再独立验证 O2。旧评估集已用于发现问题，确认性结论另留未参与选参的样本。报告两种遗忘、BWT、习得、最终准确率、PPL、耗时、显存和存储。若筛选失败，记录取舍，暂停扩大训练。

## Research 3 · 定向遗忘与保留任务保护（F、G）

- [ ] **F0　检查残差正则是否退化**　[当前实现](core/retain_regularization.py)用遗忘模块自身 A 的行空间构造投影。精确投影下 A(I−P_A)=0，因此 BA(I−P_A)x 恒为零。先用非零更新核对 ridge 为 0 和默认值时的损失、梯度及数值误差。改用冻结的保留任务子空间 Pᵣ，并与直接惩罚 ‖ΔWᵤxᵣ‖ 比较。显式维护全部仍需保留的任务，包含目标任务之后学习的任务。
- [ ] **F1　复核 CoC 第 31、43、47 页**　先用原三任务生成式分类路径，从同一个 AG News、Yelp、DBpedia 学习后模型分别发起独立遗忘请求。优先遗忘 AG News、保留 Yelp 与 DBpedia，再以遗忘 Yelp 作对照。先核实原权重与数据能否恢复，否则标为新基线。比较不更新、DPO、DPO 加 A 正交、再加冻结残差约束，以及用全响应约束替换残差项。显式关闭无关损失，匹配样本、步数和遗忘强度。与六任务分类头结果分表。
- [ ] **F2　验收选择性**　固定目标集、保留集和一般能力探针。加入跳过目标任务重训的参考，在相近目标遗忘程度下比较各保留任务准确率、真类 NLL、预测漂移、无效输出率、Dolma PPL 与代价。分别报告训练样本和未见样本，检查再学习速度。目标准确率下降或停用模块均不足以证明知识已删除。
- [ ] **G　交错请求流**　F 的加载、评估与保留集检查通过后，试跑学习 A → 学习 B → 遗忘 A → 学习 C → 遗忘 B。每步记录应保留和已遗忘集合、旧知识回升以及新任务习得，按当前保留集合构建重训参考。先小样本单种子，验证后再固定三种子与第二条请求顺序。

## 前期检查清单与仍待核实的事项

已完成项以 [v1 汇总](experiments/continual_v1_20261215/three_seed_results/SUMMARY.md)、[v2 审计](experiments/continual_v2_20261216/results/audit.json)和[历史盘点](experiments/continual_v1_20261215/historical_inventory.csv)为依据。保留旧清单便于追踪。

### 主实验与评估协议

- [x] 盘点现有六任务结果、配置、代码版本、checkpoint 和日志，标记可核算、待恢复、待复跑与待解释项。
  - 验收：建立结果清单，每个结果能追溯来源，缺失材料有明确记录。
- [x] 固定主模型及 revision、数据版本和样本划分；继续采用 MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER。
  - 验收：保存统一配置和样本 ID／hash；各方法使用相同数据。AG News／Yelp／DBPedia 保留用于快速调试。
- [x] 明确实验为任务已知、独立分类头的 continual learning 改编设置。
  - 验收：说明与原 intruder 论文在模型、LoRA 更新／合并方式和分类头评估上的区别，不直接比较论文分数。
- [x] 主评估统一为 all-adapters；将 fixed_gates／task-prefix 结果单独标注与归档。
  - 验收：每个节点的旧任务均使用该节点累计全部 adapter；主表不混入依靠前缀隔离得到的零遗忘结果。

### 关键对照

- [x] 对比 single LoRA、stacked LoRA 无正交、stacked LoRA 有正交，保留 Full FT 为参考。
  - 验收：两种 stacked 分支仅改变正交项；数据、rank、alpha、优化预算和评估协议一致，配置差异可查。
- [x] 分开评估最终参数容量对照与正交消融。仍未匹配逐阶段可训练容量和算力。
  - 验收：报告每阶段可训练参数、累计 adapter 参数与存储量；如需声称容量之外的优势，再补容量匹配对照。
- [x] 导出逐阶段准确率矩阵、任务习得表现、最终平均准确率、遗忘与 BWT。
  - 验收：公式明确；“习得后减最终”与“历史最佳减最终”的遗忘定义分别命名，避免混用。
- [x] 为核心分支补齐同数据划分下的 3 个训练随机种子。
  - 验收：报告均值与离散程度；区分训练随机性与重新抽样数据的影响，不扩展到所有 sweep 组合。
- [x] 增加 O2 任务顺序，覆盖 Single 32、Single 192 和无正交 Stacked 32。
  - 验收：主要对照共享顺序，单独报告顺序敏感性，不把顺序与 seed 效应混合解释。

### 能力保持、成本与诊断

- [x] 完成 O1 四个原分支逐阶段和 Single 192 最终模型的固定 Dolma 探针评分。
- [ ] 查证 Dolma 原始文档身份与排除关系，O2 评分见 D2。互斥未证实前不宣称 held-out。
  - 验收：明确与 Dolma 训练数据的排除关系，各方法共享缓存，token 加权口径一致。
- [x] 记录训练／评估耗时、峰值显存、硬件、dtype 与训练步数。
  - 验收：比较模型效果时同时提供资源与参数成本。
- [x] 分析 O1、O2 中旧任务保留和语言建模能力保留的取舍，见 D2。
  - 验收：联合呈现分类与 Dolma 指标，核实 stacked 分类平均较好而 single PPL 较好的观察是否跨种子成立。
- [ ] 让 intruder／谱分析围绕已确认的干扰现象展开。
  - 验收：明确诊断问题、阈值与分析范围；不把相关性或零计数直接解释为因果结论。
- [ ] 阅读 O-LoRA、GainLoRA 和原 intruder 论文，核对协议并判断下一项方法基线。
  - 验收：整理简短差异表，当前正交实现不直接标成正式 O-LoRA 复现。

## 后续候选：当前不扩张

- [ ] **低优先级 · 在更大规模模型上复核核心结论**　待当前模型的实验结果稳定后，考虑选用更大的基座模型，沿用相同的数据划分和评估协议，检验任务干扰模式与 LoRA 干预效果能否跨模型规模复现，并记录显存、耗时和成本。
- [ ] 主实验结论稳定后，考虑增加 O-LoRA 文献中的 DBPedia → Amazon → Yahoo → AG News 顺序作为第二套验证，核对精确数据变体、提示和抽样协议。
- [ ] 若研究范围转向持续指令学习，再评估 TRACE 的适配成本。
- [ ] 交错 learning–unlearning 见 F、G。迁移至问答任务时再评估 TOFU 及其评估方案。

参考：[总计划](WORK_PLAN.md)、[benchmark 文献与当前建议](BENCHMARK_REVIEW.md)。此前第一阶段细案中的立即 unlearning 工作按当前优先级后移。
