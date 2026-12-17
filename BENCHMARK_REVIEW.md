# Benchmark 文献核查与调整建议

## 当前优先级更新（2026-12-15，用户明确）

当前重点是 **LoRA continual learning**。以下原先面向 unlearning 的 TOFU 主实验建议暂缓，不作为当前迁移要求。

- 继续用 MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER 做主实验；该顺序见 [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228)。原论文使用 RoBERTa、逐阶段合并重置 LoRA、评估时重训任务头；本项目模型、LoRA 策略及冻结旧头协议不同，应称改编设置，不直接比较分数。
- AG News／Yelp／DBPedia 用于快速调试。若后续需要对齐 O-LoRA 文献，可增加 DBPedia → Amazon → Yahoo → AG News 四任务顺序；精确数据变体、抽样、提示与评估需核对 [O-LoRA 附录](https://arxiv.org/html/2310.14152)。三任务现有组合不能直接称完整标准协议。
- [TRACE](https://arxiv.org/abs/2310.06762) 更适合后续研究持续指令学习及生成能力，当前不优先切换。
- [GainLoRA](https://arxiv.org/abs/2505.15424) 讨论新旧 LoRA 共同影响旧任务，适合作为方法设计与后续基线参考。
- 先补 all-adapters 协议下的 stacked 无正交消融、核心种子／顺序、逐阶段矩阵和预训练能力保持；同时报告累计 adapter 参数，区分容量收益和正交收益。
- `outputs/stacked_g1_focused_sweep/sweep_summary.csv` 使用 fixed_gates，代码为每个任务保存当时 adapter 列表；其零遗忘不能与 all-adapters 结果混合解释。

---

日期：2026-12-15。本文记录建议，不替代已定执行计划，也不表示新实验已实现或复现。

## 建议

保留已有分类实验作为工程验证与 continual-learning 背景；正式 learning–unlearning 主实验优先采用 TOFU 作者级知识组和显式交错请求。暂不同时引入 MUSE、WMDP 和新模型。

此前选择 AG News／Yelp／DBPedia 主要基于代码复用成本。文献核查后，它适合最小流程验证，但独立支撑“具体知识删除”的证据不足。尤其当前 DPO 主动偏好错误标签，分类失败不能等同于信息删除。

## 文献与对本项目的意义

1. [TOFU: A Task of Fictitious Unlearning for LLMs](https://arxiv.org/abs/2401.06121)，2024。
   - 200 名虚构作者，每名 20 个 QA；面向实体信息遗忘，包含保留与遗忘评估及 retain-only 参考。
   - 适合本项目定义可控的新知识组。固定模型改变或请求顺序后，应标为 TOFU-based 扩展，不直接比较原论文排名。
2. [MUSE: Machine Unlearning Six-Way Evaluation for Language Models](https://arxiv.org/abs/2407.06460)，2024／ICLR 2025。
   - 同时考察记忆、知识、隐私、保留能力、请求规模与连续请求。
   - 借鉴多维与连续评估；本阶段不复现完整 7B 设定。
3. [A Closer Look at Machine Unlearning for Large Language Models](https://arxiv.org/html/2410.08109v5)，ICLR 2025。
   - 包含 TOFU 连续遗忘和 LoRA 实验，关注生成内容、事实性与效用损失。
   - 连续删除不是交错学习–删除；本项目必须加入新知识学习后的再泄漏检查。
4. [Position: LLM Unlearning Benchmarks are Weak Measures of Progress](https://arxiv.org/abs/2410.02879)，2024 预印本／2025 工作。
   - 关联 forget 与 retain 的查询能暴露标准评估漏掉的问题。
   - 换 TOFU 后仍应加入改写、关联查询；注意查询本身不能提供待删除答案。
5. [OpenUnlearning: Accelerating LLM Unlearning via Unified Benchmarking of Methods and Metrics](https://arxiv.org/abs/2506.12618)，2025。
   - 统一多个 benchmark、方法与评估。
   - 优先参考作者维护的 [open-unlearning](https://github.com/locuslab/open-unlearning) 的数据、评估和模型配置，不照搬已停止维护的旧 TOFU 代码。
6. [A Unified Knowledge Management Framework for Continual Learning and Machine Unlearning in Large Language Models](https://www.mdpi.com/2078-2489/17/3/238)，2026。
   - 已有 TOFU 上 LoRA 交错学习／遗忘，以及正交投影相关设计；其六组新增／待删除数据共 120 QA。
   - 与研究方向直接相关；不能将“LoRA＋交错＋正交”本身作为新颖性。可借鉴任务流，但小规模结果不能代替多种子验证。
7. [FIT to Forget: Robust Continual Unlearning for Large Language Models](https://arxiv.org/abs/2601.21682)，2026 预印本。
   - 引入 PCH，研究连续删除与删除后恢复风险。
   - 提醒检查后续更新引发知识回流；本项目暂不扩到多类内容的大规模请求流。
8. [LACUNA: A Testbed for Evaluating Localization Precision for LLM Unlearning](https://arxiv.org/abs/2607.02513)，2026 预印本。
   - 通过定点注入研究参数定位，含 1B／7B OLMo-based 模型。
   - 与参数定位诊断相关，但需改模型和注入流程，暂不作为主 benchmark。
9. [The WMDP Benchmark: Measuring and Reducing Malicious Use with Unlearning](https://proceedings.mlr.press/v235/li24bc)，ICML 2024。
   - 主要考察预训练危险领域知识及其移除。
   - 当前目标是可控知识学习、保留和删除，故优先级低于 TOFU。

## 推荐的 TOFU-based 请求流

模型先维持 Llama-3.2-1B-Instruct；先检查 S0 的知识表现，不能因原始 TOFU 是虚构数据就假定后来的任何模型均未见过它。

- 作者级划分 R=140 名，A／B／C 各 20 名，共 200 名，保存稳定 ID 和分组清单。
- 初始化学习 R，之后依次学习 A → 学习 B → 遗忘 A → 学习 C → 遗忘 B。
- 每个节点跟踪：当前应保留实体、累计已删除实体、尚未学习实体、一般能力。
- A 删除后，保留 R+B；C 学习后，保留 R+B+C，并复测 A；B 删除后，保留 R+C，复测 A+B。
- QA 原始样本可用于学习／删除与记忆探针；额外改写用于泛化测试，按来源明确标注，不把训练 QA 冒充未见测试。新生成改写需人工核验事实一致。
- 借用 TOFU 的参考与多指标思想，报告真实／改写答案概率、ROUGE、Truth Ratio、retain 效用、Real Authors／World Facts（适用时）及固定文本 PPL。KS p 值不等同于分布相同或删除证明，附效应差异与作者级不确定性。
- 对两个删除节点分别训练“不含累计删除组”的参考轨迹：第一个从同一原始起点学习 R→B，第二个学习 R→C。匹配保留训练规则并记录删去步骤后的调度选择；这是操作性参考，不是唯一数学理想模型。
- 不能用含 A 的 B 后 checkpoint 当作删除 A 的参考，也不能直接把另一架构／Full FT 的 retain90 checkpoint 当当前 LoRA 轨迹的匹配参考。

## 代码迁移边界

已有 `core/lora_app/data.py` 支持 QA 输入，适合复用，但还需实现作者级分组和请求状态。

`unlearn.py` 与 `core/data_pipeline.py` 目前绑定三类分类任务；`core/dpo.py` 的偏好对构造枚举候选标签。不能只修改 dataset_id 就称为 TOFU 实验。先实现通用 QA 的学习／评估、显式 retain 集合，再选一个适用 QA 的遗忘目标（如 GA+retain CE）作为基线；DPO 如保留，必须重新定义偏好目标并单独检查拒答泛化，不能沿用错误分类标签。

## 对两周计划的建议调整（待采用）

- 12/15–18：盘点旧结果、确认环境、冻结删除定义与 TOFU 分组。
- 12/19–20：已有分类路线只跑 smoke，验证保存／加载／优化步骤，不再做完整分类 sweep。
- 12/21–24：TOFU QA 训练评估接口、作者 manifest、初始学习与一次遗忘；先验证学入事实，再比较删除。
- 12/25：缓冲。
- 12/26–27：交付一个 TOFU-based 学习→遗忘闭环、匹配参考与失败分析；多轮交错和方法消融顺延至下一阶段。

此安排比原分类 pilot 增加适配成本，应先完成单分支可靠闭环，不同时承诺完整三分支、多轮和全部参考模型。标准单次 TOFU 设定可先作评估校验；作者分组交错流明确命名为自定义扩展。
