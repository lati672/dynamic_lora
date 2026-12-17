# 六任务 continual learning 协议 v1

日期：2026-12-15。依据根目录 TODO.md；三任务实验仅用于调试，unlearning 后移。

## 研究设置

任务已知、独立分类头，顺序固定 MNLI → QQP → SST-2 → SIQA → WinoGrande → FEVER。
主模型 Kt672/Dolma_pretain，revision `af6a6dca516345fb14a83f1bea1694a5d0dc930d`。
模型训练来源以下载的 training_metadata.json 为证据；未经核实不能声称历史模型完全一致。
stacked 推理始终启用节点累计全部 adapter，每个权重为 1；不训练 gate，不使用 task-prefix 隔离。
当前正交方法是代码中的 effective-update squared Frobenius cosine，不能称为正式 O-LoRA 复现。

## 数据与随机性

数据 seed 固定 42，训练 seed 首次 42，核心重复为 43、44。更换训练 seed 不得重新抽样。
每任务训练 8000；评估最多 1000，SST-2 为现有 validation 全部 872 条。
GLUE 使用 main 的不可变 commit；SIQA/WinoGrande/FEVER 使用 parquet 分支的不可变 commit。
具体 SHA 存在远端 outputs/continual_v1_20261215/source_lock.json。
统一冻结规范化样本、源索引、标签、文本 SHA256、数据 fingerprint，记录 train/eval 重复文本数量。
若检测到交集，先审查并形成新的互斥数据版本，再启动正式训练；不得静默忽略。
六任务版本不与历史缺少样本索引的结果混称同数据复现。

## 正式核心分支

| 分支 | epochs | LR | rank/alpha | 正交权重 |
|---|---:|---:|---:|---:|
| Full FT 参考 | 2 | 2e-5 | — | 0 |
| Single LoRA | 4 | 5e-5 | 32/32 | 0 |
| Stacked 无正交 | 4 | 5e-5 | 32/32 | 0 |
| Stacked 有正交 | 4 | 5e-5 | 32/32 | 0.03，linear |

共用 batch=8、max_length=256、weight_decay=0.01、warmup_ratio=0.06。
数值协议：编码器及 LoRA 训练 BF16、分类头 FP32；分类评估统一临时转为 FP32，评估结束恢复训练 dtype。
注意力固定 PyTorch math SDPA，关闭 TF32。历史 BF16 评估成绩不可与新协议混称完全相同设置。
LoRA dropout=0.05，target=q_proj,v_proj,up_proj,down_proj。
两个 stacked 分支仅改变正交权重；Full FT 预算不同，单独标注为参考。
不预设容量之外的优势；如需该结论再增加容量匹配对照。

## 本轮先执行的 smoke 验证

四分支使用上述冻结数据各 split 的前 16 条，每任务 1 epoch、batch=2；其余设置沿用。
小 batch 用于 Full FT 在 24GB GPU 上验证接口，不代表正式吞吐预算。
共计每分支 6 个阶段、21 个评估格；仅保留最终 checkpoint，限制磁盘占用。
验证损失有限、实际 optimizer 更新、冻结参数未更新、all-adapters、保存/重载权重与 96 条分类预测一致。
FP32 重载 logits 使用 rtol=atol=1e-4，且 96 条探针预测须完全一致。该检查不证明所有输入输出都一致。
诊断中 BF16 评估曾出现相同权重、相同 rotary buffer 却有临界预测变化；math SDPA 仍未完全消除。
因此冻结 FP32 评估，不将根因武断归咎于 fused SDPA，也不通过放宽分类预测验收来掩盖差异。
记录每阶段训练时间、峰值分配显存、dtype、可训练和总参数量、optimizer steps。
小样本准确率不能用于选择方法。validate.py 是实验包装器，不修改训练算法。

## 指标

R[t,i] 为阶段 t 后对已学任务 i 的准确率，T=6。
最终平均准确率 = mean_i R[T,i]。
习得表现 = R[i,i]，逐任务报告。
F_acquired = mean_{i<T}(R[i,i]-R[T,i])；允许负值。
F_best = mean_{i<T}(max_{t=i..T} R[t,i]-R[T,i])。
BWT = mean_{i<T}(R[T,i]-R[i,i])，故等于 -F_acquired。
准确率等权平均；百分比与百分点分别标注。

## 进入正式训练的条件

1. 四分支六任务 smoke 成功，最终模型重载检查通过。
2. 数据 manifest 完整，重复文本已处理，历史缺失项明确。
3. 验证阶段的精度、吞吐、显存足以确定正式 batch 和预算；若 batch=8 不可行，所有 LoRA 核心分支同样调整并出 v2。
4. 正式 runner 必须继续读取同一冻结数据、保存逐阶段模型、资源和参数成本记录；不能直接回到随训练 seed 抽样的原 CLI。

初次验证完成时未启动全量训练。后续用户已授权：正式 batch=8 预检通过后，后台依次运行 seed=42 的四分支。

## 正式执行与存储

入口：`experiments/continual_v1_20261215/formal.py`。preflight 门禁以 8×256 有效 token、六个累计 adapter 测量训练和 FP32 评估显存。
四分支均完成正式 runner 的六阶段小样本集成检查后，方可 `--mode formal`。
各阶段保留 checkpoint、资源记录与 all-adapters 评估；Full FT 存完整权重，LoRA 使用 `adapter_only_v1` 保存全部累计适配器及分类头。
LoRA 加载必须配合锁定的原始基座；`ContinualClassifier.load_checkpoint` 同时兼容旧完整格式和新紧凑格式，并拒绝缺失适配器/分类头的文件。
FP32 评估精度写入配置与 metadata，独立 reevaluator 读取该配置时也执行 FP32；保存/重载探针不消耗后续训练的随机数序列。
正式产物：`outputs/continual_v1_20261215/formal_seed42/`，各分支独立日志。按 full、single、stacked_no_orth、stacked_orth 顺序运行。
队列不自动重启；发现非有限损失、冻结参数意外变化、重载不一致或低磁盘余量时停止并记录错误。

## 补充训练种子 43、44

用户已授权按相同协议后台补跑两个种子的全部四分支。入口增加 `--seed 43` / `--seed 44`，数据 seed 始终为 42。
`repeat_seeds.py` 按 43 → 44 排队；每个种子内部仍按四分支原顺序运行。正式目录分别为 `formal_seed43/`、`formal_seed44/`。
启动时逐项比较 seed=42 配置，允许差异仅为训练 seed 和输出目录；冻结数据 manifest、源 revision 和训练/评估核心代码 hash 必须与 seed=42 一致。
逐行复核样本索引、标签、文本 hash，绝不按新训练 seed 重抽数据。训练初始化、dropout、DataLoader shuffle 随训练 seed 改变。
双种子队列按 seed=42 实测检查点大小估算磁盘需求，另预留 8 GiB；每次保存前也检查余量。
空间不足时仅删除固定目录中的诊断/预检/smoke `model.pt`，顺序为失败诊断 → batch8 预检 → smoke；保留其日志、配置、正式权重、冻结数据及基座。
删除清单记录于 `outputs/continual_v1_20261215/disk_cleanup.json`，不触及任何 `formal_seed*/` 检查点。
