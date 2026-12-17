# 第二轮运行记录

2026-12-16，Vast.ai 的 gpu-server，RTX 4090。以下是启动时记录，实时进度以远端文件为准。

| Supervisor 服务 | 负责范围 | 启动后确认 |
|---|---|---|
| continual_v2_a | 探针校验、A0、A1、A2 | A0 通过，A1 正在评分 |
| continual_v2_bc | 等待完整的 A，按序运行 B、C | waiting_for_A |
| continual_v2_summary | 各阶段完成后汇总 | RUNNING |

三个服务独立于本地 SSH。按现有配置，实例重启后不会自动恢复。正式分支若存在不完整输出，队列会停止以保留现场。

## 口径

固定 Dolma 探针包含 1,000 篇、373,754 个有效预测 token。重建 20,000 篇继续训练文档的 token 总数为 7,916,148，原记录为 7,826,740。文档 ID 与文本哈希已对重建集合排重，无法核实与原训练数据完全互斥。结果仅限同一探针的配对比较。首次读取缺少 HTTP 依赖，在项目虚拟环境补装 requests 和 aiohttp 后建库成功。

A 的 73 个路径已通过核查，正式评分前已在 16 篇上验证原生基座损失、分块与 padding。B 使用 Single 192 三种子，进入正式训练前有 8×256 预检和六阶段集成检查。C 交换 QQP 与 WinoGrande，默认 Single 32 和无正交 Stacked 32 各三个种子。若 B 的 Single 192 相对 Stacked 遗忘差均值至少 1 pp、三次均为正且平均准确率不高于 Stacked，C 增加 Single 192 三种子。使用原有磁盘清理规则，只在需要时清理旧诊断、预检或 smoke 权重。

## 远端位置

项目 /workspace/dynamic_lora，输出 /workspace/dynamic_lora/outputs/continual_v2_20261216/ 。

- dolma/cache_manifest.json 和 dolma/progress.json 记录探针与 A 进度。完整性检查通过后生成 dolma/complete.json。
- queue.json 记录 B、C 状态。B/decision.json 给出是否扩展 C 的依据。B、C 的 formal_seed*/ 目录保留逐分支日志、权重和资源数据。
- summary/ 下逐阶段生成配对与汇总 CSV，progress.json 的 last_summarized 跟踪汇总状态。
- /var/log/portal/continual_v2_{a,bc,summary}.log 为三项服务的日志。

[实验设计](PROTOCOL.md) · [A 评分清单](dolma_plan.csv) · [评分器](score.py) · [训练队列](queue_bc.py) · [汇总程序](summarize_v2.py)
