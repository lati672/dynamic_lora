# Seed 43/44 后台训练启动记录

按冻结协议依次运行 seed=43、44；每个种子均为 Full FT → Single LoRA → Stacked 无正交 → Stacked 有正交。
训练 seed 改变，数据 seed 固定为 42；源 revision、样本索引/标签/文本 hash、模型及优化预算均保持一致。

Supervisor 服务：`continual_seed43_44`，断开 SSH 不影响运行。
总日志：`/var/log/portal/continual_seed43_44.log`。
总队列状态：`/workspace/dynamic_lora/outputs/continual_v1_20261215/repeat_seeds43_44/queue_status.json`。
完整种子日志位于同目录 `seed43.log`、`seed44.log`。

各 seed 正式目录：`/workspace/dynamic_lora/outputs/continual_v1_20261215/formal_seed43/` 和 `formal_seed44/`。
每个目录含四分支独立日志、planned_configs.json、run_manifest.json、代码快照、阶段 checkpoint、评估及资源记录。
seed44 的正式目录在轮到该种子时创建；两个种子的全部配置已预先保存于总队列 planned_configs.json。

失败时停止队列并写入错误，不自动重复训练。
后台队列按实际存储预算保留 8 GiB 余量，保存 checkpoint 前再次检查空间。
必要时仅清理失败诊断、batch8 预检和 smoke 的 model.pt，保留正式阶段权重、数据、基座、日志及配置。
清理记录：`/workspace/dynamic_lora/outputs/continual_v1_20261215/disk_cleanup.json`。

冻结数据 manifest SHA256：`ec8f2c32e77261e009527ef8c2e166b1a158c0726de38b03fef73cb4d49a6c10`。

启动前已清理 14.36 GiB 的临时权重，保留 seed=42 全部正式检查点。
