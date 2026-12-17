# Seed 42 四分支正式训练启动记录

batch=8、256 有效 token 的四分支预检通过；FP32 评估与紧凑 LoRA 重载检查通过。
正式 runner 四分支六阶段集成检查通过，每分支含六次重载。

| 分支 | 训练峰值分配 GiB | 训练峰值保留 GiB | 条/秒 |
|---|---:|---:|---:|
| full | 11.51 | 12.41 | 44.1 |
| single | 6.72 | 6.85 | 67.6 |
| stacked_no_orth | 7.07 | 7.25 | 23.7 |
| stacked_orth | 7.10 | 7.28 | 23.0 |

预检吞吐为六累计适配器、固定满长度小批次的测量，不代表整个正式任务的平均速度。

Supervisor 服务：`continual_seed42`；后台依次执行 full → single → stacked_no_orth → stacked_orth。
Full FT 每任务 2 epochs / LR=2e-5；LoRA 每任务 4 epochs / LR=5e-5；数据 seed 与训练 seed 均为 42。
每任务 8000 训练样本；评估 1000，SST-2 为 872；固定模型/数据版本和样本 hash。

远端运行目录：`/workspace/dynamic_lora/outputs/continual_v1_20261215/formal_seed42/`。
各分支日志：`full.log`、`single.log`、`stacked_no_orth.log`、`stacked_orth.log`。
总日志：`/var/log/portal/continual_seed42.log`；队列状态：运行目录中的 `queue_status.json`。
`planned_configs.json` 保存全部四分支配置，`run_manifest.json` 和 `code_snapshot/` 保存代码来源。
每分支记录逐阶段 checkpoint、training_resources.json、evaluation_resources.json 和 checkpoint_records.json。

LoRA checkpoint 使用 adapter_only_v1，配合锁定基座由 ContinualClassifier.load_checkpoint 加载；Full FT 为完整权重。
支持在任意阶段发现非有限损失、冻结参数变化、重载不一致或低磁盘余量时停止；不自动重跑失败分支。

查看进度：

```bash
ssh gpu-server 'supervisorctl status continual_seed42'
ssh gpu-server 'tail -f /var/log/portal/continual_seed42.log'
```
