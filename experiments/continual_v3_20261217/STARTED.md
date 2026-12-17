# D1、D2 夜间运行记录

悉尼时间 2026-12-17 01:27:13 启动，02:18:32 因准确率一致性断言中断。按[实验协议](PROTOCOL.md)共完成 43/326 个核心作业，包含 33 个 Stacked 任务对、1 个 PPL 回归及 9 个 O2 最终模型。原预算窗口已结束。

## 第 44 项中断排查

O1 无正交 Stacked、seed 43 在学习 SIQA 后重测 MNLI。历史记录为 794/1,000，重载后为 795/1,000。权重与数据哈希通过，125 批输入一致。用原评估器、夜间评估器等六种方式重放，标准 batch 8 的 logits 逐项相同。下一阶段检查点只启用相同前缀时也完全一致。

保持输入及 padding 不变，逐条推理时只有评估索引 931（从 0 开始，源索引 5900）的预测改变。原先类别 1 领先类别 2 约 1.43×10⁻⁶，逐条时类别 2 领先约 3.81×10⁻⁶。准确率由 79.5% 变为 79.4%。这证明该样本对浮点扰动敏感。历史评估也使用 batch 8，只保存了汇总值，无法确认原来的具体样本或触发扰动的运算。

在独立目录中仅对这一格使用已逐样本核实的重载基线。七种条件均跑通，关闭新增 SIQA 模块后与上一阶段的预测完全一致。结果仅作诊断，不计入原队列，不替换原始分数。见[重放记录](../diagnose_mnli_20261217/evidence/replay.json)、[对照结果](../diagnose_mnli_20261217/evidence/isolation.json)和[离线核验](../diagnose_mnli_20261217/verify.py)。

## 启动核验

- Vast.ai 的 RTX 4090，启动时空余 8.60 GiB 磁盘。正式历史权重保持原样。126 个阶段检查点的路径和元数据通过检查。
- 小模型验证了正交基、响应分解、掩码、RMS 匹配与权重恢复。O1 无正交 Stacked seed 42 的 64 条预检通过。1,000 条 MNLI 样本在学习 QQP 前后分别达到 84.1% 和 77.6%，禁用新增模块时最大 logit 偏差为 0。
- 临时运行一个完整任务对约 85.5 秒，峰值分配显存 5.16 GiB。两个检查点同时加载的预检峰值为 9.78 GiB。预检不计入正式样本。
- Supervisor 服务 `continual_v3_d` 启动时 PID 为 38433。重新连接后确认服务为 RUNNING 并进入 D1_first。状态仅代表启动时刻。
- 01:29:55 复查时已保存 D1 首个任务对，且 D2 在 373,754 个预测 token 上复现原 O1 的 PPL 22.81032。正在评估 O2 的 Single 32、seed 42，日志未见报错。
- 本地留存[首项结果](startup/core.json)、[样本级记录](startup/core.npz)和[队列清单](startup/plan.json)。已核对压缩记录哈希和准确率。去残差让 MNLI 从 77.6% 升至 84.3%，QQP 从 86.1% 降至 68.5%。等幅随机投影对应 84.2% 与 68.4%。此为单种子，不能据此确定机制。

## 第 44 项正式续跑

悉尼时间 2026-12-17 14:06:03 启动独立的 Supervisor 服务 `continual_v3_resume44`。[续跑程序](../continual_v3_resume44_20261217/resume.py)复核原始队列、输入签名和已完成的 33 项 D1、10 项 D2。第 44 项由正式权重重新前向计算，未使用临时实验的干预结果。14:06:28 确认原中断位置的 1,000 条 logits 全部与核验基线一致。该评估格保留两份分数，其他位置沿用原有验收条件。

14:07:52 第 44 项正式保存并进入第 45 项。用时 93.28 秒，峰值分配显存 5.27 GiB。7 组条件、128 条分层记录齐全，压缩文件哈希校验通过，19 个数组与隔离诊断逐项一致。关闭新增模块后旧任务 logits 最大绝对误差为 0。14:08:03 复查服务仍在运行，未发现新的失败记录。

本次从原总预算扣除已运行的 3,079 秒，排除中断后的等待。目标为 12 月 17 日 23:30 左右，12 月 18 日 00:45 左右触发时限。服务不会自动停止租用或自动重启。原目录继续保留凌晨的失败记录。

续跑输出位于远端 `/workspace/dynamic_lora/outputs/continual_v3_resume44_20261217/`。prefix_verified.json 记录前 43 项核验，audited_cell.json 记录唯一例外，events.jsonl 记录逐项进度，summary/coverage.json 记录已汇总覆盖数。

```bash
ssh -o ClearAllForwardings=yes gpu-server 'supervisorctl status continual_v3_resume44; cat /workspace/dynamic_lora/outputs/continual_v3_resume44_20261217/progress.json; tail -n 10 /var/log/portal/continual_v3_resume44.log'
```

## 复查原始中断

```bash
ssh -o ClearAllForwardings=yes gpu-server 'supervisorctl status continual_v3_d; cat /workspace/dynamic_lora/outputs/continual_v3_20261217/progress.json; cat /workspace/dynamic_lora/outputs/continual_v3_20261217/summary/coverage.json'
ssh -o ClearAllForwardings=yes gpu-server 'tail -n 25 /var/log/portal/continual_v3_d.log'
```

结果与事件日志位于远端 `/workspace/dynamic_lora/outputs/continual_v3_20261217/`。结束时先读 end.json 的 reason、core_complete 和各分支覆盖数，排查 failure_*.json 与日志，再解释指标。若提前达到预算，先报告已完整配对的观测。

Mac 休眠、关闭终端或 SSH 断开不影响独立的远端服务。Vast.ai 实例停机或重启会中断作业，未设置自动重启。实验结束后不会替用户停止租用。
