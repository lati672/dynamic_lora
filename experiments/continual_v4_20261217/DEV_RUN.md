# 实验 E 第一阶段运行记录

**后续核验**　经授权，已将远端全部 101 个文件同步到[本地输出目录](../../outputs/continual_v4_20261217/)，SHA-256 和逐样本复算均通过。[双语结果报告](results/REPORT_E_DEV_ZH_EN.md)记录了未通过筛选的原因和下一步建议。

悉尼时间 2026-12-18 00:45:24，[Supervisor 服务](continual_v4_e_dev.conf)启动 seed 42 开发集评估。输入校验后，程序于 00:45:36 记录开始时间。只使用冻结模型，两个顺序各 41 个条件。最后一项于 01:03:28 保存，01:05:06 前完成远端复核。确认集和正式训练未启动。

## 终态与恢复

- 两个顺序均完成并恢复权重后，汇总时加载了 V1 的同名 summarize.py，导致 ImportError。V1 的 REPORT.md 与 validation_summary.json 被重新生成，SHA256 与本地归档一致。
- [恢复脚本](tests/finalize_dev.py)在原始脚本哈希匹配且 82 份预测齐全的前提下，按绝对路径运行 V4 的筛选程序。没有重复运行推理。原始失败记录和入口副本分别保存在远端 dev/end.import-error.json 和 dev/pilot.py.orig。
- [独立复核](tests/verify_dev.py)在远端从保存的 logits 复算两任务的准确率、NLL、KL、预测翻转、校准系数和筛选判断，核对数据与代码签名。复核通过。dev/end.json 终态为 complete，含恢复记录。Supervisor 的原始日志仍保留首次汇总错误。
- [入口](pilot.py)现显式指定本轮汇总脚本。已验证修复后汇总与归档完全一致，5 项合成测试通过。原预检的代码签名属于本轮原版入口。若未来另起实验，需使用新输出目录并按新代码重做预检。

## 远端归档

根目录为 gpu-server 上的 `/workspace/dynamic_lora/outputs/continual_v4_20261217/`。运行日志为 dev.log 和 supervisor.log。条件表、逐样本记录、筛选结论、核验和恢复日志均在 dev/。研究结果保留在远端，本记录仅描述执行状态。是否推进确认实验取决于 [协议](PROTOCOL.md)规定的筛选结果。
