"""Audit completed seed-42 runs and export accuracy, forgetting and cost tables."""
import csv
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/continual_v1_20261215/formal_seed42"
TASKS = ["mnli", "qqp", "sst2", "siqa", "winogrande", "fever"]
BRANCHES = ["full", "single", "stacked_no_orth", "stacked_orth"]
METHODS = ["full_finetune", "single_lora", "stacked_lora", "stacked_lora"]


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    assert read(OUT / "queue_status.json")["status"] == "completed", "Queue not completed"
    manifest = read(OUT / "run_manifest.json")
    for relative, expected_sha in manifest["code_sha256"].items():
        saved = OUT / "code_snapshot" / Path(relative).name
        assert hashlib.sha256(saved.read_bytes()).hexdigest() == expected_sha, "Archived code hash mismatch"
    summary, finals, matrices = [], [], []
    for branch, method in zip(BRANCHES, METHODS):
        directory = OUT / branch
        completed = read(directory / "completed.json")
        train = read(directory / "training_resources.json")
        evaluations = read(directory / "evaluation_resources.json")
        checkpoints = read(directory / "checkpoint_records.json")
        rows = list(csv.DictReader((directory / method / "results.csv").open()))
        assert completed["passed"] and len(train) == len(checkpoints) == 6 and len(evaluations) == len(rows) == 21
        expected = {(stage, task) for i, stage in enumerate(TASKS) for task in TASKS[:i+1]}
        scores = {(r["stage"], r["eval_task"]): float(r["accuracy"]) for r in rows}
        assert set(scores) == expected
        eval_map = {(r["after_task"], r["eval_task"]): r for r in evaluations}
        assert set(eval_map) == expected
        for row in rows:
            score = float(row["accuracy"])
            assert 0 <= score <= 1 and math.isfinite(float(row["loss"]))
            assert math.isclose(score, eval_map[row["stage"],row["eval_task"]]["accuracy"], abs_tol=1e-12)
            matrices.append({"branch": branch, "stage": row["stage"], "eval_task": row["eval_task"], "accuracy": score})
        for record in train:
            assert record["frozen_parameters_unchanged"] and record["optimizer_steps"] == (2000 if branch == "full" else 4000)
        for record in checkpoints:
            assert record["reload_predictions_exact"] and (Path(record["checkpoint"]) / "model.pt").is_file()
            metadata = read(Path(record["checkpoint"]) / "metadata.json")
            assert metadata["seed"] == metadata["data_seed"] == 42
            assert metadata["evaluation_dtype"] == "float32" and metadata["adapter_eval_mode"] == "all"
            assert metadata["model_revision"] == manifest["source_lock"]["model"]["revision"]
            assert metadata["data_manifest_sha256"] == manifest["data_manifest_sha256"]
            if branch != "full":
                assert metadata["checkpoint_format"] == "adapter_only_v1"
        final = [scores[TASKS[-1],task] for task in TASKS]
        acquired = [scores[task,task]-scores[TASKS[-1],task] for task in TASKS[:-1]]
        best = [max(scores[stage,task] for stage in TASKS[i:])-scores[TASKS[-1],task] for i,task in enumerate(TASKS[:-1])]
        mean = sum(final)/6
        f_acquired, f_best = sum(acquired)/5, sum(best)/5
        for key, value in [("final_average_accuracy",mean),("forgetting_acquired",f_acquired),("forgetting_best",f_best),("bwt",-f_acquired)]:
            assert math.isclose(completed[key],value,abs_tol=1e-12), f"Metric mismatch: {branch}/{key}"
        for task, accuracy in zip(TASKS,final):
            evaluation = eval_map[TASKS[-1],task]
            count = evaluation["examples"]
            assert count == (872 if task == "sst2" else 1000)
            correct = round(accuracy*count)
            assert math.isclose(correct/count,accuracy,abs_tol=1e-10)
            finals.append({"branch":branch,"task":task,"accuracy_percent":100*accuracy,"correct":correct,"examples":count})
        storage = sum(p.stat().st_size for record in checkpoints for p in Path(record["checkpoint"]).rglob("*") if p.is_file())
        summary.append({"branch":branch,"final_average_accuracy_percent":100*mean,
            "forgetting_acquired_pp":100*f_acquired,"forgetting_best_pp":100*f_best,"bwt_pp":-100*f_acquired,
            "wall_seconds":completed["seconds"],"train_seconds":sum(r["seconds"] for r in train),
            "eval_seconds":sum(r["seconds"] for r in evaluations),
            "save_reload_seconds":sum(r["seconds_including_reload"] for r in checkpoints),
            "peak_train_allocated_gib":max(r["peak_allocated_gib"] for r in train),
            "peak_train_reserved_gib":max(r["peak_reserved_gib"] for r in train),
            "peak_eval_allocated_gib":max(r["peak_allocated_gib"] for r in evaluations),
            "optimizer_steps":sum(r["optimizer_steps"] for r in train),
            "processed_train_examples":sum(r["examples"] for r in train),
            "processed_train_tokens":sum(r["tokens"] for r in train),
            "final_stage_trainable_parameters":train[-1]["trainable_parameters"],
            "final_stage_total_parameters":train[-1]["total_parameters"],
            "final_stage_adapter_parameters":train[-1]["adapter_parameters"],
            "all_stage_checkpoint_gib":storage/2**30})
    log = Path("/var/log/portal/continual_seed42.log").read_text()
    errors = [line for line in log.splitlines() if re.search(r"Traceback|RuntimeError|AssertionError|CUDA error|out of memory|nonfinite|Error:",line,re.I)]
    warnings = list(dict.fromkeys(line for line in log.splitlines() if "Warning" in line or "deprecated" in line))
    supervisor = Path("/var/log/supervisor/supervisord.log").read_text().splitlines()
    events = [line for line in supervisor if "continual_seed42" in line]
    exits = [line for line in events if "exited:" in line]
    assert exits and "exit status 0; expected" in exits[-1], "Successful supervisor exit not confirmed"
    finished = datetime.strptime(exits[-1][:19],"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Australia/Sydney"))
    spawned = [line for line in events if "spawned:" in line]
    started = datetime.strptime(spawned[-1][:19],"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Australia/Sydney"))
    audit = {"finished_sydney":finished.isoformat(),"supervisor_exit":exits[-1],"errors":errors,"warnings":warnings,
             "started_sydney":started.isoformat(),"queue_wall_seconds":(finished-started).total_seconds(),
             "all_checkpoint_reload_checks_passed":True,"gpu":manifest["gpu"],"torch":manifest["torch"],"cuda":manifest["cuda"],
             "training_encoder_dtype":"bfloat16","classification_head_dtype":"float32","evaluation_dtype":"float32",
             "seed":42,"attention_backend":"math SDPA; TF32 off"}
    cleanup = OUT.parent / "disk_cleanup.json"
    audit["disposable_weight_cleanup"] = read(cleanup) if cleanup.exists() else []
    table(OUT/"summary.csv",summary)
    table(OUT/"final_task_accuracy.csv",finals)
    table(OUT/"stage_accuracy.csv",matrices)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    lines=["# Seed=42 四分支正式训练结果","",f"完成时间（悉尼）：{finished:%Y-%m-%d %H:%M:%S}。Supervisor 正常退出码 0。",
       f"训练日志匹配到的错误行数：{len(errors)}；24 个阶段 checkpoint 的重载预测检查均通过。","",
       "## 核心结果","","| 分支 | 最终平均准确率 % | 习得后减最终遗忘 pp | 历史最佳减最终遗忘 pp | BWT pp |","|---|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['branch']} | {row['final_average_accuracy_percent']:.2f} | {row['forgetting_acquired_pp']:.2f} | {row['forgetting_best_pp']:.2f} | {row['bwt_pp']:.2f} |")
    lines += ["","准确率是六任务等权平均。两种遗忘和 BWT 均对前五个任务计算；BWT 是习得后减最终遗忘的相反数。",
       "历史最佳减最终允许把最终节点纳入历史最佳；完整逐阶段矩阵见 stage_accuracy.csv。","",
       "## 最终逐任务准确率 %","","| 分支 | MNLI | QQP | SST-2 | SIQA | WinoGrande | FEVER |","|---|---:|---:|---:|---:|---:|---:|"]
    for branch in BRANCHES:
        values=[next(r["accuracy_percent"] for r in finals if r["branch"]==branch and r["task"]==task) for task in TASKS]
        lines.append("| "+branch+" | "+" | ".join(f"{v:.2f}" for v in values)+" |")
    lines += ["","每任务 1000 条，SST-2 为 872 条。分类使用任务已知的独立 head；stacked 统一启用节点累计全部 adapters。","",
       "## 资源开销","","| 分支 | 墙钟分钟 | 训练分钟 | 评估分钟 | 训练峰值分配 GiB | 训练峰值保留 GiB | 六阶段存储 GiB | optimizer steps |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summary:
        lines.append(f"| {row['branch']} | {row['wall_seconds']/60:.1f} | {row['train_seconds']/60:.1f} | {row['eval_seconds']/60:.1f} | {row['peak_train_allocated_gib']:.2f} | {row['peak_train_reserved_gib']:.2f} | {row['all_stage_checkpoint_gib']:.2f} | {row['optimizer_steps']} |")
    lines += ["",f"硬件：{manifest['gpu']}；Torch {manifest['torch']}，CUDA {manifest['cuda']}。",
       "编码器/LoRA BF16 训练、分类头 FP32、分类评估 FP32；math SDPA，关闭 TF32。",
       "峰值显存为训练阶段 torch 统计，评估峰值另见 summary.csv；不含重载阶段峰值或其他进程。",
       "存储为六阶段 checkpoint 的实际文件字节数；LoRA 为基座引用加适配器/分类头，不重复计入共享基座。",
       "墙钟包含初始化、训练、保存/重载、评估和其他开销。Full FT 2 epochs，LoRA 4 epochs，预算不同。","",
       f"最终阶段可训练参数：Full FT {summary[0]['final_stage_trainable_parameters']:,}；各 LoRA 分支 {summary[1]['final_stage_trainable_parameters']:,}。",
       f"最终累计 adapter 参数：Single {summary[1]['final_stage_adapter_parameters']:,}；各 Stacked {summary[2]['final_stage_adapter_parameters']:,}。",
       "Stacked 与 Single 的累计容量不同；正交收益应比较两个匹配的 Stacked 分支。","",
       "## 审计与局限","","单一训练 seed=42，不能据此声称统计显著性；数据划分固定，与历史缺少原始样本清单的结果不混作相同划分复现。",
       "完整配置与代码 hash 见 run_manifest.json、planned_configs.json 和 code_snapshot/。",
       "警告及错误原文见 audit.json。"]
    (OUT/"SUMMARY.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"summary":summary,"audit":audit,"finals":finals},indent=2))


if __name__ == "__main__":
    main()
