"""Summarize completed validation artifacts without treating smoke scores as evidence."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/continual_v1_20261215"
branches = ["full", "single", "stacked_no_orth", "stacked_orth"]
summary = {}
for branch in branches:
    folder = OUT / "smoke" / branch
    validation = json.loads((folder / "validation.json").read_text())
    reload = json.loads((folder / "reload_validation.json").read_text())
    resources = json.loads((folder / "resource_records.json").read_text())
    method = "full_finetune" if branch == "full" else "single_lora" if branch == "single" else "stacked_lora"
    rows = list(csv.DictReader((folder / method / "results.csv").open()))
    assert validation["passed"] and reload["passed"] and len(rows) == 21 and len(resources) == 6
    summary[branch] = {
        "passed": True, "stages": 6, "eval_cells": 21, "reload_probe_examples": reload["probe_examples"],
        "reload_max_logit_difference": reload["max_logit_difference"],
        "seconds": validation["seconds"],
        "peak_allocated_gpu_gib": max(r["peak_gpu_bytes"] for r in resources)/2**30,
        "last_stage_trainable_parameters": resources[-1]["trainable_parameters"],
        "last_stage_total_parameters": resources[-1]["total_parameters"],
        "checkpoint": str(next((folder/method).glob("*_after_fever"))),
    }
manifest = json.loads((OUT / "data_manifest.json").read_text())
data = {task: {"train": m["splits"]["train"]["count"], "eval": m["splits"]["eval"]["count"],
               "train_eval_text_overlap": m["train_eval_text_overlap_count"]}
        for task, m in manifest["tasks"].items()}
assert all(v["train_eval_text_overlap"] == 0 for v in data.values())
config_a = json.loads((OUT/"smoke/stacked_no_orth/config.json").read_text())
config_b = json.loads((OUT/"smoke/stacked_orth/config.json").read_text())
diff = [k for k in config_a if config_a[k] != config_b[k]]
assert set(diff) == {"output_dir", "orthogonal_penalty_weight"}, diff
result = {"branches": summary, "data": data, "stacked_config_differences": diff,
          "training_encoder_dtype": "bfloat16", "evaluation_dtype": "float32", "attention": "math SDPA; TF32 disabled",
          "formal_training_started": False}
(OUT/"validation_summary.json").write_text(json.dumps(result,indent=2)+"\n")
lines = ["# 六任务第一阶段执行结果", "", "四分支小样本验证通过；未启动正式全量训练。", "",
         "每任务 train/eval 各 16 条、1 epoch、batch=2。每分支 6 阶段、21 个评估格。",
         "BF16 训练、FP32 分类评估；96 条重载探针预测完全一致，保存权重精确一致。",
         "冻结参数版本未改变，optimizer 更新已检查，stacked 使用累计全部 adapters。", "",
         "| 分支 | 总秒数 | 训练峰值分配显存 GiB | 重载最大 logits 差异 |",
         "|---|---:|---:|---:|"]
for b,m in summary.items():
    lines.append(f"| {b} | {m['seconds']:.1f} | {m['peak_allocated_gpu_gib']:.2f} | {m['reload_max_logit_difference']:.3g} |")
lines += ["", "峰值仅统计训练阶段 torch 分配显存；不包括重载与 FP32 评估峰值或其他进程。",
          "小样本吞吐不能直接用于预测全量训练耗时；正式 batch=8 及长序列显存仍需验证。", "",
          "## 数据冻结", "", "各任务 train=8000；eval=1000，SST-2=872。训练/评估文本 hash 交集全部为 0。",
          "source_lock.json 锁定模型/数据 commit；data_manifest.json 保存样本索引、hash、标签与 fingerprint。",
          "新数据 seed 固定 42，与后续训练 seed 分离。原始历史样本清单缺失，新实验不声称复用了历史相同划分。", "",
          "## 已发现问题与限制", "",
          "1. 历史三分支 CSV 可核算，但当前本地/远端未找到原始六任务权重、抽样索引和日志。",
          "   Kt672/dynamic_lora 文件清单没有 intruder_experiment_dolma 路径；其他历史存储仍待定位。",
          "2. BF16 重载探针曾有临界预测变化；权重和 rotary buffers 精确一致，math SDPA 仍未完全消除。",
          "   未证明唯一根因；统一 FP32 分类评估后四分支通过严格 logits/预测检查。失败日志与执行脚本已归档。",
          "3. smoke 只保留各分支最终 checkpoint，不提供正式阶段模型容量优势结论，不按 16 条准确率选方法。",
          "4. 主模型训练元数据显示 Dolma 20k 文档训练来源，但原始数据 revision/精确 token 排除仍须核实后再做 PPL。", "",
          "## 下一步", "",
          "验证正式 batch=8 的最大长度吞吐/显存，将同一冻结数据和 FP32 评估接入正式 runner，",
          "补逐阶段 checkpoint、参数/存储成本、耗时与显存记录，再启动 seed=42 的四分支核心训练。",
          "正式结果稳定后补训练 seed=43、44；不得随训练种子重抽数据。", "",
          "远端日志：/var/log/portal/continual_v1_validate.log", "",
          "完整产物：/workspace/dynamic_lora/outputs/continual_v1_20261215/"]
(OUT/"REPORT.md").write_text("\n".join(lines)+"\n")
print(json.dumps(result,indent=2))
