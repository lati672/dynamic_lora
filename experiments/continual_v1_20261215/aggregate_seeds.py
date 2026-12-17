"""Audit all three frozen-data runs and report sample SD across training seeds."""
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import datetime,timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"outputs/continual_v1_20261215"
OUT=BASE/"three_seed_summary"
SEEDS=[42,43,44]
BRANCHES=["full","single","stacked_no_orth","stacked_orth"]
TASKS=["mnli","qqp","sst2","siqa","winogrande","fever"]
METRICS=["accuracy_percent","forgetting_acquired_pp","forgetting_best_pp","bwt_pp"]
RESOURCES=["wall_minutes","train_minutes","eval_minutes","save_reload_minutes",
           "peak_train_allocated_gib","peak_train_reserved_gib","peak_eval_allocated_gib",
           "checkpoint_gib","optimizer_steps","train_examples","train_tokens",
           "final_trainable_parameters","final_adapter_parameters"]


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def csv_write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def stats(values):
    assert len(values)==3 and all(math.isfinite(v) for v in values)
    return statistics.mean(values),statistics.stdev(values)


def audit_run(seed,baseline,template):
    directory=BASE/f"formal_seed{seed}"
    assert read(directory/"queue_status.json")["status"]=="completed"
    manifest=read(directory/"run_manifest.json")
    assert manifest["seed"]==seed and manifest.get("data_seed",42)==42
    assert manifest["data_manifest_sha256"]==baseline["data_manifest_sha256"]==digest(BASE/"data_manifest.json")
    assert manifest["source_lock"]==baseline["source_lock"]
    assert all(manifest[k]==baseline[k] for k in ["gpu","torch","cuda"])
    for relative,sha in manifest["code_sha256"].items():
        assert digest(directory/"code_snapshot"/Path(relative).name)==sha
    for relative in ["run_intruder_experiment.py","intruder_experiment/modeling.py"]:
        assert manifest["code_sha256"][relative]==baseline["code_sha256"][relative]
    if seed!=42:
        for name in ["formal.py","disk_budget.py"]:
            relative="experiments/continual_v1_20261215/"+name
            assert manifest["code_sha256"][relative]==digest(BASE/"repeat_seeds43_44/code_snapshot"/name)
    planned=read(directory/"planned_configs.json")
    for branch in BRANCHES:
        assert set(planned[branch])==set(template[branch])
        changes={k for k in template[branch] if planned[branch][k]!=template[branch][k]}
        assert changes<= {"seed","output_dir"},changes
        assert planned[branch]["seed"]==seed and planned[branch]["data_seed"]==42
    records,finals,matrices=[],[],[]
    for branch in BRANCHES:
        path=directory/branch
        method="full_finetune" if branch=="full" else "single_lora" if branch=="single" else "stacked_lora"
        completed=read(path/"completed.json")
        train=read(path/"training_resources.json")
        evaluation=read(path/"evaluation_resources.json")
        checkpoints=read(path/"checkpoint_records.json")
        rows=list(csv.DictReader((path/method/"results.csv").open()))
        assert completed["passed"] and len(train)==len(checkpoints)==6 and len(rows)==len(evaluation)==21
        expected={(stage,task) for i,stage in enumerate(TASKS) for task in TASKS[:i+1]}
        scores={(r["stage"],r["eval_task"]):float(r["accuracy"]) for r in rows}
        ev={(r["after_task"],r["eval_task"]):r for r in evaluation}
        assert set(scores)==set(ev)==expected
        for r in rows:
            value=float(r["accuracy"])
            assert 0<=value<=1 and math.isfinite(float(r["loss"]))
            assert math.isclose(value,ev[r["stage"],r["eval_task"]]["accuracy"],abs_tol=1e-12)
            assert ev[r["stage"],r["eval_task"]]["dtype"]=="float32"
            matrices.append({"seed":seed,"branch":branch,"stage":r["stage"],"eval_task":r["eval_task"],"accuracy_percent":100*value})
        for r in train:
            assert r["frozen_parameters_unchanged"]
            assert r["optimizer_steps"]==(2000 if branch=="full" else 4000)
        for r in checkpoints:
            ckpt=Path(r["checkpoint"])
            assert r["reload_predictions_exact"] and (ckpt/"model.pt").stat().st_size>0
            md=read(ckpt/"metadata.json")
            assert md["seed"]==seed and md["data_seed"]==42
            assert md["data_manifest_sha256"]==baseline["data_manifest_sha256"]
            assert md["model_revision"]==baseline["source_lock"]["model"]["revision"]
            assert md["evaluation_dtype"]=="float32" and md["adapter_eval_mode"]=="all"
            if branch!="full":assert md["checkpoint_format"]=="adapter_only_v1"
        final=[scores[TASKS[-1],t] for t in TASKS]
        acquired=[scores[t,t]-scores[TASKS[-1],t] for t in TASKS[:-1]]
        best=[max(scores[s,t] for s in TASKS[i:])-scores[TASKS[-1],t] for i,t in enumerate(TASKS[:-1])]
        values={"final_average_accuracy":sum(final)/6,"forgetting_acquired":sum(acquired)/5,
                "forgetting_best":sum(best)/5,"bwt":-sum(acquired)/5}
        assert all(math.isclose(completed[k],v,abs_tol=1e-12) for k,v in values.items())
        for task,value in zip(TASKS,final):
            count=ev[TASKS[-1],task]["examples"]
            assert count==(872 if task=="sst2" else 1000)
            assert math.isclose(round(value*count)/count,value,abs_tol=1e-12)
            finals.append({"seed":seed,"branch":branch,"task":task,"accuracy_percent":value*100,"examples":count})
        storage=sum(p.stat().st_size for r in checkpoints for p in Path(r["checkpoint"]).rglob("*") if p.is_file())
        records.append({"seed":seed,"branch":branch,"accuracy_percent":100*values["final_average_accuracy"],
            "forgetting_acquired_pp":100*values["forgetting_acquired"],"forgetting_best_pp":100*values["forgetting_best"],"bwt_pp":100*values["bwt"],
            "wall_minutes":completed["seconds"]/60,"train_minutes":sum(r["seconds"] for r in train)/60,
            "eval_minutes":sum(r["seconds"] for r in evaluation)/60,"save_reload_minutes":sum(r["seconds_including_reload"] for r in checkpoints)/60,
            "peak_train_allocated_gib":max(r["peak_allocated_gib"] for r in train),"peak_train_reserved_gib":max(r["peak_reserved_gib"] for r in train),
            "peak_eval_allocated_gib":max(r["peak_allocated_gib"] for r in evaluation),"checkpoint_gib":storage/2**30,
            "optimizer_steps":sum(r["optimizer_steps"] for r in train),"train_examples":sum(r["examples"] for r in train),
            "train_tokens":sum(r["tokens"] for r in train),"final_trainable_parameters":train[-1]["trainable_parameters"],
            "final_adapter_parameters":train[-1]["adapter_parameters"]})
    return records,finals,matrices


def main():
    queue=BASE/"repeat_seeds43_44"
    assert read(queue/"queue_status.json")["status"]=="completed"
    executions={str(seed):read(queue/f"seed{seed}_execution.json") for seed in [43,44]}
    assert all(r["exit_code"]==0 for r in executions.values())
    baseline=read(BASE/"formal_seed42/run_manifest.json")
    template=read(BASE/"formal_seed42/planned_configs.json")
    all_rows,all_finals,all_matrices=[],[],[]
    for seed in SEEDS:
        rows,finals,matrices=audit_run(seed,baseline,template)
        all_rows.extend(rows);all_finals.extend(finals);all_matrices.extend(matrices)
    metrics,resources,task_stats,matrix_stats=[],[],[],[]
    for branch in BRANCHES:
        rows=[r for r in all_rows if r["branch"]==branch]
        m,r={"branch":branch,"n":3},{"branch":branch,"n":3}
        for key in METRICS:
            m[key+"_mean"],m[key+"_sample_std"]=stats([v[key] for v in rows])
        for key in RESOURCES:
            r[key+"_mean"],r[key+"_sample_std"]=stats([v[key] for v in rows])
        r["wall_hours_total"]=sum(v["wall_minutes"] for v in rows)/60
        r["checkpoint_gib_total"]=sum(v["checkpoint_gib"] for v in rows)
        r["train_allocated_gib_max"]=max(v["peak_train_allocated_gib"] for v in rows)
        assert all(len({v[k] for v in rows})==1 for k in ["optimizer_steps","train_examples","train_tokens","final_trainable_parameters","final_adapter_parameters"])
        metrics.append(m);resources.append(r)
        for task in TASKS:
            mu,sd=stats([v["accuracy_percent"] for v in all_finals if v["branch"]==branch and v["task"]==task])
            task_stats.append({"branch":branch,"task":task,"n":3,"accuracy_percent_mean":mu,"accuracy_percent_sample_std":sd})
        for i,stage in enumerate(TASKS):
            for task in TASKS[:i+1]:
                mu,sd=stats([v["accuracy_percent"] for v in all_matrices if v["branch"]==branch and v["stage"]==stage and v["eval_task"]==task])
                matrix_stats.append({"branch":branch,"stage":stage,"eval_task":task,"n":3,"accuracy_percent_mean":mu,"accuracy_percent_sample_std":sd})
    paired=[]
    for seed in SEEDS:
        a=next(r for r in all_rows if r["seed"]==seed and r["branch"]=="stacked_no_orth")
        b=next(r for r in all_rows if r["seed"]==seed and r["branch"]=="stacked_orth")
        paired.append({"seed":seed,**{k+"_orth_minus_no_orth":b[k]-a[k] for k in METRICS}})
    paired_stats={k:dict(zip(["mean","sample_std"],stats([r[k] for r in paired]))) for k in paired[0] if k!="seed"}
    supervisor=Path("/var/log/supervisor/supervisord.log").read_text().splitlines()
    exits={}
    for service in ["continual_seed42","continual_seed43_44"]:
        matching=[l for l in supervisor if f"exited: {service} (" in l]
        assert matching and "exit status 0; expected" in matching[-1]
        exits[service]=matching[-1]
    logs=[BASE/"repeat_seeds43_44/seed43.log",BASE/"repeat_seeds43_44/seed44.log",Path("/var/log/portal/continual_seed42.log"),Path("/var/log/portal/continual_seed43_44.log")]
    errors=[];warnings=[]
    for path in logs:
        for line in path.read_text().splitlines():
            if re.search(r"Traceback|RuntimeError|AssertionError|CUDA error|out of memory|nonfinite|Error:",line,re.I):errors.append({"file":str(path),"line":line})
            if "Warning" in line or "deprecated" in line:warnings.append(line)
    finished=datetime.strptime(exits["continual_seed43_44"][:19],"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Australia/Sydney"))
    audit={"seeds":SEEDS,"data_seed":42,"data_manifest_sha256":baseline["data_manifest_sha256"],"frozen_config_comparison_passed":True,
           "aggregation_script_sha256":digest(Path(__file__)),
           "checkpoint_reload_checks_passed":72,"stage_eval_cells":252,"errors":errors,"warnings":list(dict.fromkeys(warnings)),
           "supervisor_exits":exits,"seed_executions":executions,"finished_sydney":finished.isoformat(),
           "gpu":baseline["gpu"],"torch":baseline["torch"],"cuda":baseline["cuda"],
           "sample_std_ddof":1,"sample_size":3,"paired_orth_minus_no_orth":paired_stats,
           "disk_cleanup":read(BASE/"disk_cleanup.json") if (BASE/"disk_cleanup.json").exists() else []}
    OUT.mkdir(exist_ok=True)
    for name,rows in [("per_seed_metrics.csv",all_rows),("metrics_mean_std.csv",metrics),("resources_mean_std.csv",resources),
                      ("final_task_accuracy_per_seed.csv",all_finals),("final_task_accuracy_mean_std.csv",task_stats),
                      ("stage_accuracy_per_seed.csv",all_matrices),("stage_accuracy_mean_std.csv",matrix_stats),("paired_orth_effect.csv",paired)]:csv_write(name,rows)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    lines=["# 三训练种子汇总：42、43、44","",f"最后完成时间（悉尼）：{finished:%Y-%m-%d %H:%M:%S}。两个 Supervisor 服务均正常退出码 0。",
        f"独立审计 12 个分支、72 个阶段 checkpoint、252 个评估格；错误匹配行数：{len(errors)}。","",
        "均值 ± 样本标准差，n=3、ddof=1。标准差表示固定数据划分下的训练随机性，不包含重新抽样数据的不确定性。",
        "准确率是每个 seed 的六任务等权平均后再跨 seed 汇总；遗忘/BWT 对前五个任务平均后再跨 seed 汇总。","",
        "| 分支 | 平均准确率 % | 习得后减最终遗忘 pp | 历史最佳减最终遗忘 pp | BWT pp |","|---|---:|---:|---:|---:|"]
    for row in metrics:
        lines.append("| "+row["branch"]+" | "+" | ".join(f"{row[k+'_mean']:.2f} ± {row[k+'_sample_std']:.2f}" for k in METRICS)+" |")
    lines += ["","习得后遗忘 = mean(R[i,i]−R[T,i])；历史最佳遗忘 = mean(max_t R[t,i]−R[T,i])；BWT 为前者的相反数。",
        "t 从任务习得时刻到最终时刻，T=6；遗忘与 BWT 均排除最后任务。","",
        "## 最终逐任务准确率 %","","| 分支 | MNLI | QQP | SST-2 | SIQA | WinoGrande | FEVER |","|---|---:|---:|---:|---:|---:|---:|"]
    for branch in BRANCHES:
        values=[next(r for r in task_stats if r["branch"]==branch and r["task"]==t) for t in TASKS]
        lines.append("| "+branch+" | "+" | ".join(f"{r['accuracy_percent_mean']:.2f} ± {r['accuracy_percent_sample_std']:.2f}" for r in values)+" |")
    lines += ["","每任务评估 1000 条，SST-2 为 872 条。任务已知、独立分类头；stacked 评估启用该节点累计全部适配器。","",
        "## 资源开销","","| 分支 | 每 seed 墙钟分钟 | 每 seed 训练峰值分配 GiB | 三 seed 总墙钟小时 | 三 seed 检查点 GiB |","|---|---:|---:|---:|---:|"]
    for r in resources:
        lines.append(f"| {r['branch']} | {r['wall_minutes_mean']:.1f} ± {r['wall_minutes_sample_std']:.1f} | {r['peak_train_allocated_gib_mean']:.2f} ± {r['peak_train_allocated_gib_sample_std']:.2f} | {r['wall_hours_total']:.2f} | {r['checkpoint_gib_total']:.2f} |")
    lines += ["",f"硬件 {baseline['gpu']}，Torch {baseline['torch']}，CUDA {baseline['cuda']}。编码器/LoRA BF16 训练、分类头 FP32、分类评估 FP32；math SDPA，关闭 TF32。",
        "峰值是训练阶段 torch 已分配显存，不含重载峰值或其他进程；保留显存和评估峰值另见 CSV。",
        "墙钟包含初始化、训练、保存/重载与评估；三种子均为单 GPU 串行执行。Full FT 每任务 2 epochs，LoRA 4 epochs，预算不同。",
        "检查点存储为六阶段实际文件大小之和；LoRA 不重复计入共享基座，正式权重全部保留。",
        "参数容量、训练步数、样本/token 数及训练/评估耗时详见 per_seed_metrics.csv 和 resources_mean_std.csv。","",
        "## 配对正交效应与局限", ""]
    effect=paired_stats["accuracy_percent_orth_minus_no_orth"]
    lines += [f"相同 seed 下，有正交减无正交的最终平均准确率差：{effect['mean']:+.3f} ± {effect['sample_std']:.3f} 个百分点。",
        "仅有三个训练种子，未进行显著性推断；应结合逐种子差异解释，不据此声称稳定优胜。",
        "Single 与 Stacked 的累计适配器容量不同；正交收益只在匹配的两个 Stacked 分支之间比较。",
        "所有数据源 revision、样本索引/hash 与训练/评估核心代码均已和 seed=42 对照；各 run_manifest 和代码快照保留原位。",
        "具体警告、退出信息和临时权重清理清单见 audit.json。"]
    (OUT/"SUMMARY.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"metrics":metrics,"resources":resources,"audit":audit},indent=2))


if __name__=="__main__":
    main()
