"""Evaluate choices frozen on old labels against independent repeat indices."""
import numpy as np


def analyze(experiment,values):
    repeats=experiment["repeat_indices"]
    per_start=[]
    for row in experiment["plan"]:
        totals={str(h):dict(successes=sum(values[row["start_id"],r,h]["success"] for r in repeats),
            predictions=sum(values[row["start_id"],r,h]["predictions"] for r in repeats)) for h in (9,12,15)}
        h=str(row["old_choice"])
        per_start.append(dict(start_id=row["start_id"],split=row["split"],cohort=row["cohort"],
            recording=row["recording"],task=row["task"],old_choice=row["old_choice"],old=row["by_horizon"],new=totals,
            selected_success_delta=totals[h]["successes"]-totals["12"]["successes"],
            selected_call_delta=totals[h]["predictions"]-totals["12"]["predictions"]))
    report=dict(scope="smoke_wiring_only" if experiment["smoke"] else "independent_seed_replication",
        identity=experiment["identity"],groups={},starts=per_start,
        interpretation="Conditional on old-label selection; not a learned selector or full-1000 benchmark. New-data oracle is optimistic.")
    for split in ("train","validation"):
        for cohort in ("different","ordinary"):
            rows=[r for r in per_start if r["split"]==split and r["cohort"]==cohort]
            if not rows:continue
            ids=sorted({r["recording"] for r in rows})
            delta=np.array([sum(r["selected_success_delta"] for r in rows if r["recording"]==g) for g in ids])
            size=np.array([len(repeats)*sum(r["recording"]==g for r in rows) for g in ids])
            rng=np.random.default_rng(416)
            sample=rng.integers(len(ids),size=(5000,len(ids)))
            gains=delta[sample].sum(1)/size[sample].sum(1)
            old_positive=[r for r in rows if r["old"][str(r["old_choice"])]["successes"]>r["old"]["12"]["successes"]]
            report["groups"][split+"/"+cohort]=dict(starts=len(rows),recordings=len(ids),trials=len(rows)*len(repeats),
                fixed={str(h):{f:sum(r["new"][str(h)][f] for r in rows) for f in ("successes","predictions")} for h in (9,12,15)},
                old_choice={f:sum(r["new"][str(r["old_choice"])][f] for r in rows) for f in ("successes","predictions")},
                success_rate_delta=float(delta.sum()/size.sum()),cluster_bootstrap95=np.quantile(gains,[.025,.975]).tolist(),
                old_positive_starts=len(old_positive),replicated_positive=sum(r["selected_success_delta"]>0 for r in old_positive),
                now_tied=sum(r["selected_success_delta"]==0 for r in old_positive),now_negative=sum(r["selected_success_delta"]<0 for r in old_positive),
                new_oracle_successes_optimistic=sum(max(v["successes"] for v in r["new"].values()) for r in rows))
    return report


def markdown(report):
    lines=["# 新随机种子复现实验", "", "范围："+report["scope"], "",
        "旧步长选择已冻结；以下只统计新重复。各组由旧数据选取，不能合并当作总体性能或最终 1000 条基准。",
        "聚类 bootstrap 区间仅作描述，少量录制下尤其不稳定；不能把区间或单次净收益当作可靠性保证。", "",
        "| 分组 | 起点 | 新试验数 | 固定12成功 | 旧选择成功 | 成功率差 | 固定12调用 | 旧选择调用 | 旧正收益起点：复现/持平/反转 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for name,g in report["groups"].items():
        lines.append(f"| {name} | {g['starts']} | {g['trials']} | {g['fixed']['12']['successes']} | "
            f"{g['old_choice']['successes']} | {100*g['success_rate_delta']:.2f} 个百分点 | "
            f"{g['fixed']['12']['predictions']} | {g['old_choice']['predictions']} | "
            f"{g['replicated_positive']}/{g['now_tied']}/{g['now_negative']} |")
    lines += ["", "different：旧三次重复的成功次数存在步长差异；ordinary：成功次数相同的随机对照。",
        "validation 是 task_D_D/training 内按录制留出的开发起点，不是正式 task_ABC_D/validation。",
        "旧选择按旧成功数与调用成本选择；它不是可部署模型。新数据事后 oracle 仅是乐观参考。",
        "", "接下来先看旧正收益是否在新种子保留，再看是否可由初始特征预测。即使复现，也不代表选择器已经有效。"]
    return "\n".join(lines)+"\n"
