"""Audit independent-seed replication and quantify paired rescue/harm."""
import json
from pathlib import Path
from collections import Counter


def main():
    from experiments.horizon_dataset.run_dataset import ROOT,read
    from experiments.horizon_dataset.selection import key
    from experiments.denoising_horizon.node_io import sha256_file
    from experiments.task_horizon.collection import checked_branch,branch_path
    from experiments.horizon_repeat_validation.run import check_pair,select_rows
    from experiments.horizon_repeat_validation.report import analyze
    run=ROOT/"experiments/horizon_repeat_validation/runs/repeat6_ae231352b3"
    experiment=read(run/"experiment.json")
    identity=experiment["identity"]
    assert key({k:v for k,v in experiment.items() if k!="identity"})==identity
    for name,digest in {**experiment["base_code"],**experiment["code"]}.items():
        assert sha256_file(ROOT/name)==digest,name
    assert sha256_file(ROOT/"experiments/task_horizon/collection_workers/engine.py")==experiment["engine_sha256"]
    source=Path(experiment["source"])
    assert read(source/"experiment.json")["identity"]==experiment["source_identity"]
    assert select_rows(read(source/"summary.json")["starts"])==experiment["plan"]
    for name,digest in experiment["source_branch_hashes"].items():
        assert sha256_file(source/name)==digest,name
    assert experiment["repeat_indices"]==list(range(3,9))
    values={}
    for row in experiment["plan"]:
        assert sha256_file(Path(experiment["config"]["collection_dir"])/f"episode_{row['frame']:07d}.npz")==row["frame_sha256"]
        ref=read(source/"branches"/row["start_id"]/"r00_h12.json")
        old_seeds={read(source/"branches"/row["start_id"]/f"r{r:02d}_h12.json")["policy_seed"] for r in range(3)}
        new_seeds=set()
        for repeat in experiment["repeat_indices"]:
            for h in (9,12,15):
                value=checked_branch(branch_path(run,row,repeat,h),experiment,row,repeat,h,row["frame_sha256"])
                assert all(value[f]==ref[f] for f in ("initial_obs_sha256","feature_sha256"))
                assert value["policy_seed"] not in old_seeds
                values[row["start_id"],repeat,h]=value
            new_seeds.add(values[row["start_id"],repeat,12]["policy_seed"])
            check_pair(values,row,repeat)
        assert len(new_seeds)==6
    assert len(values)==3798
    report=read(run/"report.json")
    assert analyze(experiment,values)==report
    details={}
    for split in ("train","validation"):
        for cohort in ("different","ordinary"):
            rows=[r for r in report["starts"] if r["split"]==split and r["cohort"]==cohort]
            successes=[]; both=[]; rescues=breaks=0
            for row in rows:
                for repeat in experiment["repeat_indices"]:
                    a=values[row["start_id"],repeat,row["old_choice"]]
                    b=values[row["start_id"],repeat,12]
                    rescues+=int(a["success"] and not b["success"])
                    breaks+=int(b["success"] and not a["success"])
                    if a["success"] and b["success"]:both.append((a,b))
            positive=[r for r in rows if r["old"][str(r["old_choice"])]["successes"]>r["old"]["12"]["successes"]]
            details[split+"/"+cohort]=dict(rescues=rescues,breaks=breaks,
                choices=dict(Counter(r["old_choice"] for r in rows)),
                old_positive=dict(starts=len(positive),old_gain=sum(r["old"][str(r["old_choice"])]["successes"]-r["old"]["12"]["successes"] for r in positive),
                    new_gain=sum(r["selected_success_delta"] for r in positive)),
                common_success=dict(trials=len(both),selected_calls=sum(a["predictions"] for a,b in both),
                    baseline_calls=sum(b["predictions"] for a,b in both),selected_steps=sum(a["steps"] for a,b in both),baseline_steps=sum(b["steps"] for a,b in both)),
                improved_starts=sum(r["selected_success_delta"]>0 for r in rows),
                worsened_starts=sum(r["selected_success_delta"]<0 for r in rows),
                tied_starts=sum(r["selected_success_delta"]==0 for r in rows))
    examples=[{k:r[k] for k in ("start_id","split","cohort","task","old_choice","old","new","selected_success_delta")} for r in report["starts"] if r["cohort"]=="ordinary" and r["selected_success_delta"]<0]
    top=sorted(report["starts"],key=lambda r:r["selected_success_delta"])
    output=dict(audited_branches=len(values),audited_source_branches=len(experiment["source_branch_hashes"]),
        details=details,ordinary_harm=examples,
        largest_changes=[{k:r[k] for k in ("start_id","split","task","old_choice","selected_success_delta")} for r in top[:5]+top[-5:]])
    (run/"analysis_2026-11-19.json").write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=="__main__":main()
