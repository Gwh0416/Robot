"""Validate old horizon choices on new paired seeds; never trains a policy."""
import argparse
from collections import Counter
from pathlib import Path
import json
import os


def select_rows(rows, ordinary_train=60, ordinary_held=30):
    from experiments.horizon_dataset.selection import key
    selected=[]
    for split, count in (("train",ordinary_train),("validation",ordinary_held)):
        candidates=[r for r in rows if r["split"]==split]
        different=[r for r in candidates if len({v["successes"] for v in r["by_horizon"].values()})>1]
        ordinary=[r for r in candidates if r not in different]
        ordinary=sorted(ordinary,key=lambda r:key((41620261116,r["start_id"])))[:count]
        for r in different+ordinary:
            r=dict(r,cohort="different" if r in different else "ordinary")
            # Freeze a choice using OLD labels only; ties retain 12.
            r["old_choice"]=max((12,9,15),key=lambda h:r["by_horizon"][str(h)]["successes"]
                -.05*r["by_horizon"][str(h)]["predictions"]/30)
            selected.append(r)
    return selected


def check_pair(values, row, repeat):
    paired=[values[row["start_id"],repeat,h] for h in (9,12,15) if (row["start_id"],repeat,h) in values]
    for field in ("initial_obs_sha256","feature_sha256","first_plan_sha256","prefix_steps","prefix_sha256"):
        if len({v[field] for v in paired})>1:
            raise ValueError(f"Unpaired branch: {row['start_id']} r={repeat} {field}")


def collect(output, experiment, source, workers, progress):
    from experiments.task_horizon.collection import checked_branch, branch_path, branch_identity
    from experiments.denoising_horizon.node_io import save_json, fingerprint
    from experiments.horizon_dataset.run_dataset import read
    from experiments.task_horizon.runtime import runtime
    from experiments.task_horizon.collection_workers.engine import execute
    from threadpoolctl import threadpool_limits
    values={}
    jobs=[]
    for row in experiment["plan"]:
        reference=read(source/"branches"/row["start_id"]/"r00_h12.json")
        for repeat in experiment["repeat_indices"]:
            for h in (9,12,15):
                path=branch_path(output,row,repeat,h)
                if path.exists():
                    v=checked_branch(path,experiment,row,repeat,h,row["frame_sha256"])
                    if any(v[f]!=reference[f] for f in ("initial_obs_sha256","feature_sha256")):
                        raise ValueError("New repeat did not restore the original state/features")
                    values[row["start_id"],repeat,h]=v
                else:
                    jobs.append((row,repeat,h))
            check_pair(values,row,repeat)
    total=len(experiment["plan"])*len(experiment["repeat_indices"])*3
    progress("collection",done=len(values),total=total)
    print(f"[resume] {len(values)}/{total}; workers={workers}",flush=True)
    def completed(row,repeat,h,value,vector):
        reference=read(source/"branches"/row["start_id"]/"r00_h12.json")
        if fingerprint(vector)!=value["feature_sha256"] or any(value[f]!=reference[f]
                for f in ("initial_obs_sha256","feature_sha256")):
            raise ValueError("New repeat did not restore the original state/features")
        value=dict(value,identity=branch_identity(experiment,row,repeat,h,row["frame_sha256"]))
        ident=(row["start_id"],repeat,h)
        if ident in values:
            raise ValueError("Refusing duplicate branch")
        values[ident]=value
        check_pair(values,row,repeat)
        path=branch_path(output,row,repeat,h)
        save_json(path,value)
        checked_branch(path,experiment,row,repeat,h,row["frame_sha256"])
        progress("collection",done=len(values),total=total)
        print(f"[repeat {len(values)}/{total}] {row['start_id']} r={repeat} h={h} success={value['success']}",flush=True)
    if jobs:
        with runtime(experiment["config"],training=True,with_env=False) as (model,env,oracle,condition), threadpool_limits(limits=1):
            execute(model,condition,experiment["config"],jobs,workers,completed)
    return values


def main():
    from experiments.task_horizon.run import trained_run, benchmark_inputs, code_hashes
    from experiments.horizon_dataset.run_dataset import ROOT, read, now
    from experiments.horizon_dataset.selection import key
    from experiments.denoising_horizon.node_io import sha256_file, save_json, RunLock
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_run",type=Path,default=ROOT/"experiments/task_horizon/runs/starts900_r3_46bb986f74")
    parser.add_argument("--num_workers",type=int,default=4)
    parser.add_argument("--plan_only",action="store_true")
    parser.add_argument("--analyze_only",action="store_true")
    parser.add_argument("--smoke",action="store_true",help="2 starts x 1 new repeat; wiring only")
    args=parser.parse_args()
    if args.num_workers<1: parser.error("num_workers must be positive")
    os.chdir(ROOT)
    source,original=trained_run(args.source_run.resolve(),False)
    benchmark_inputs(original["config"])
    summary=read(source/"summary.json")
    if not summary["complete"] or original["config"]["repeats"]!=3:
        raise ValueError("Requires completed three-repeat source")
    import joblib
    if joblib.load(source/"selector.joblib")["summary_sha256"]!=sha256_file(source/"summary.json"):
        raise ValueError("Source summary changed")
    plan=select_rows(summary["starts"])
    if args.smoke: plan=plan[:2]
    repeats=[3] if args.smoke else list(range(3,9))
    cfg=original["config"]
    for name,digest in cfg["training_files"].items():
        if sha256_file(Path(cfg["collection_dir"])/name)!=digest:
            raise ValueError(f"Training metadata changed: {name}")
    # Validate every selected historical branch and ensure the selection labels are authentic.
    from experiments.task_horizon.collection import checked_branch, branch_path
    hashes={}
    for row in plan:
        if sha256_file(Path(cfg["collection_dir"])/f"episode_{row['frame']:07d}.npz")!=row["frame_sha256"]:
            raise ValueError("Source frame changed")
        for h in (9,12,15):
            old=[]
            for r in range(3):
                path=branch_path(source,row,r,h)
                old.append(checked_branch(path,original,row,r,h,row["frame_sha256"]))
                hashes[str(path.relative_to(source))]=sha256_file(path)
            for field in ("steps","predictions"):
                if sum(v[field] for v in old)!=row["by_horizon"][str(h)][field]:
                    raise ValueError("Source summary differs from branches")
            if sum(v["success"] for v in old)!=row["by_horizon"][str(h)]["successes"]:
                raise ValueError("Source successes differ from summary")
    experiment=dict(source=str(source),source_identity=original["identity"],config=cfg,plan=plan,
        repeat_indices=repeats,source_branch_hashes=hashes,smoke=args.smoke,
        base_code=code_hashes(),code={str(p.relative_to(ROOT)):sha256_file(p) for p in Path(__file__).parent.glob("*.py")},
        engine_sha256=sha256_file(ROOT/"experiments/task_horizon/collection_workers/engine.py"))
    experiment["identity"]=key(experiment)
    output=Path(__file__).parent/"runs"/(("smoke_" if args.smoke else "repeat6_")+experiment["identity"][:10])
    print(json.dumps(dict(output=str(output),starts=len(plan),new_branches=len(plan)*len(repeats)*3,
        repeat_indices=repeats,cohorts=dict(Counter(r["split"]+"/"+r["cohort"] for r in plan))),indent=2),flush=True)
    if args.plan_only:return
    with RunLock(output):
        path=output/"experiment.json"
        if path.exists() and read(path)!=experiment: raise ValueError("Experiment identity changed")
        save_json(path,experiment)
        def progress(stage,**fields): save_json(output/"status.json",dict(stage=stage,updated=now(),**fields))
        try:
            if args.analyze_only:
                values={}
                for row in plan:
                    for r in repeats:
                        for h in (9,12,15):
                            values[row["start_id"],r,h]=checked_branch(branch_path(output,row,r,h),experiment,row,r,h,row["frame_sha256"])
                        check_pair(values,row,r)
            else:
                values=collect(output,experiment,source,args.num_workers,progress)
            from .report import analyze, markdown
            report=analyze(experiment,values)
            save_json(output/"report.json",report)
            (output/"report.md").write_text(markdown(report),encoding="utf-8")
            progress("complete",done=len(values),total=len(plan)*len(repeats)*3)
            print("[DONE]",output/"report.json",flush=True)
        except BaseException as exc:
            progress("interrupted" if isinstance(exc,KeyboardInterrupt) else "failed",error=repr(exc))
            raise


if __name__=="__main__":main()
