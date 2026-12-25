"""Descriptive feature coverage audit. No policy fitting or benchmark tuning."""
import json
from pathlib import Path
import joblib
import torch
import numpy as np
from sklearn.metrics import pairwise_distances
from threadpoolctl import threadpool_limits
from experiments.denoising_horizon.node_io import sha256_file


def main():
    run=Path(__file__).resolve().parents[1]/"runs/starts900_r3_46bb986f74"
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    rows=read(run/"summary.json")["starts"]
    def load(path,expected):
        assert sha256_file(path)==expected
        return torch.load(path,map_location="cpu",weights_only=False)
    x=np.stack([load(run/"starts"/(r["start_id"]+".pt"),r["feature_file_sha256"])["vector"] for r in rows])
    task=np.array([r["task"] for r in rows]); group=np.array([r["recording"] for r in rows])
    fit=np.array([i for i,r in enumerate(rows) if r["split"]=="train"])
    held=np.array([i for i,r in enumerate(rows) if r["split"]=="validation"])
    z,zt,position=[],[],[]
    for i in range(1000):
        row=read(run/"closed"/f"{i:04d}_task_multimodal.json")
        v=load(run/"closed_features"/f"{i:04d}_task_multimodal.pt",row["features_file_sha256"])
        z.extend(v["vectors"]);zt.extend(v["tasks"]);position.extend(range(len(v["tasks"])))
    z=np.stack(z);zt=np.array(zt);position=np.array(position)
    bundle=joblib.load(run/"selector.joblib")
    pre=bundle["task_multimodal"]["model"][:-1]
    with threadpool_limits(limits=1):
        a,b=pre.transform(x),pre.transform(z)
        report=dict(scope="descriptive_only_not_causal_or_policy_training",metrics={})
        for name,sl in (("fused_pca32",slice(0,32)),("robot15",slice(32,47))):
            d=pairwise_distances(a[:,sl],a[fit,sl])
            d[task[:,None]!=task[fit][None,:]]=np.inf
            # Same task, different source recording; exclude self/nearby recordings in calibration.
            d[group[:,None]==group[fit][None,:]]=np.inf
            e=pairwise_distances(b[:,sl],a[fit,sl])
            e[zt[:,None]!=task[fit][None,:]]=np.inf
            nd,ne=d.min(1),e.min(1)
            thresholds={t:np.quantile(nd[fit[task[fit]==t]],.95) for t in set(task[fit])}
            def summarize(vals,tasks):
                threshold=np.array([thresholds.get(t,np.inf) for t in tasks])
                return dict(n=len(vals),median=float(np.median(vals)),p95=float(np.quantile(vals,.95)),
                    fraction_above_task_train95=float(np.mean(vals>threshold)),
                    median_ratio_to_task_train95=float(np.median(vals/threshold)))
            report["metrics"][name]=dict(train_other_recording=summarize(nd[fit],task[fit]),
                held=summarize(nd[held],task[held]),benchmark_first=summarize(ne[position==0],zt[position==0]),
                benchmark_later=summarize(ne[position>0],zt[position>0]))
    report["limitations"]=["Distance is a proxy; no proof that shift causes horizon errors.",
        "PCA/scaling fitted on training data; train distance calibration is in-sample preprocessing.",
        "Small per-task samples make 95% thresholds unstable; benchmark states are correlated.",
        "Later tasks are conditioned on reaching them; no causal early-vs-late comparison."]
    (run/"state_coverage_2026-11-12.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
