"""Exploratory offline ablations; never writes deployment models or benchmark results.

Predeclared candidates: task shrinkage, strongly regularized ridge, task residual
ridge, and a shallow forest with separate success/cost targets. Thresholds use
training recording-group OOF only. Held data is exploratory, not a fresh test.
"""
import json
from pathlib import Path
from collections import Counter
import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.task_horizon.selector import estimator, MARGINS
from experiments.task_horizon.policy import HORIZONS, choose
from experiments.denoising_horizon.node_io import sha256_file


def main():
    root = Path(__file__).resolve().parents[1]
    run = root / "runs/starts900_r3_46bb986f74"
    read = lambda p: json.loads(p.read_text(encoding="utf-8"))
    rows = read(run / "summary.json")["starts"]
    bundle = joblib.load(run / "selector.joblib")
    assert bundle["summary_sha256"] == sha256_file(run / "summary.json")
    x = []
    for r in rows:
        path = run / "starts" / (r["start_id"] + ".pt")
        assert sha256_file(path) == r["feature_file_sha256"]
        x.append(torch.load(path, map_location="cpu", weights_only=False)["vector"])
    x = np.stack(x)
    tasks = np.array([r["task"] for r in rows])
    groups = np.array([r["recording"] for r in rows])
    fit = np.array([i for i,r in enumerate(rows) if r["split"] == "train"])
    held = np.array([i for i,r in enumerate(rows) if r["split"] == "validation"])
    assert not set(groups[fit]) & set(groups[held])
    success = np.array([[r["by_horizon"][str(h)]["successes"] for h in HORIZONS] for r in rows])
    calls = np.array([[r["by_horizon"][str(h)]["predictions"] for h in HORIZONS] for r in rows])
    utility = success/3 - .05*calls/90
    y = utility[:,[0,2]] - utility[:,[1]]
    ds = (success[:,[0,2]]-success[:,[1]])/3
    dc = (calls[:,[0,2]]-calls[:,[1]])/90
    def metrics(ids, chosen):
        return dict(successes=int(success[ids,chosen].sum()),calls=int(calls[ids,chosen].sum()),
            utility=float(utility[ids,chosen].mean()),choices=dict(Counter(str(HORIZONS[j]) for j in chosen)))
    def task_mean(a,b,target):
        # Ten zero-advantage pseudo-observations shrink sparse task estimates toward fixed12.
        table = {t: target[a[tasks[a]==t]].sum(0)/(sum(tasks[a]==t)+10) for t in set(tasks[a])}
        return np.stack([table.get(t,np.zeros(target.shape[1])) for t in tasks[b]])
    def predict(kind,a,b):
        if kind == "original_mlp":
            return estimator(len(a)).fit(x[a],y[a]).predict(x[b])
        if kind == "task_shrink":
            return task_mean(a,b,y)
        pca = PCA(n_components=32,svd_solver="full").fit(x[a,:1536])
        xa = np.column_stack([pca.transform(x[a,:1536]),x[a,1536:]])
        xb = np.column_stack([pca.transform(x[b,:1536]),x[b,1536:]])
        scaler = StandardScaler().fit(xa)
        xa,xb = scaler.transform(xa),scaler.transform(xb)
        if kind == "ridge":
            return Ridge(alpha=1000).fit(xa,y[a]).predict(xb)
        if kind == "task_residual_ridge":
            residual = y[a]-task_mean(a,a,y)
            return task_mean(a,b,y)+Ridge(alpha=1000).fit(xa,residual).predict(xb)
        if kind == "forest_success_cost":
            options = dict(n_estimators=128,max_depth=5,min_samples_leaf=25,max_features=.7,random_state=416,n_jobs=1)
            ps = ExtraTreesRegressor(**options).fit(xa,ds[a]).predict(xb)
            pc = ExtraTreesRegressor(**options).fit(xa,dc[a]).predict(xb)
            return ps-.05*pc
        raise ValueError(kind)
    baseline = metrics(fit,np.ones(len(fit),int))
    report = dict(scope="exploratory_offline_not_benchmark",train_baseline=baseline,
        held_baseline=metrics(held,np.ones(len(held),int)),candidates={},task_support={})
    for task in sorted(set(tasks)):
        a,b = fit[tasks[fit]==task],held[tasks[held]==task]
        report["task_support"][task] = dict(train=len(a),held=len(b),train_recordings=len(set(groups[a])),
            held_recordings=len(set(groups[b])),train_successes=success[a].sum(0).tolist(),held_successes=success[b].sum(0).tolist())
    pca = bundle["task_multimodal"]["model"].steps[0][1].named_transformers_["condition"]
    report["original_pca32_variance_retained"] = float(pca.explained_variance_ratio_.sum())
    with threadpool_limits(limits=1):
        for kind in ("original_mlp","task_shrink","ridge","task_residual_ridge","forest_success_cost"):
            print("[probe]",kind,flush=True)
            oof = np.zeros((len(fit),2))
            for a,b in GroupKFold(n_splits=5,shuffle=True,random_state=416).split(fit,groups=groups[fit]):
                oof[b] = predict(kind,fit[a],fit[b])
                oof[b[~np.isin(tasks[fit[b]],tasks[fit[a]])]] = 0
            best_margin,best,best_rank = None,baseline,(baseline["utility"],0)
            table = []
            for margin in MARGINS:
                chosen = np.array([HORIZONS.index(choose(v,margin)) for v in oof])
                m = metrics(fit,chosen)
                table.append(dict(margin=margin,**m))
                rank=(m["utility"],-int((chosen!=1).sum()))
                if m["successes"]>=baseline["successes"] and rank>best_rank:
                    best_margin,best,best_rank=margin,m,rank
            pred = predict(kind,fit,held)
            pred[~np.isin(tasks[held],tasks[fit])] = 0
            chosen = np.array([HORIZONS.index(choose(v,best_margin)) for v in pred])
            delta = success[held,chosen]-success[held,1]
            # Descriptive recording-cluster bootstrap; only seven held recordings.
            rng = np.random.default_rng(416)
            group_ids = sorted(set(groups[held]))
            totals=np.array([delta[groups[held]==g].sum() for g in group_ids])
            sizes=np.array([3*sum(groups[held]==g) for g in group_ids])
            idx=rng.integers(0,len(group_ids),size=(5000,len(group_ids)))
            bootstrap=totals[idx].sum(1)/sizes[idx].sum(1)
            report["candidates"][kind]=dict(margin=best_margin,train_oof=best,held=metrics(held,chosen),
                held_success_delta_cluster95=np.quantile(bootstrap,[.025,.975]).tolist(),
                oof_mse=float(np.mean((oof-y[fit])**2)),zero_mse=float(np.mean(y[fit]**2)),
                held_mse=float(np.mean((pred-y[held])**2)),held_zero_mse=float(np.mean(y[held]**2)),
                thresholds=table)
    path=run / "alternative_probes_2026-11-12.json"
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"pca_variance":report["original_pca32_variance_retained"],
        "candidates":{k:{a:b for a,b in v.items() if a!="thresholds"} for k,v in report["candidates"].items()}},indent=2))


if __name__ == "__main__":
    main()
