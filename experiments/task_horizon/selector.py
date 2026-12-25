from collections import Counter
import os

import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from experiments.denoising_horizon.node_io import save_json, sha256_file
from experiments.horizon_dataset.run_dataset import read
from .features import CONDITION_DIM, SCHEMA
from .policy import HORIZONS, choose

MARGINS = (0.0, 0.01, 0.02, 0.05, 0.1, None)


def estimator(n):
    transform = ColumnTransformer([
        ("condition", PCA(n_components=min(32, n - 1), svd_solver="full"), slice(0, CONDITION_DIM)),
        ("robot_and_task", "passthrough", slice(CONDITION_DIM, None)),
    ])
    return make_pipeline(transform, StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(32,), activation="tanh", solver="lbfgs",
                                      alpha=5.0, max_iter=400, random_state=416))


def lookup_fit(tasks, targets):
    return {str(t): targets[tasks == t].mean(0).tolist() for t in sorted(set(tasks))}


def lookup_predict(table, tasks):
    return np.array([table.get(str(t), [0.0, 0.0]) for t in tasks])


def train(output, experiment):
    summary = read(output / "summary.json")
    cfg = experiment["config"]
    if not summary["complete"] or summary["identity"] != experiment["identity"]:
        raise ValueError("Need complete whole-task branches before fitting")
    rows, vectors = summary["starts"], []
    for row in rows:
        path = output / "starts" / f"{row['start_id']}.pt"
        if sha256_file(path) != row["feature_file_sha256"]:
            raise ValueError("Task-start features changed")
        vectors.append(torch.load(path, map_location="cpu", weights_only=False)["vector"])
    x = np.stack(vectors)
    tasks = np.array([r["task"] for r in rows])
    groups = np.array([r["recording"] for r in rows])
    fit = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    held = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    if not len(held) or len(set(groups[fit])) < 5 or set(groups[fit]) & set(groups[held]):
        raise ValueError("Need at least five training recordings and disjoint held-out recordings")
    successes = np.array([[r["by_horizon"][str(h)]["successes"] for h in HORIZONS] for r in rows])
    calls = np.array([[r["by_horizon"][str(h)]["predictions"] for h in HORIZONS] for r in rows])
    steps = np.array([[r["by_horizon"][str(h)]["steps"] for h in HORIZONS] for r in rows])
    utility = (successes - cfg["cost_weight"] * calls / np.ceil(cfg["ep_len"] / 12)) / cfg["repeats"]
    targets = utility[:, [0, 2]] - utility[:, [1]]

    def metrics(ids, chosen):
        return dict(starts=len(ids), branches=len(ids) * cfg["repeats"],
                    successes=int(successes[ids, chosen].sum()), predictions=int(calls[ids, chosen].sum()),
                    steps=int(steps[ids, chosen].sum()), mean_utility=float(utility[ids, chosen].mean()),
                    chosen=dict(Counter(str(HORIZONS[j]) for j in chosen)))

    def select(scores, margin):
        return np.array([HORIZONS.index(choose(v, margin)) for v in scores])

    baseline = metrics(fit, np.ones(len(fit), dtype=int))
    report = dict(identity=experiment["identity"], feature_schema=SCHEMA,
                  train_starts=len(fit), held_starts=len(held), train_recordings=len(set(groups[fit])),
                  held_recordings=len(set(groups[held])), training_fixed12=baseline,
                  fixed={str(h): metrics(held, np.full(len(held), j)) for j, h in enumerate(HORIZONS)}, models={})
    bundle = dict(identity=experiment["identity"], feature_schema=SCHEMA, vocabulary=cfg["vocabulary"],
                  summary_sha256=sha256_file(output / "summary.json"))
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=416).split(fit, groups=groups[fit]))
    predictions = []
    with threadpool_limits(limits=1):
        for kind in ("task_lookup", "task_multimodal"):
            oof = np.zeros((len(fit), 2))
            for a, b in folds:
                if kind == "task_lookup":
                    oof[b] = lookup_predict(lookup_fit(tasks[fit[a]], targets[fit[a]]), tasks[fit[b]])
                else:
                    model = estimator(len(a)).fit(x[fit[a]], targets[fit[a]])
                    oof[b] = model.predict(x[fit[b]])
                    oof[b[~np.isin(tasks[fit[b]], tasks[fit[a]])]] = 0
            margin, cv, rank = None, baseline, (baseline["mean_utility"], 0)
            for candidate in MARGINS:
                idx = select(oof, candidate)
                current = metrics(fit, idx)
                candidate_rank = (current["mean_utility"], -int((idx != 1).sum()))
                if current["successes"] >= baseline["successes"] and candidate_rank > rank:
                    margin, cv, rank = candidate, current, candidate_rank
            selected_model = dict(margin=margin, seen_tasks=sorted(set(tasks[fit])))
            if kind == "task_lookup":
                selected_model["table"] = lookup_fit(tasks[fit], targets[fit])
                scores = lookup_predict(selected_model["table"], tasks[held])
            else:
                selected_model["model"] = estimator(len(fit)).fit(x[fit], targets[fit])
                scores = selected_model["model"].predict(x[held])
                scores[~np.isin(tasks[held], tasks[fit])] = 0
                selected_model["iterations"] = selected_model["model"].steps[-1][1].n_iter_
            idx = select(scores, margin)
            held_result = metrics(held, idx)
            held_base = report["fixed"]["12"]
            report["models"][kind] = dict(margin=margin, train_oof=cv, held=held_result,
                held_noninferior_and_useful=(held_result["successes"] >= held_base["successes"]
                                            and held_result["mean_utility"] > held_base["mean_utility"]),
                iterations=selected_model.get("iterations"))
            for i, score, j in zip(held, scores, idx):
                predictions.append(dict(start_id=rows[i]["start_id"], task=str(tasks[i]), model=kind,
                                        predicted_advantages=score.tolist(), selected=HORIZONS[j]))
            bundle[kind] = selected_model
    temporary = output / "selector.joblib.tmp"
    joblib.dump(bundle, temporary)
    os.replace(temporary, output / "selector.joblib")
    report["selector_sha256"] = sha256_file(output / "selector.joblib")
    save_json(output / "held_predictions.json", predictions)
    save_json(output / "selector_report.json", report)
    return report
