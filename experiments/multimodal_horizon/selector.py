# 用途：仅用决策时已有的1536维融合条件和有序15×7动作，学习9/15相对12的配对收益。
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

HORIZONS = np.array([9, 12, 15])
KINDS = ("state", "action", "state_action")
MARGINS = (0.0, 0.01, 0.02, 0.05, 0.1, None)


def feature_vector(condition, actions):
    state = condition.detach().cpu().float().numpy().reshape(-1)
    plan = actions.detach().cpu().float().numpy()
    if state.size != 1536 or plan.shape != (15, 7):
        raise ValueError(f"Unexpected condition or executable plan: {state.shape}, {plan.shape}")
    features = np.concatenate([state, plan.ravel()])
    if not np.isfinite(features).all():
        raise ValueError("Non-finite selector input")
    return features


def estimator(kind, training_size):
    parts = []
    if kind in ("state", "state_action"):
        parts.append(("state", PCA(n_components=min(12, training_size - 1), svd_solver="full"), slice(0, 1536)))
    if kind in ("action", "state_action"):
        parts.append(("action", "passthrough", slice(1536, None)))
    return make_pipeline(ColumnTransformer(parts), StandardScaler(),
                         MLPRegressor(hidden_layer_sizes=(32,), activation="tanh", solver="lbfgs",
                                      alpha=5.0, max_iter=400, random_state=416))


def choices(scores, margin):
    idx = np.ones(len(scores), dtype=int)
    if margin is not None:
        change = scores.max(axis=1) > margin
        idx[change] = 2 * scores[change].argmax(axis=1)
    return idx


def load_nodes(directory):
    summary = read(directory / "summary.json")
    manifest = read(directory / "source/manifest.json")
    if not summary["complete"] or len(summary["nodes"]) != len(manifest["nodes"]):
        raise ValueError(f"Incomplete dataset: {directory}")
    rows, vectors = [], []
    for source, row in zip(manifest["nodes"], summary["nodes"]):
        if any(row[k] != v for k, v in source.items()):
            raise ValueError("Source and summary node mismatch")
        path = directory / "source/nodes" / row["node_id"] / "node.pt"
        if sha256_file(path) != row["node_sha256"]:
            raise ValueError(f"Node changed: {path}")
        node = torch.load(path, map_location="cpu", weights_only=False)
        feature = node["features"]
        vectors.append(feature_vector(feature["condition"], feature["final_actions"]))
        rows.append(dict(row, recording=node["initial_state"]["recording"]))
    return rows, vectors


def train(output):
    rows, vectors = load_nodes(output)
    features = np.stack(vectors)
    scenes = np.array([r["initial_key"] for r in rows])
    recordings = np.array([r["recording"] for r in rows])
    fit = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    held = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    if not len(held) or len(set(recordings[fit])) < 5 or set(recordings[fit]) & set(recordings[held]):
        raise ValueError("Need five training recordings and a separate development holdout; increase --new_nodes for small runs")
    def matrix(field):
        return np.array([[r["by_horizon"][str(h)][field] for h in HORIZONS] for r in rows])
    successes, replans, steps, counts = [matrix(k) for k in ("successes", "replans", "env_steps", "branches")]
    budgets = np.ceil(np.array([r["remaining"] for r in rows]) / 12)
    utility = (successes - 0.05 * replans / budgets[:, None]) / counts
    target = utility[:, [0, 2]] - utility[:, [1]]

    def metrics(ids, selection):
        return dict(successes=int(successes[ids, selection].sum()), branches=int(counts[ids, selection].sum()),
                    replans=int(replans[ids, selection].sum()), env_steps=int(steps[ids, selection].sum()),
                    mean_utility=float(utility[ids, selection].mean()),
                    chosen=dict(Counter(str(h) for h in HORIZONS[selection])))

    report = dict(train_nodes=len(fit), train_scenes=len(set(scenes[fit])), held_nodes=len(held),
                  held_scenes=len(set(scenes[held])), train_recordings=len(set(recordings[fit])),
                  held_recordings=len(set(recordings[held])), fixed={}, models={})
    for j, h in enumerate(HORIZONS):
        report["fixed"][str(h)] = metrics(held, np.full(len(held), j))
    baseline = metrics(fit, np.ones(len(fit), dtype=int))
    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=416).split(fit, groups=recordings[fit]))
    predictions = []
    with threadpool_limits(limits=1):
        for kind in KINDS:
            oof = np.zeros((len(fit), 2))
            for a, b in folds:
                model = estimator(kind, len(a)).fit(features[fit[a]], target[fit[a]])
                oof[b] = model.predict(features[fit[b]])
            # Include always-12 and prefer fewer interventions on an exact utility tie.
            best_margin, best_rank, cv = None, (baseline["mean_utility"], 0), baseline
            for margin in MARGINS:
                idx = choices(oof, margin)
                current = metrics(fit, idx)
                rank = (current["mean_utility"], -int((idx != 1).sum()))
                if current["successes"] >= baseline["successes"] and rank > best_rank:
                    best_margin, best_rank, cv = margin, rank, current
            model = estimator(kind, len(fit)).fit(features[fit], target[fit])
            scores = model.predict(features[held])
            idx = choices(scores, best_margin)
            report["models"][kind] = dict(margin=best_margin, train_oof=cv, held=metrics(held, idx))
            for i, score, j in zip(held, scores, idx):
                predictions.append(dict(model=kind, scene=scenes[i], node=rows[i]["node_id"],
                                        task=rows[i]["task"], predicted_advantages=score.tolist(),
                                        selected=int(HORIZONS[j])))
            if kind == "state_action":
                temporary = output / "selector.joblib.tmp"
                joblib.dump(dict(model=model, margin=best_margin), temporary)
                os.replace(temporary, output / "selector.joblib")
    save_json(output / "node_predictions.json", predictions)
    save_json(output / "selector_report.json", report)
    return report
