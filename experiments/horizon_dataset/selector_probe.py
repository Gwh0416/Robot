# 用途：仅用开发训练场景交叉验证轻量岭回归，冻结配置后检查开发验证场景，评估去噪特征增益。
from collections import Counter
import csv
import math
import os

import numpy as np

from experiments.denoising_horizon.node_io import save_json

# Predeclared analysis settings; validation outcomes never select these values.
COST_WEIGHT = 0.05
ALPHAS = (0.1, 1.0, 10.0, 100.0)
MARGINS = (0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, math.inf)
KINDS = ("phase", "task", "task_phase", "denoise", "denoise_task_phase")
HORIZONS = np.array([9, 12, 15])


def make_features(row, per_action, kind):
    result = {}
    if kind in ("phase", "task_phase", "denoise_task_phase"):
        result["phase"] = str(row["task_step"])
    if kind in ("task", "task_phase", "denoise_task_phase"):
        result["task"] = row["task"]
    if kind in ("task_phase", "denoise_task_phase"):
        result["task_phase"] = f"{row['task']}|{row['task_step']}"
    if kind in ("denoise", "denoise_task_phase"):
        for name in ("translation_change", "rotation_change", "gripper_change", "clipped_fraction"):
            values = np.asarray(per_action[name], dtype=float)
            result[f"{name}_all_mean"] = float(values.mean())
            for segment, section in (("10_12", slice(9, 12)), ("13_15", slice(12, 15))):
                tail = values[section]
                for statistic, value in (("mean", tail.mean()), ("std", tail.std()), ("max", tail.max())):
                    result[f"{name}_{segment}_{statistic}"] = float(value)
    return result


def select(prediction, margin):
    choice = np.ones(len(prediction), dtype=int)  # Exact ties keep fixed12.
    score = np.full(len(prediction), margin)
    for column, horizon_index in ((0, 0), (1, 2)):
        take = prediction[:, column] > score
        choice[take] = horizon_index
        score[take] = prediction[take, column]
    return choice


def probe(output, rows, features, repeats):
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import sklearn
    from threadpoolctl import threadpool_limits

    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    valid = np.array([i for i, r in enumerate(rows) if r["split"] == "validation"])
    groups = np.array([r["initial_key"] for r in rows])
    assert not (set(groups[train]) & set(groups[valid]))
    assert len(set(groups[train])) >= 5 and len(valid) > 0
    successes = np.array([[r["by_horizon"][str(h)]["successes"] for h in HORIZONS] for r in rows])
    replans = np.array([[r["by_horizon"][str(h)]["replans"] for h in HORIZONS] for r in rows])
    steps = np.array([[r["by_horizon"][str(h)]["env_steps"] for h in HORIZONS] for r in rows])
    budgets = np.ceil(np.array([r["remaining"] for r in rows]) / 12)
    utility = successes / repeats - COST_WEIGHT * (replans / repeats) / budgets[:, None]
    target = utility[:, [0, 2]] - utility[:, [1]]

    def evaluate(indices, choices):
        index = np.asarray(indices)
        return dict(nodes=len(index), branches=len(index)*repeats,
                    successes=int(successes[index, choices].sum()), env_steps=int(steps[index, choices].sum()),
                    replans=int(replans[index, choices].sum()),
                    mean_utility=float(utility[index, choices].mean()),
                    chosen_horizons={str(k): int(v) for k, v in Counter(HORIZONS[choices]).items()})

    folds = list(GroupKFold(n_splits=5, shuffle=True, random_state=20261103).split(train, groups=groups[train]))
    default_train = evaluate(train, np.ones(len(train), dtype=int))
    results, predictions = {}, []
    with threadpool_limits(limits=1):
        for kind in KINDS:
            dictionaries = [make_features(r, features[r["node_id"]], kind) for r in rows]
            best = dict(alpha=None, margin=None, mean_utility=default_train["mean_utility"], changed_nodes=0)
            best_oof = np.zeros((len(train), 2))
            trials = []
            for alpha in ALPHAS:
                oof = np.zeros((len(train), 2))
                for fit_indices, held_indices in folds:
                    model = make_pipeline(DictVectorizer(sparse=False), StandardScaler(), Ridge(alpha=alpha, solver="svd"))
                    model.fit([dictionaries[i] for i in train[fit_indices]], target[train[fit_indices]])
                    oof[held_indices] = model.predict([dictionaries[i] for i in train[held_indices]])
                for margin in MARGINS:
                    choices = select(oof, margin)
                    evaluation = evaluate(train, choices)
                    changed = int((choices != 1).sum())
                    eligible = evaluation["successes"] >= default_train["successes"]
                    trials.append(dict(alpha=alpha, margin=margin if math.isfinite(margin) else None,
                                       eligible=eligible, changed_nodes=changed, **evaluation))
                    better = evaluation["mean_utility"] > best["mean_utility"] + 1e-12
                    tied_simpler = abs(evaluation["mean_utility"] - best["mean_utility"]) <= 1e-12 and changed < best["changed_nodes"]
                    if eligible and (better or tied_simpler):
                        best = dict(alpha=alpha, margin=margin if math.isfinite(margin) else None,
                                    mean_utility=evaluation["mean_utility"], changed_nodes=changed)
                        best_oof = oof.copy()
            # Validation is evaluated only after train-group CV has fixed alpha/margin.
            if best["alpha"] is None:
                valid_prediction = np.zeros((len(valid), 2))
                train_choice = np.ones(len(train), dtype=int)
                valid_choice = np.ones(len(valid), dtype=int)
            else:
                model = make_pipeline(DictVectorizer(sparse=False), StandardScaler(), Ridge(alpha=best["alpha"], solver="svd"))
                model.fit([dictionaries[i] for i in train], target[train])
                valid_prediction = model.predict([dictionaries[i] for i in valid])
                margin = best["margin"] if best["margin"] is not None else math.inf
                train_choice, valid_choice = select(best_oof, margin), select(valid_prediction, margin)
            results[kind] = dict(selected_by_train_group_cv=best, train_oof=evaluate(train, train_choice),
                                 validation=evaluate(valid, valid_choice), cv_candidates=trials)
            for indices, choices, pred, split in ((train, train_choice, best_oof, "train_oof"),
                                                  (valid, valid_choice, valid_prediction, "validation")):
                for j, index in enumerate(indices):
                    predictions.append(dict(feature_set=kind, split=split, node_id=rows[index]["node_id"],
                                            sequence_index=rows[index]["sequence_index"], initial_key=rows[index]["initial_key"],
                                            chosen_horizon=int(HORIZONS[choices[j]]), predicted_advantage9=float(pred[j, 0]),
                                            predicted_advantage15=float(pred[j, 1]), successes=int(successes[index, choices[j]]),
                                            baseline12_successes=int(successes[index, 1]), replans=int(replans[index, choices[j]]),
                                            baseline12_replans=int(replans[index, 1])))
    baselines = {split: {str(h): evaluate(indices, np.full(len(indices), j)) for j, h in enumerate(HORIZONS)}
                 for split, indices in (("train", train), ("validation", valid))}
    oracle_choice = np.array([sorted(range(3), key=lambda j: (-successes[i, j], replans[i, j], steps[i, j], j != 1))[0]
                              for i in range(len(rows))])
    result = dict(method="Ridge multioutput regression of paired utility advantage9/15 over12; 5-fold scene-group CV only on train",
                  sklearn_version=sklearn.__version__, cost_weight=COST_WEIGHT, alphas=list(ALPHAS),
                  margins=[v if math.isfinite(v) else None for v in MARGINS],
                  utility="mean(success) - 0.05*mean(replans_after_shared_A)/ceil(remaining/12)",
                  cv_constraint="No fewer train OOF successes than fixed12; highest utility, ties prefer fewer changed nodes; fixed12 included",
                  train_nodes=len(train), train_scenes=len(set(groups[train])), validation_nodes=len(valid), validation_scenes=len(set(groups[valid])),
                  baselines=baselines, models=results,
                  hindsight_node_oracle={split: evaluate(indices, oracle_choice[indices]) for split, indices in (("train", train), ("validation", valid))},
                  caution="Exploratory CPU fits, 9 validation scenes only, no validation-based retuning. This diagnoses one lightweight family, not all models. Oracle uses the evaluated futures themselves and is optimistic. No robot policy training or rollouts.")
    save_json(output / "selector_probe.json", result)
    temporary = output / "selector_probe_predictions.csv.tmp"
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader(); writer.writerows(predictions)
    os.replace(temporary, output / "selector_probe_predictions.csv")
    return result
