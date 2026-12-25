"""Report candidate differences on continuation seeds reserved for confirmation."""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np


def history_choice(source):
    if source["previous_plan"] is None:
        return 0
    old = np.asarray(source["previous_plan"], dtype=float)[13:16]
    new = np.asarray(source["plans"], dtype=float)[:, 1:4]
    mismatch = (new[..., 6] > 0) != (old[:, 6] > 0)
    scores = ((new[..., :6] - old[:, :6]) ** 2).mean(axis=(1, 2)) + mismatch.mean(axis=1)
    return int(scores.argmin())


def discovery_choice(source, discovery):
    return int(np.asarray([[r["success"] for r in pair] for pair in source["trials"][:discovery]]).sum(0).argmax())


def summarize_group(sources, discovery):
    by_rule = defaultdict(Counter)
    winner_clusters = defaultdict(lambda: [0, 0])
    status = Counter()
    for source in sources:
        winner = discovery_choice(source, discovery)
        choices = dict(native=0, alternative1=1, random=source["row"]["random_candidate"],
                       history=history_choice(source), discovery_winner=winner)
        confirmation = source["trials"][discovery:]
        win_delta = 0
        for pair in confirmation:
            native = pair[0]
            status["all_success"] += int(all(v["success"] for v in pair))
            status["all_failed"] += int(not any(v["success"] for v in pair))
            status["differing_success"] += int(len({v["success"] for v in pair}) > 1)
            for rule, index in choices.items():
                result = pair[index]
                c = by_rule[rule]
                c["success"] += int(result["success"])
                c["trials"] += 1
                c["rescued"] += int(result["success"] and not native["success"])
                c["broken"] += int(native["success"] and not result["success"])
                c["env_steps"] += result["env_steps"]
                c["later_predictions"] += result["later_predictions"]
                c["non_native"] += int(index != 0)
                c["both_success"] += int(result["success"] and native["success"])
                if result["success"] and native["success"]:
                    c["both_success_env_steps_delta"] += result["env_steps"] - native["env_steps"]
            win_delta += int(pair[winner]["success"]) - int(native["success"])
        if winner != 0:
            status["discovery_switched_nodes"] += 1
            status["confirmed_positive_nodes"] += int(win_delta > 0)
            status["confirmed_tied_nodes"] += int(win_delta == 0)
            status["confirmed_negative_nodes"] += int(win_delta < 0)
        cluster = winner_clusters[source["row"]["recording"]]
        cluster[0] += win_delta
        cluster[1] += len(confirmation)
    ci = None
    clusters = np.asarray(list(winner_clusters.values()))
    if len(clusters) >= 2:
        selections = np.random.default_rng(416).integers(len(clusters), size=(4000, len(clusters)))
        sampled = clusters[selections].sum(axis=1)
        ci = np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975]).tolist()
    for c in by_rule.values():
        c["net_success"] = c["rescued"] - c["broken"]
        c["success_rate"] = c["success"] / c["trials"]
    return dict(nodes=len(sources), recordings=len(clusters), confirmation=dict(by_rule),
                candidate_outcomes=dict(status), discovery_winner_delta_recording_bootstrap95=ci)


def build_report(manifest, outputs):
    discovery = manifest["config"]["discovery_repeats"]
    sources = [row for row in outputs if row["status"] == "complete"]
    scopes = {
        "all": sources,
        "train": [row for row in sources if row["row"]["split"] == "train"],
        "held": [row for row in sources if row["row"]["split"] == "held"],
    }
    coverage = defaultdict(Counter)
    done = {row["row"]["source_id"]: row["status"] for row in outputs}
    for row in manifest["sources"]:
        coverage[f"{row['split']}/step{row['phase']}"][done.get(row["source_id"], "pending")] += 1
    distances, grip, exact = [], [], 0
    for source in sources:
        actions = np.asarray(source["plans"])[:, 1:13]
        for a, b in combinations(actions, 2):
            distances.append(np.sqrt(np.mean((a[:, :6] - b[:, :6]) ** 2, axis=0)))
            grip.append(np.mean((a[:, 6] > 0) != (b[:, 6] > 0)))
            exact += int(np.array_equal(a[:, :6], b[:, :6]) and grip[-1] == 0)
    diversity = dict(pairs=len(distances), identical_executed_prefixes=exact)
    if distances:
        diversity.update(mean_xyz_component_rmse=np.mean(distances, axis=0)[:3].tolist(),
                         mean_rotation_component_rmse=np.mean(distances, axis=0)[3:].tolist(),
                         mean_gripper_command_disagreement=float(np.mean(grip)))
    return dict(identity=manifest["identity"], complete=len(outputs) == len(manifest["sources"]),
                smoke=manifest["config"]["smoke"], planned_sources=len(manifest["sources"]),
                processed_sources=len(outputs), collected_nodes=len(sources), coverage=dict(coverage),
                confirmation_groups={name: summarize_group(group, discovery) for name, group in scopes.items()},
                candidate_diversity=diversity, verified_pilots=sum(bool(row["validation"]) for row in sources),
                scope="Training-side decision nodes; one candidate substituted, then fixed 12. Not CALVIN-1000.",
                selection="Discovery winner is chosen per node from simulated outcomes. Its independent confirmation is a feasibility diagnostic, not a deployable scorer.")
