"""Compare nested K=2 and K=4 on the same state and continuation streams."""
from collections import Counter, defaultdict

import numpy as np

from experiments.action_chunk_verifier.report import discovery_choice


def metrics(rows, discovery):
    totals = Counter()
    selected = Counter()
    clusters = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for row in rows:
        trials = row["trials"]
        winner2 = discovery_choice({"trials": [pair[:2] for pair in trials]}, discovery)
        winner4 = discovery_choice(row, discovery)
        selected[f"k2_candidate{winner2}"] += 1
        selected[f"k4_candidate{winner4}"] += 1
        node_delta = 0
        for pair in trials[discovery:]:
            native, narrow, wide = (pair[i] for i in (0, winner2, winner4))
            y0, y2, y4 = (int(v["success"]) for v in (native, narrow, wide))
            totals["pairs"] += 1
            totals["native_success"] += y0
            totals["k2_success"] += y2
            totals["k4_success"] += y4
            totals["k2_rescued_vs_native"] += int(y2 and not y0)
            totals["k2_broken_vs_native"] += int(y0 and not y2)
            totals["k4_rescued_vs_native"] += int(y4 and not y0)
            totals["k4_broken_vs_native"] += int(y0 and not y4)
            totals["k4_rescued_vs_k2"] += int(y4 and not y2)
            totals["k4_broken_vs_k2"] += int(y2 and not y4)
            totals["k2_any_success_posthoc"] += int(any(v["success"] for v in pair[:2]))
            totals["k4_any_success_posthoc"] += int(any(v["success"] for v in pair))
            totals["native_sampled_chunks"] += 1 + native["later_predictions"]
            totals["k2_sampled_chunks"] += 2 + narrow["later_predictions"]
            totals["k4_sampled_chunks"] += 4 + wide["later_predictions"]
            totals["confirmed_pairs_with_all_four_failed"] += int(not any(v["success"] for v in pair))
            node_delta += y4 - y2
        if winner2 != winner4:
            totals["changed_nodes"] += 1
            totals["changed_confirmed_positive_nodes"] += int(node_delta > 0)
            totals["changed_confirmed_tied_nodes"] += int(node_delta == 0)
            totals["changed_confirmed_negative_nodes"] += int(node_delta < 0)
        clusters[row["row"]["recording"]] += (node_delta, len(trials) - discovery)
    totals["k4_net_success_vs_k2"] = totals["k4_success"] - totals["k2_success"]
    totals["k4_net_success_vs_native"] = totals["k4_success"] - totals["native_success"]
    interval = None
    if len(clusters) > 1:
        values = np.stack(list(clusters.values()))
        draws = np.random.default_rng(416).integers(len(values), size=(4000, len(values)))
        pairs = values[draws].sum(axis=1)
        interval = (100 * np.quantile(pairs[:, 0] / pairs[:, 1], [0.025, 0.975])).tolist()
    return dict(nodes=len(rows), recordings=len(clusters), confirmation=dict(totals),
                chosen_on_discovery=dict(selected), k4_minus_k2_bootstrap95_pp=interval)


def build_report(manifest, screening, outputs, quotas):
    coverage = defaultdict(Counter)
    for row in manifest["screen_sources"]:
        result = screening.get(row["source_id"])
        coverage[f"{row['split']}/{row['group']}"][result["status"] if result else "not_screened"] += 1
    scopes = {"all": outputs}
    for split in ("train", "held"):
        scopes[split] = [r for r in outputs if r["row"]["split"] == split]
    for group in ("stalled", "ordinary"):
        scopes[group] = [r for r in outputs if r["row"]["group"] == group]
        for split in ("train", "held"):
            scopes[f"{split}/{group}"] = [r for r in scopes[split] if r["row"]["group"] == group]
    phases = Counter(f"{r['row']['group']}/step{r['row']['phase']}" for r in outputs)
    return dict(identity=manifest["identity"], smoke=manifest["config"]["smoke"],
                planned_screen_sources=len(manifest["screen_sources"]), screened=len(screening), quota=quotas,
                screening_coverage=dict(coverage), anchor_coverage_by_phase=dict(phases),
                completed_nodes=len(outputs), completed_branches=sum(len(pair) for r in outputs for pair in r["trials"]),
                groups={name: metrics(rows, manifest["config"]["discovery_repeats"]) for name, rows in scopes.items()},
                scope="Training-side local candidate substitution, followed by fixed 12; no learned scorer or CALVIN-1000 evaluation.",
                selection="Nested candidate pools. Winners use discovery seeds alone, lowest index wins ties. Any-success counts are hindsight diagnostics.")
