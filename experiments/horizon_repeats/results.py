# 用途：校验重复分支缓存，按节点和随机流配对汇总成功、环境步数及重预测成本。
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

from experiments.denoising_horizon.node_io import fingerprint, save_json

HORIZONS = (9, 12, 15)
FIELDS = ("success", "env_steps", "replans_after_shared_chunk", "model_seconds", "env_seconds")


def future_seed(source_identity, node_id, base_seed, repeat_index):
    payload = f"post_shared_A_v1:{source_identity}:{node_id}:{base_seed}:{repeat_index}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") & ((1 << 63) - 1)


def branch_path(output, node_id, repeat_index, horizon):
    return Path(output) / "nodes" / node_id / f"repeat_{repeat_index:02d}" / f"branch_h{horizon}.json"


def checked_result(path, manifest, row, repeat_index, horizon):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = dict(identity=manifest["identity"], source_identity=manifest["source_identity"],
                    node_id=row["node_id"], node_sha256=row["node_sha256"], horizon=horizon,
                    subsequent_horizon=12, repeat_index=repeat_index,
                    future_seed=future_seed(manifest["source_identity"], row["node_id"],
                                            manifest["config"]["repeat_seed"], repeat_index),
                    anchor_verified=True, shared_prefix_verified=True)
    for field, target in expected.items():
        if value.get(field) != target:
            raise RuntimeError(f"Invalid repeat cache {path}: {field}")
    steps = value["env_steps"]
    if not 1 <= steps <= row["remaining"] or len(value["trace"]) != steps:
        raise RuntimeError(f"Invalid branch budget: {path}")
    if not value["success"] and steps != row["remaining"]:
        raise RuntimeError(f"Unsuccessful branch stopped early: {path}")
    if value["replans_after_shared_chunk"] != (max(0, steps - horizon) + 11) // 12:
        raise RuntimeError(f"Invalid replan count: {path}")
    if value["trace_sha256"] != fingerprint(value["trace"]):
        raise RuntimeError(f"Invalid trace fingerprint: {path}")
    if value["final_obs_sha256"] != value["trace"][-1]["obs_sha256"]:
        raise RuntimeError(f"Invalid final observation fingerprint: {path}")
    if not value["rng_proof"]["only_policy_generator_changed"]:
        raise RuntimeError(f"Unexpected RNG intervention: {path}")
    return value


def totals(values):
    return dict(branches=len(values), successes=sum(v["success"] for v in values),
                env_steps=sum(v["env_steps"] for v in values),
                replans=sum(v["replans_after_shared_chunk"] for v in values),
                model_seconds=sum(v["model_seconds"] for v in values),
                env_seconds=sum(v["env_seconds"] for v in values))


def paired(values, horizon):
    comparisons = []
    for repeat_index, group in values:
        candidate, baseline = group[horizon], group[12]
        both = bool(candidate["success"] and baseline["success"])
        ds = baseline["env_steps"] - candidate["env_steps"]
        dn = baseline["replans_after_shared_chunk"] - candidate["replans_after_shared_chunk"]
        rescued = bool(candidate["success"] and not baseline["success"])
        broken = bool(baseline["success"] and not candidate["success"])
        comparisons.append(dict(node_id=baseline["node_id"], repeat_index=repeat_index, rescued=rescued, broken=broken,
                                both_success=both, env_steps_saved=ds, replans_saved=dn,
                                clear_benefit=rescued or (both and ds >= 0 and dn >= 0 and (ds >= 12 or dn >= 2)),
                                clear_harm=broken or (both and ds <= 0 and dn <= 0 and (ds <= -12 or dn <= -2))))
    both = [v for v in comparisons if v["both_success"]]
    return dict(paired_repeats=len(comparisons), rescued=sum(v["rescued"] for v in comparisons),
                broken=sum(v["broken"] for v in comparisons), both_success=len(both),
                env_steps_saved_when_both_success=sum(v["env_steps_saved"] for v in both),
                replans_saved_when_both_success=sum(v["replans_saved"] for v in both),
                median_env_steps_saved_when_both_success=statistics.median(v["env_steps_saved"] for v in both) if both else None,
                clear_benefit_repeats=sum(v["clear_benefit"] for v in comparisons),
                clear_harm_repeats=sum(v["clear_harm"] for v in comparisons), comparisons=comparisons)


def summarize(output, manifest):
    output = Path(output)
    all_groups, per_node, flat, completed = [], [], [], 0
    node_prefixes = {}
    for row in manifest["nodes"]:
        groups = []
        stream_states = {}
        for repeat_index in range(manifest["config"]["repeats"]):
            group = {}
            for h in HORIZONS:
                path = branch_path(output, row["node_id"], repeat_index, h)
                if not path.is_file():
                    continue
                value = checked_result(path, manifest, row, repeat_index, h)
                completed += 1
                state = value["rng_proof"]["future_generator_sha256"]
                if repeat_index in stream_states and stream_states[repeat_index] != state:
                    raise RuntimeError("Horizons in one repeat did not use the same future stream")
                stream_states[repeat_index] = state
                prefix = fingerprint(value["trace"][:9])
                if row["node_id"] in node_prefixes and node_prefixes[row["node_id"]] != prefix:
                    raise RuntimeError("The first shared actions/observations changed across branches or repeats")
                node_prefixes[row["node_id"]] = prefix
                group[h] = value
                flat.append(dict(node_id=row["node_id"], sequence_index=row["sequence_index"],
                                 task=row["task"], task_step=row["task_step"], repeat_index=repeat_index,
                                 future_seed=value["future_seed"], horizon=h, **{k: value[k] for k in FIELDS}))
            if len(group) == 3:
                groups.append((repeat_index, group))
                all_groups.append((row, repeat_index, group))
        if len(set(stream_states.values())) != len(stream_states):
            raise RuntimeError("Different repeats reused a future stream")
        per_node.append(dict(**row, completed_repeats=len(groups),
                             by_horizon={str(h): totals([g[h] for _, g in groups]) for h in HORIZONS},
                             paired_vs12={str(h): paired(groups, h) for h in (9, 15)}))
    expected = len(manifest["nodes"]) * manifest["config"]["repeats"] * 3
    result = dict(identity=manifest["identity"], source_identity=manifest["source_identity"],
                  complete=completed == expected, completed_branches=completed, expected_branches=expected,
                  source_nodes=len(manifest["nodes"]), source_sequences=len({r["sequence_index"] for r in manifest["nodes"]}),
                  repeats=manifest["config"]["repeats"], complete_paired_groups=len(all_groups),
                  by_horizon={str(h): totals([g[h] for _, _, g in all_groups]) for h in HORIZONS},
                  paired_vs12={str(h): paired([(i, g) for _, i, g in all_groups], h) for h in (9, 15)},
                  by_source_sequence={str(seq): {str(h): totals([g[h] for row, _, g in all_groups if row["sequence_index"] == seq])
                                                for h in HORIZONS}
                                      for seq in sorted({r["sequence_index"] for r in manifest["nodes"]})},
                  excluding_source_sequence0={str(h): totals([g[h] for row, _, g in all_groups if row["sequence_index"] != 0])
                                              for h in HORIZONS}, nodes=per_node,
                  screen_definition="Exploratory only: success rescue, or both succeed with Pareto cost improvement of >=12 env steps or >=2 replans. At least 80% repeats benefit, no clear harm or success break. Not validated training labels.",
                  caution="Repeated futures at the SAME source states, not independent benchmark episodes. All costs exclude the shared initial prediction; later horizon fixed12. Partial totals include complete paired groups only.")
    required = math.ceil(.8 * manifest["config"]["repeats"])
    result["repeatability_screen"] = {str(h): [r["node_id"] for r in per_node
                                             if r["completed_repeats"] == manifest["config"]["repeats"]
                                             and r["paired_vs12"][str(h)]["clear_benefit_repeats"] >= required
                                             and r["paired_vs12"][str(h)]["clear_harm_repeats"] == 0
                                             and r["paired_vs12"][str(h)]["broken"] == 0]
                                      for h in (9, 15)}
    save_json(output / "summary.json", result)
    if flat:
        temporary = output / "branches.csv.tmp"
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
            writer.writeheader()
            writer.writerows(flat)
        os.replace(temporary, output / "branches.csv")
    return result
