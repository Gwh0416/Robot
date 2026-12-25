# 用途：导出来源覆盖、场景分组划分与节点索引，并汇总新轨迹多随机流实验的已有结果。
from collections import Counter
import csv
import os
from pathlib import Path

from experiments.denoising_horizon.node_io import save_json
from experiments.horizon_repeats.results import summarize


def export_sources(output, source):
    output = Path(output)
    rows = source["nodes"]
    excluded = source["exclusions"]
    assert not ({r["sequence_index"] for r in rows} & set(excluded["sequence_indices"]))
    assert not ({r["initial_key"] for r in rows} & set(excluded["initial_keys"]))
    owners, phases, split_groups = {}, {}, {"train": set(), "validation": set()}
    for row in rows:
        group = row["initial_key"]
        assert group not in owners or owners[group] == row["sequence_index"]
        owners[group] = row["sequence_index"]
        phases.setdefault(group, []).append(row["task_step"])
        split_groups[row["split"]].add(group)
    assert not (split_groups["train"] & split_groups["validation"])
    assert all(len(v) <= source["config"]["nodes_per_sequence"] and len(set(v)) == len(v) for v in phases.values())
    coverage = dict(collected_nodes=len(rows), target_nodes=source["config"]["num_nodes"],
                    source_sequences=len(owners), initial_scenes=len(owners),
                    task_counts=dict(Counter(r["task"] for r in rows)),
                    phase_counts=dict(Counter(r["task_step"] for r in rows)),
                    split_nodes=dict(Counter(r["split"] for r in rows)),
                    split_scenes={k: len(v) for k, v in split_groups.items()},
                    used_sequence_indices=sorted({r["sequence_index"] for r in rows}),
                    excluded_sequence_indices=excluded["sequence_indices"],
                    excluded_initial_scenes=len(excluded["initial_keys"]), exclusion_and_group_checks_passed=True)
    save_json(output / "coverage.json", coverage)
    save_json(output / "splits.json", {split: dict(node_ids=[r["node_id"] for r in rows if r["split"] == split],
                                                 sequence_indices=sorted({r["sequence_index"] for r in rows if r["split"] == split}),
                                                 initial_keys=sorted(groups)) for split, groups in split_groups.items()})
    if rows:
        temporary = output / "nodes.csv.tmp"
        with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
        os.replace(temporary, output / "nodes.csv")
    return coverage


def summarize_dataset(output, source, repeat_manifest):
    output = Path(output)
    coverage = export_sources(output, source)
    result = summarize(output / "repeats", repeat_manifest)
    result.pop("excluding_source_sequence0", None)
    result["coverage"] = coverage
    result["scope"] = "NEW scenes only; current chunk h9/12/15, all later fixed12. Grouped development data, not a benchmark improvement or a trained selector."
    save_json(output / "summary.json", result)
    return result
