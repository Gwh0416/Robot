"""Analyze existing fixed-horizon runs by atomic task; no policy or simulator runs."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.denoising_horizon.analyze_fixed_results import analyze, RESULTS_DIR


ROOT = Path(__file__).resolve().parents[3]
OUTPUT = Path(__file__).resolve().parent / "task_horizons_2026-11-04.json"
HORIZONS = (9, 12, 15)


def summarize(ids, outcomes, scenes):
    if not ids:
        return dict(count=0, scenes=0, successes=None)
    return dict(count=len(ids), scenes=len(set(scenes[i] for i in ids)),
                successes={str(h): int(outcomes[ids, j].sum()) for j, h in enumerate(HORIZONS)})


def best_column(successes):
    # Default to 12 on a tie; if only 9 and 15 tie for first place, prefer 15.
    # An unseen task has three zeros and therefore also falls back to 12.
    return next(j for j in (1, 2, 0) if successes[j] == max(successes))


def main():
    audited = analyze(RESULTS_DIR, 1000, 0)
    sources = audited["sources"]
    blobs = {h: json.loads(Path(sources[str(h)]["path"]).read_text(encoding="utf-8-sig")) for h in HORIZONS}
    sequences = torch.load(ROOT / "eval_sequences_1000.pt", map_location="cpu", weights_only=False)
    assert len(sequences) == 1000
    assert hashlib.sha256(json.dumps(sequences).encode()).hexdigest() == sources["12"]["meta"]["sequences_sha256"]
    lengths = np.array([[blobs[h]["results"][str(i)] for h in HORIZONS] for i in range(1000)])
    scenes = [json.dumps(initial, sort_keys=True) for initial, _ in sequences]
    first_tasks = np.array([tasks[0] for _, tasks in sequences])
    first_outcomes = lengths > 0
    all_tasks = sorted({t for _, tasks in sequences for t in tasks})
    reconstructed = {h: defaultdict(lambda: dict(nums=0, success_nums=0)) for h in HORIZONS}
    common = defaultdict(list)
    for i, (_, tasks) in enumerate(sequences):
        assert len(tasks) == 5
        for position, task in enumerate(tasks):
            for j, h in enumerate(HORIZONS):
                if lengths[i, j] >= position:
                    reconstructed[h][task]["nums"] += 1
                    reconstructed[h][task]["success_nums"] += int(lengths[i, j] > position)
            if np.all(lengths[i] >= position):
                common[task].append(dict(sequence=i, position=position + 1,
                                         success=(lengths[i] > position).astype(int).tolist()))
    for h in HORIZONS:
        assert reconstructed[h] == blobs[h]["task_stats"]
    rows = {}
    for task in all_tasks:
        ids = np.flatnonzero(first_tasks == task).tolist()
        values = np.array([item["success"] for item in common[task]])
        rows[task] = dict(first_task=summarize(ids, first_outcomes, scenes),
                          all_reached={str(h): reconstructed[h][task] for h in HORIZONS},
                          commonly_reached=dict(count=len(values),
                                                successes={str(h): int(values[:, j].sum()) for j, h in enumerate(HORIZONS)},
                                                warning="Same chain and task position, but later task states and RNG can differ."))

    scene_array = np.array(scenes)
    full_map = {task: best_column(first_outcomes[first_tasks == task].sum(0)) for task in sorted(set(first_tasks))}
    full_choices = np.array([full_map[t] for t in first_tasks])
    held_choices = np.ones(1000, dtype=int)
    for scene in sorted(set(scenes)):
        train = scene_array != scene
        for task in sorted(set(first_tasks[~train])):
            choice = best_column(first_outcomes[train & (first_tasks == task)].sum(0))
            held_choices[~train & (first_tasks == task)] = choice
    selected = first_outcomes[np.arange(1000), held_choices]
    baseline = first_outcomes[:, 1]
    for task in full_map:
        mask = first_tasks == task
        rows[task]["first_task"].update(
            same_sample_preferred_horizon=HORIZONS[full_map[task]],
            scene_heldout_successes=int(selected[mask].sum()),
            scene_heldout_choices=dict(Counter(str(HORIZONS[j]) for j in held_choices[mask])))
    result = dict(
        sources=sources,
        scope="Exploratory atomic-task analysis of existing full 1000-chain fixed9/12/15 runs; no mixed policy rollout.",
        audit=dict(sequences_per_horizon=1000, all_task_stats_reconstructed=True,
                   initial_scenes=len(set(scenes)), first_task_types=len(full_map), all_task_types=len(all_tasks)),
        first_task_lookup=dict(
            rule="Maximum success count per task; ties prefer 12, then 15, then 9; absent tasks use 12.",
            fixed_successes={str(h): int(first_outcomes[:, j].sum()) for j, h in enumerate(HORIZONS)},
            same_sample_successes=int(first_outcomes[np.arange(1000), full_choices].sum()),
            leave_one_initial_scene_out=dict(successes=int(selected.sum()),
                                             rescued=int((selected & ~baseline).sum()),
                                             broken=int((~selected & baseline).sum()),
                                             chosen=dict(Counter(str(HORIZONS[j]) for j in held_choices))),
            limitations="Only first-task outcomes are counterfactually observed from a common start. This is exploratory benchmark reuse, not independent final validation or five-task-chain performance."),
        tasks=rows,
    )
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    table = ["| 原子任务 | 首任务样本数 | 首任务 h9 | 首任务 h12 | 首任务 h15 | 三组均到达的任务位置数 | 共同到达 h9 | 共同到达 h12 | 共同到达 h15 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for task, row in rows.items():
        first, reached = row["first_task"], row["commonly_reached"]
        first_counts = [str(first["successes"][str(h)]) if first["successes"] else "—" for h in HORIZONS]
        counts = [str(reached["successes"][str(h)]) for h in HORIZONS]
        table.append("| " + " | ".join([task, str(first["count"]), *first_counts, str(reached["count"]), *counts]) + " |")
    header = ("# 原子任务步长分析：全部任务计数\n\n"
              "首任务三组起始条件一致；后续任务仅保证都到达同一序号和位置，环境状态、随机流可能不同。"
              "成功数除以相应样本数才是成功率。此表不能直接转为部署规则，也不能拼接为混合策略成绩。\n\n")
    OUTPUT.with_suffix(".md").write_text(header + "\n".join(table) + "\n", encoding="utf-8")
    print(json.dumps({"audit": result["audit"], "first_task_lookup": result["first_task_lookup"], "output": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
