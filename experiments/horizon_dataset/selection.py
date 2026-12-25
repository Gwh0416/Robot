# 用途：排除旧轨迹及旧初始场景，按首任务轮流选择新场景，并预先按场景分组划分开发集。
from collections import defaultdict
import hashlib
import json


def key(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def make_plan(sequences, old_manifest, seed, max_sequences=0):
    old_indices = sorted({r["sequence_index"] for r in old_manifest["nodes"]})
    if any(i < 0 or i >= len(sequences) for i in old_indices):
        raise ValueError("Excluded source indices do not fit this sequence cache")
    old_pairs = {key(sequences[i]) for i in old_indices}
    old_initials = {key(sequences[i][0]) for i in old_indices}
    buckets = defaultdict(list)
    for index, (initial, tasks) in enumerate(sequences):
        if index in old_indices or key((initial, tasks)) in old_pairs or key(initial) in old_initials:
            continue
        buckets[tasks[0]].append(index)
    for task, indices in buckets.items():
        indices.sort(key=lambda i: key((seed, "candidate_order", i)))
    offsets = {task: 0 for task in buckets}
    used, plan = set(), []
    tasks = sorted(buckets)
    while True:
        added = False
        for task in tasks:
            indices = buckets[task]
            while offsets[task] < len(indices):
                index = indices[offsets[task]]
                offsets[task] += 1
                initial_key = key(sequences[index][0])
                if initial_key in used:
                    continue
                used.add(initial_key)
                # Split is fixed before rollouts and shared by all nodes from this scene.
                split = "validation" if int(key((seed, "split", initial_key))[:8], 16) % 5 == 0 else "train"
                plan.append(dict(sequence_index=index, initial_key=initial_key,
                                 sequence_key=key(sequences[index]), first_task=task, split=split))
                added = True
                break
            if max_sequences and len(plan) >= max_sequences:
                return plan, dict(sequence_indices=old_indices, initial_keys=sorted(old_initials), sequence_keys=sorted(old_pairs))
        if not added:
            break
    return plan, dict(sequence_indices=old_indices, initial_keys=sorted(old_initials), sequence_keys=sorted(old_pairs))
