# 用途：按动作块统计两层建议的分布、熵和跳变，供实验JSON与续跑使用。
"""Small JSON counters for environment workers; intentionally no torch imports."""
SUM_FIELDS = ("valid_chunks", "invalid_chunks", "suggested_horizon_sum", "short_count_le3",
              "full_horizon_count", "full_coverage_count", "transition_count", "change_count",
              "absolute_change_sum", "large_jump_count_ge6", "short_full_jump_count",
              "entropy_count", "entropy_sum")
MAP_FIELDS = ("horizon_histogram", "invalid_reasons")


def empty_stage_stats():
    return dict({field: 0 for field in SUM_FIELDS}, **{field: {} for field in MAP_FIELDS})


def record_diagnostics(stats, previous, info, language):
    """Count once per new chunk. previous is per-sequence state, never serialized."""
    if not info.get("replanned") or not info.get("horizon_diagnostics"):
        return
    chunk_id = info["chunk_id"]
    for stage, advice in info["horizon_diagnostics"].items():
        entry = stats.setdefault(stage, empty_stage_stats())
        if not advice.get("valid"):
            entry["invalid_chunks"] += 1
            reason = advice.get("reason") or "unknown"
            entry["invalid_reasons"][reason] = entry["invalid_reasons"].get(reason, 0) + 1
            previous.pop(stage, None)
            continue
        horizon = int(advice["suggested_horizon"])
        entry["valid_chunks"] += 1
        entry["suggested_horizon_sum"] += horizon
        histogram = entry["horizon_histogram"]
        histogram[str(horizon)] = histogram.get(str(horizon), 0) + 1
        entry["short_count_le3"] += int(horizon <= 3)
        entry["full_horizon_count"] += int(horizon == 15)
        entry["full_coverage_count"] += int(advice.get("full_coverage", False))
        if advice.get("mean_entropy") is not None:
            entry["entropy_sum"] += float(advice["mean_entropy"])
            entry["entropy_count"] += 1
        prev = previous.get(stage)
        # A subtask reset restarts chunk_id at 0. Do not count across resets, tasks or invalid advice.
        if prev and prev[0] == language and chunk_id == prev[1] + 1:
            old = prev[2]
            delta = abs(horizon - old)
            entry["transition_count"] += 1
            entry["change_count"] += int(delta != 0)
            entry["absolute_change_sum"] += delta
            entry["large_jump_count_ge6"] += int(delta >= 6)
            entry["short_full_jump_count"] += int((old <= 3 and horizon == 15) or
                                                  (horizon <= 3 and old == 15))
        previous[stage] = (language, chunk_id, horizon)


def summarize_diagnostics(results, stats_by_sequence):
    records = [item["diagnostics"] for index, item in stats_by_sequence.items()
               if index in results and "diagnostics" in item]
    stages = {}
    for record in records:
        for name, incoming in record.items():
            total = stages.setdefault(name, empty_stage_stats())
            for field in SUM_FIELDS:
                total[field] += incoming[field]
            for field in MAP_FIELDS:
                for key, count in incoming[field].items():
                    total[field][key] = total[field].get(key, 0) + count
    for total in stages.values():
        n, transitions = total["valid_chunks"], total["transition_count"]
        total.update(mean_suggested_horizon=total["suggested_horizon_sum"] / n if n else None,
                     short_fraction_le3=total["short_count_le3"] / n if n else None,
                     full_horizon_fraction=total["full_horizon_count"] / n if n else None,
                     full_coverage_fraction=total["full_coverage_count"] / n if n else None,
                     mean_absolute_change=total["absolute_change_sum"] / transitions if transitions else None,
                     mean_entropy=total["entropy_sum"] / total["entropy_count"] if total["entropy_count"] else None)
    return dict(recorded_sequences=len(records), unrecorded_sequences=len(results) - len(records),
                stats_complete=len(records) == len(results), stages=stages)
