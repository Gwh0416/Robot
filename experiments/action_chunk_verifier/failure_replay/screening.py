"""Collect one native fixed-12 outcome per source, then match failure/control anchors."""
from collections import Counter, defaultdict, deque

from experiments.action_chunk_verifier.engine import collect
from experiments.action_chunk_verifier.run import check_result, read
from experiments.denoising_horizon.node_io import save_json, sha256_file
from experiments.horizon_dataset.selection import key


def control_key(row):
    return row["task"], row["phase"]


def order_failures(rows):
    """Take turns across recordings so a single recording cannot fill the pool first."""
    recordings = defaultdict(deque)
    for row in rows:
        recordings[row["recording"]].append(row)
    while recordings:
        for recording in tuple(recordings):
            yield recordings[recording].popleft()
            if not recordings[recording]:
                del recordings[recording]


def select_anchors(rows, screened, quotas):
    selected, counts = [], {}
    for split in ("train", "held"):
        own = [row for row in rows if row["split"] == split and row["source_id"] in screened]
        failed, controls = [], defaultdict(deque)
        tally = Counter(early_success=0, success=0, failure=0)
        for row in own:
            result = screened[row["source_id"]]
            if result["status"] == "ended_before_anchor":
                tally["early_success"] += 1
            elif result["trials"][0][0]["success"]:
                tally["success"] += 1
                controls[control_key(row)].append(row)
            else:
                tally["failure"] += 1
                failed.append(row)

        hard = list(order_failures(failed))[:quotas[f"{split}/failure"]]
        selected.extend(dict(row, group="failure") for row in hard)
        matched = []
        for row in hard:
            if len(matched) == quotas[f"{split}/control"]:
                break
            available = controls[control_key(row)]
            if available:
                control = available.popleft()
                matched.append(dict(control, group="control", matched_to=row["source_id"]))
        selected.extend(matched)
        counts[split] = dict(tally, selected_failures=len(hard), selected_controls=len(matched),
                             selected_failure_recordings=len({r["recording"] for r in hard}),
                             eligible_failure_recordings=len({r["recording"] for r in failed}))
    return selected, counts


def collect_screen(output, manifest, workers):
    # Existing replay with only candidate 0 and no replacement continuation seed.
    # Its tail is the original fixed-12 rollout with the native RNG state restored.
    native = dict(config=dict(manifest["config"], candidates=1), identity=manifest["protocol_identity"])
    planned = manifest["sources"]
    rows = [dict(row, alternative_seeds=[], future_seeds=[None], pilot=False) for row in planned]
    pending, screened = [], {}

    def path_for(row):
        return output / "screen" / f"{row['source_id']}.json"

    for row in rows:
        path = path_for(row)
        if path.is_file():
            result = read(path)
            check_result(result, row, native)
            screened[row["source_id"]] = result
        else:
            pending.append(row)
    print(f"[screen/resume] {len(screened)}/{len(rows)} native trajectories saved", flush=True)

    def save_result(result):
        row = result["row"]
        result["identity"] = native["identity"]
        check_result(result, row, native)
        save_json(path_for(row), result)
        screened[row["source_id"]] = result
        if len(screened) % 10 == 0 or len(screened) == len(rows):
            print(f"[screen] {len(screened)}/{len(rows)}", flush=True)

    if pending:
        collect(native["config"], pending, workers, save_result)
    if len(screened) != len(rows):
        raise RuntimeError("Some native trajectories have no recorded result")
    return screened


def commit_anchors(output, manifest, rows, screened):
    results = []
    validated = set()
    for row in rows:
        name = row["source_id"]
        screening = screened[name]
        bucket = row["split"], row["group"]
        results.append(dict(row, screen_anchor=screening["anchor"], pilot=bucket not in validated,
                            screen_sha256=sha256_file(output / "screen" / f"{name}.json")))
        validated.add(bucket)
    branch = dict(config=manifest["config"], plan_identity=manifest["identity"], sources=results)
    branch["identity"] = key(branch)
    path = output / "branch_manifest.json"
    if path.is_file() and read(path) != branch:
        raise ValueError("The selected replay anchors changed after branching began")
    save_json(path, branch)
    return branch
