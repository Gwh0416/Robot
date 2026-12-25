"""Replay existing SERIAL branches through parallel workers without changing training data."""
import argparse
from pathlib import Path
import time


def main():
    from threadpoolctl import threadpool_limits
    from experiments.denoising_horizon.node_io import fingerprint, save_json, sha256_file
    from experiments.horizon_dataset.run_dataset import read
    from experiments.task_horizon import run as original
    from experiments.task_horizon.collection import branch_path, checked_branch
    from experiments.task_horizon.runtime import runtime
    from .engine import execute

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, type=Path)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()
    output = args.run_dir.resolve()
    experiment = read(output / "experiment.json")
    if experiment["code_sha256"] != original.code_hashes():
        raise ValueError("Original experiment code changed")
    cfg = experiment["config"]
    original.benchmark_inputs(cfg)
    rows = experiment["candidate_plan"][:2]
    # All three horizons, two independent starts, and two different policy seeds.
    jobs = [(row, r, h) for row in rows for r in range(min(2, cfg["repeats"])) for h in (15, 9, 12)]
    reference, references_sha = {}, {}
    for row, repeat, horizon in jobs:
        path = branch_path(output, row, repeat, horizon)
        value = checked_branch(path, experiment, row, repeat, horizon, row["frame_sha256"])
        reference[row["start_id"], repeat, horizon] = value
        references_sha[str(path)] = sha256_file(path)
    checked = []
    def completed(row, repeat, horizon, value, vector):
        expected = reference[row["start_id"], repeat, horizon]
        for field in expected:
            if field != "identity" and not field.endswith("seconds") and value.get(field) != expected[field]:
                raise AssertionError(f"Parallel branch differs from saved serial branch: {row['start_id']} r={repeat} h={horizon} {field}")
        assert fingerprint(vector) == expected["feature_sha256"]
        checked.append(dict(start_id=row["start_id"], repeat=repeat, horizon=horizon,
                            steps=value["steps"], predictions=value["predictions"], success=value["success"]))
        print(f"[parity {len(checked)}/{len(jobs)}] {row['start_id']} r={repeat} h={horizon} PASS", flush=True)
    started = time.perf_counter()
    with runtime(cfg, training=True, with_env=False) as (model, env, oracle, condition), threadpool_limits(limits=1):
        execute(model, condition, cfg, jobs, args.num_workers, completed)
    for path, sha in references_sha.items():
        assert sha256_file(path) == sha, "Verification must not mutate source labels"
    report = dict(passed=True, original_identity=experiment["identity"], workers=args.num_workers,
        checked=len(checked), wall_seconds_including_model_and_worker_startup=time.perf_counter() - started,
        source_labels_unchanged=True, cases=checked,
        code_sha256={p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")})
    path = output / "parallel_collection_verification.json"
    save_json(path, report)
    print(f"[PASS] {path}", flush=True)


if __name__ == "__main__":
    main()
