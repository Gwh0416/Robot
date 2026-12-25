from pathlib import Path

from experiments.denoising_horizon.node_io import sha256_file
from experiments.horizon_dataset.run_dataset import ROOT, read
from experiments.horizon_dataset.selection import key

DEFAULT_BASELINE = ROOT / "experiments/multimodal_horizon/runs/nodes450_r3_a7348e6947"

# This historical run gained parallel scheduling after its manifest was created.
# These exact reviewed versions preserve index-seeded RNG and task-reset semantics.
# No other code drift is accepted (the frozen policy/environment hashes match).
PARALLEL_MIGRATION = {
    "experiments/multimodal_horizon/rollouts.py": (
        "2bed8fe8a7922bae77a9b79d0bcfe49ca35b22654622d80c57a8a76a56808efd",
        "8b746851d15065f814fc64c3cc9af0ad03d8a0a8f5e0ad97f1dafe48a4c1334e"),
    "experiments/multimodal_horizon/run.py": (
        "bf05f95b48c455fee69279bcdce0cc90eb217a287d323a78056af30b344aa946",
        "b764e284f9ed6bcaa596f629dedd6a61235f5d9f19a6b9af209f9f6f4c9b43cb"),
}


def load_baseline(source, experiment, sequences):
    source = Path(source).resolve()
    old = read(source / "experiment.json")
    cfg, previous = experiment["config"], old["config"]
    if (cfg["smoke"] or previous["smoke"] or len(sequences) != 1000
            or old["closed_indices"] != list(range(1000))
            or experiment["closed_indices"] != list(range(1000))):
        raise ValueError("Baseline reuse requires the complete formal 1000-sequence benchmark")
    for field in ("sequences_sha256", "ckpt_sha256", "protocol", "speed_factor", "closed_ep_len"):
        if cfg[field] != previous[field]:
            raise ValueError(f"Baseline configuration mismatch: {field}")
    if Path(cfg["dataset_path"]).resolve() != Path(previous["dataset_path"]).resolve():
        raise ValueError("Baseline validation dataset mismatch")
    for name, version in previous["packages"].items():
        if cfg["packages"].get(name) != version:
            raise ValueError(f"Baseline package mismatch: {name}")
    # Verify the historical execution code is still the audited implementation.
    # Current task-level code is independently checked by trained_run().
    migrations = {}
    for name, digest in old["code_sha256"].items():
        current = sha256_file(ROOT / name)
        if current != digest:
            if PARALLEL_MIGRATION.get(name.replace("\\", "/")) != (digest, current):
                raise ValueError(f"Historical baseline code changed: {name}")
            migrations[name] = dict(manifest=digest, reviewed_parallel_version=current)
    selector_sha = sha256_file(source / "selector.joblib")
    rows, hashes = {}, {}
    for index, sequence in enumerate(sequences):
        path = source / "closed" / f"{index:04d}_fixed12.json"
        row = read(path)
        if (row["identity"] != key((old["identity"], selector_sha, index, "fixed12"))
                or row["index"] != index or row["mode"] != "fixed12"
                or row["scene"] != key(sequence[0])
                or type(row["completed"]) is not int or not 0 <= row["completed"] <= 5
                or row["horizons"] != {"12": row["predictions"]}
                or row["predictions"] <= 0
                or not 0 < row["times"]["steps"] <= 5 * cfg["closed_ep_len"]):
            raise ValueError(f"Invalid historical fixed12 result: {path}")
        rows[index, "fixed12"] = row
        hashes[path.name] = sha256_file(path)
    report = read(source / "closed_loop.json")
    fixed = report["fixed12"]
    cases = list(rows.values())
    if (report["scope"] != "full_1000" or report["experiment_identity"] != old["identity"]
            or report["selector_sha256"] != selector_sha or fixed["sequences"] != 1000
            or fixed["avg_len"] != sum(r["completed"] for r in cases) / 1000
            or fixed["sr5"] != sum(r["completed"] == 5 for r in cases) / 1000
            or fixed["predictions"] != sum(r["predictions"] for r in cases)
            or fixed["env_steps"] != sum(r["times"]["steps"] for r in cases)):
        raise ValueError("Historical baseline differs from its completed benchmark report")
    provenance = dict(source=str(source), experiment_identity=old["identity"],
        experiment_sha256=sha256_file(source / "experiment.json"),
        selector_sha256=selector_sha, results_sha256=hashes, sequences=1000,
        report_sha256=sha256_file(source / "closed_loop.json"),
        reviewed_code_migrations=migrations,
        seed_policy="original sequence index; calvin_task_reset", reused=True)
    return rows, provenance
