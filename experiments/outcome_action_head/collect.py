"""Collect paired execution outcomes for actions proposed by the fixed-12 policy."""

import argparse
from contextlib import nullcontext
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from experiments.action_chunk_verifier.engine import collect
from experiments.action_chunk_verifier.run import CHECKPOINT, ROOT, TASK_CONFIG, check_result, read, seed, task_balanced
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.horizon_dataset.selection import key
from .accelerated import Fixed12Chunks


HERE = Path(__file__).resolve().parent
SPLITS = ("train", "held")
CANDIDATES = 4
HORIZON = 12
COLLECTOR = "experiments/outcome_action_head/collect.py"
ENGINE = "experiments/action_chunk_verifier/engine.py"
ACCELERATOR = "experiments/outcome_action_head/accelerated.py"
LEGACY_ENGINE_SHA256 = "3acbd5a5037e13787c5de719abfe8a874f79af547e63361f6445fa743aeb1623"
COMPATIBLE_COLLECTOR_SHA256 = {
    "13325823e3e10915d0c70ebf49b207d4e2527defb7a84df35b5cb9bdf6bc4e68",
    "3428d47ae1cdef76a161454a32436451ae3cc6850ceda3a9b20eed0c6607ddf4",
    # 仅新增 tqdm 进度条、移除逐源打印，采集计划与重放协议未变
    "17065f362b34895534ed7bd6dcf360071dbd8c83d8b75044135818576c2d9b18",
    "510899a5eff79ace56eda507eee2c9ec91495da0a0aaca1793764607996f1560",
}


def training_sources(directory, annotation_path, recording_path, master_seed, *, all_sources=False):
    annotations = np.load(annotation_path, allow_pickle=True).item()
    ranges = sorted((int(start), int(end)) for start, end in np.load(recording_path))
    if any(end >= following[0] for (_, end), following in zip(ranges, ranges[1:])):
        raise ValueError("Training recording ranges overlap")

    starts = np.array([start for start, _ in ranges])
    ordered = sorted(starts.tolist(), key=lambda start: key((master_seed, "recording", start)))
    held = set() if all_sources else set(ordered[::5])
    choices = {split: {} for split in SPLITS}
    for (first, last), task in zip(annotations["info"]["indx"], annotations["language"]["task"], strict=True):
        frame = int(first)
        index = int(np.searchsorted(starts, frame, side="right")) - 1
        if index < 0 or not frame <= int(last) <= ranges[index][1]:
            continue
        recording = ranges[index][0]
        split = "held" if recording in held else "train"
        task = str(task)
        source = (frame, task) if all_sources else frame
        if source not in choices[split] and (directory / f"episode_{frame:07d}.npz").is_file():
            choices[split][source] = dict(frame=frame, task=task, recording=recording, split=split)
    return choices, sorted(held)


def planned_sources(choices, phases, master_seed, *, smoke):
    if not smoke:
        # Each distinct start/task contributes once, before the task can end.
        for index, source in enumerate(choices["train"].values()):
            yield source, 0, index == 0
        return

    for split, per_phase in (("train", 2), ("held", 1)):
        for phase in phases:
            selected = task_balanced(choices[split].values(), per_phase,
                                     seed(master_seed, "outcome_phase", split, phase))
            for index, source in enumerate(selected):
                choices[split].pop(source["frame"])
                yield source, phase, split == "train" and phase == 0 and index == 0


def source_id(source, all_sources):
    prefix = f"{source['split']}_{source['frame']:07d}"
    return f"{prefix}_{source['task']}" if all_sources else prefix


def prepare(args):
    default_root = Path(read(ROOT / "config_path.json")["CALVIN_dataset_path"])
    directory = Path(args.training_dir or default_root / "task_D_D/training").resolve()
    if (directory.parent.name, directory.name) != ("task_D_D", "training"):
        raise ValueError("Collect outcomes only from task_D_D/training")

    checkpoint = Path(args.ckpt_path).resolve()
    annotation_path = directory / "lang_annotations/auto_lang_ann.npy"
    recording_path = directory / "ep_start_end_ids.npy"
    all_sources = not args.smoke
    phases = (0, 24) if args.smoke else (0,)
    choices, held_recordings = training_sources(directory, annotation_path, recording_path, args.seed,
                                                 all_sources=all_sources)
    repeats = 2 if args.smoke else args.paired_repeats
    rows = []
    for source, phase, pilot in planned_sources(choices, phases, args.seed, smoke=args.smoke):
        frame = source["frame"]
        identity = (args.seed, "outcome_action_head", frame)
        if all_sources:
            identity += (source["task"],)
        rows.append(dict(source, phase=phase, source_id=source_id(source, all_sources), pilot=pilot,
                         environment_seed=seed(*identity, "environment", bits=32),
                         policy_seed=seed(*identity, "policy"),
                         alternative_seeds=[seed(*identity, "proposal", k) for k in range(1, CANDIDATES)],
                         future_seeds=[seed(*identity, "continuation", k) for k in range(repeats)]))
        if not args.plan_only:
            rows[-1]["frame_sha256"] = sha256_file(directory / f"episode_{frame:07d}.npz")
    rows.sort(key=lambda row: (not row["pilot"], key((args.seed, "outcome_dispatch", row["source_id"]))))

    cfg = dict(collection_dir=str(directory), ckpt_path=str(checkpoint), task_config=str(TASK_CONFIG),
               horizon=HORIZON, ep_len=120 if args.smoke else 360, speed_factor=1.0, seed=args.seed,
               candidates=CANDIDATES, paired_repeats=repeats, smoke=args.smoke)
    if all_sources:
        cfg["all_sources"] = True
    manifest = dict(config=cfg, phases=list(phases), held_recordings=held_recordings, sources=rows)
    if args.plan_only:
        return manifest

    code_paths = [Path(__file__).resolve(), TASK_CONFIG,
                  *(ROOT / name for name in (
                      ENGINE, ACCELERATOR,
                      "experiments/action_chunk_verifier/proposals.py",
                      "experiments/action_chunk_verifier/run.py",
                      "experiments/denoising_horizon/node_agent.py",
                      "experiments/multimodal_horizon/training_data.py",
                      "experiments/multimodal_horizon/rollouts.py",
                      "SwinModel/inference/transformer_agent.py",
                      "SwinModel/models/diffusion/diffusion_modules_Swin.py",
                      "SwinModel/models/fusion/ModalityFusioner.py",
                      "evaluation_calvin.py",
                      "evaluation_runtime.py",
                      "calvin_models/conf/annotations/new_playtable_validation.yaml",
                  ))]
    manifest.update(checkpoint_sha256=sha256_file(checkpoint), annotations_sha256=sha256_file(annotation_path),
                    recordings_sha256=sha256_file(recording_path),
                    code_sha256={path.relative_to(ROOT).as_posix(): sha256_file(path) for path in sorted(code_paths)})
    manifest["identity"] = key(manifest)
    return manifest


def resume_manifest(current, saved):
    """Keep the old per-source identity only for the known step-by-step implementation."""
    if current == saved:
        return current
    old = saved["code_sha256"]
    if (old.get(COLLECTOR) in COMPATIBLE_COLLECTOR_SHA256
            and old.get(ENGINE) == LEGACY_ENGINE_SHA256 and ACCELERATOR not in old):
        hashes = current["code_sha256"].copy()
        hashes.pop(ACCELERATOR)
        hashes[COLLECTOR], hashes[ENGINE] = old[COLLECTOR], old[ENGINE]
        compatible = dict(current, code_sha256=hashes)
        compatible.pop("identity")
        compatible["identity"] = key(compatible)
        if compatible == saved:
            return saved
    raise ValueError("Collection inputs, protocol or code changed. Existing data was not modified.")


def scan_sources(output, manifest, execution_hashes):
    completed, pending = {}, []
    for row in manifest["sources"]:
        path = output / "sources" / f"{row['source_id']}.json"
        if not path.is_file():
            pending.append(row)
            continue
        value = read(path)
        check_result(value, row, manifest)
        # Legacy manifests retain their original hashes. Pin the new runtime
        # separately on every newly saved result, including after a restart.
        if "execution_sha256" in value and value["execution_sha256"] != execution_hashes:
            raise ValueError(f"Changed execution code for {path}. Existing data was not modified.")
        completed[row["source_id"]] = coverage_record(row, value)
    return completed, pending


def coverage(manifest, completed):
    summaries = {}
    cfg = manifest["config"]
    for split in SPLITS:
        planned = [row for row in manifest["sources"] if row["split"] == split]
        saved = [completed[row["source_id"]] for row in planned if row["source_id"] in completed]
        reached = [value for value in saved if value["status"] == "complete"]
        wins = [[sum(pair[candidate]["success"] for pair in value["trials"]) for candidate in range(cfg["candidates"])]
                for value in reached]
        summaries[split] = dict(planned=len(planned), completed=len(saved), reached=len(reached),
                                ended_before_anchor=len(saved) - len(reached),
                                varying_success=sum(len(set(counts)) > 1 for counts in wins),
                                all_fail=sum(not any(counts) for counts in wins),
                                all_success=sum(min(counts) == cfg["paired_repeats"] for counts in wins),
                                candidate_branches=len(reached) * cfg["candidates"] * cfg["paired_repeats"],
                                successful_branches=sum(map(sum, wins)),
                                recordings=sorted({value["row"]["recording"] for value in reached}),
                                tasks=dict(sorted(Counter(value["row"]["task"] for value in reached).items())),
                                phases=dict(sorted(Counter(str(value["row"]["phase"]) for value in reached).items())))
    return summaries


def coverage_record(row, value):
    record = dict(row=row, status=value["status"])
    if value["status"] == "complete":
        record["trials"] = [[dict(success=trial["success"]) for trial in pair] for pair in value["trials"]]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--training_dir", type=Path)
    parser.add_argument("--ckpt_path", type=Path, default=CHECKPOINT)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--paired_repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=416)
    parser.add_argument("--smoke", action="store_true", help="Check the pipeline on six sources with short rollouts")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--plan_only", action="store_true", help="Print the plan without simulation")
    preview.add_argument("--check_resume", action="store_true", help="Check the saved plan and results without writing")
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--no_cuda_graph", action="store_true", help="Keep chunk processing with eager DDPM")
    backend.add_argument("--original", action="store_true", help="Use the original per-step collector")
    args = parser.parse_args()
    if args.num_workers < 1 or not 0 <= args.seed < 2**32:
        parser.error("num_workers must be positive and seed must fit uint32")
    if args.paired_repeats < 3:
        parser.error("Provide at least 3 full-run paired repeats")

    if not args.plan_only:
        print("[check] Verifying the dataset, starting frames and base checkpoint...", flush=True)
    manifest = prepare(args)
    cfg = manifest["config"]
    rows = manifest["sources"]
    if not rows:
        parser.error("No annotated training sources were found.")
    run_name = "smoke" if args.smoke else "b32"
    output = ((args.run_dir or HERE / "runs" / run_name) / "collection").resolve()
    branches = len(rows) * cfg["candidates"] * cfg["paired_repeats"]
    print(f"[plan] sources={len(rows)} candidates={cfg['candidates']} paired_repeats={cfg['paired_repeats']} "
          f"branches<={branches} task_budget={cfg['ep_len']} workers={args.num_workers}", flush=True)
    if cfg.get("all_sources"):
        print(f"[plan] distinct_start_frames={len({row['frame'] for row in rows})}; source unit=start/task", flush=True)
    for split in SPLITS:
        group = [row for row in rows if row["split"] == split]
        phases_counts = dict(sorted(Counter(row["phase"] for row in group).items()))
        print(f"[plan:{split}] sources={len(group)} recordings={len({row['recording'] for row in group})} "
              f"tasks={len({row['task'] for row in group})} phases={phases_counts}", flush=True)
    print(f"[output] {output}", flush=True)
    if args.plan_only:
        return

    execution_hashes = {name: manifest["code_sha256"][name] for name in (COLLECTOR, ENGINE, ACCELERATOR)}
    guard = nullcontext() if args.check_resume else RunLock(output)
    with guard:
        manifest_path = output / "manifest.json"
        if manifest_path.is_file():
            manifest = resume_manifest(manifest, read(manifest_path))
        elif args.check_resume:
            parser.error(f"No saved collection at {output}")
        else:
            if any((output / "sources").glob("*.json")):
                raise ValueError(f"Saved sources exist without a manifest. Refusing to overwrite {output}")
            save_json(manifest_path, manifest)
        completed, pending = scan_sources(output, manifest, execution_hashes)
        print(f"[resume] {len(completed)}/{len(rows)} sources saved, {len(pending)} pending", flush=True)
        if args.check_resume:
            print("[resume] Check passed. No data written.", flush=True)
            return

        bar = tqdm(total=len(rows), initial=len(completed), desc="[collect]", unit="source",
                   position=0, leave=True, ncols=100, file=sys.stdout, mininterval=0.2,
                   bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]")

        def save_result(value):
            row = value["row"]
            value["identity"] = manifest["identity"]
            value["execution_sha256"] = execution_hashes
            value.setdefault("collection_backend", "original")
            check_result(value, row, manifest)
            save_json(output / "sources" / f"{row['source_id']}.json", value)
            completed[row["source_id"]] = coverage_record(row, value)
            bar.update(1)

        try:
            policy = None if args.original else Fixed12Chunks(use_cuda_graph=not args.no_cuda_graph)
            if pending and policy is not None:
                import torch
                torch.set_num_threads(1)
            collect(cfg, pending, args.num_workers, save_result, chunk_policy=policy)
        finally:
            bar.close()
        summaries = coverage(manifest, completed)
        report_path = output / "report.json"
        complete = len(completed) == len(rows)
        save_json(report_path, dict(identity=manifest["identity"], complete=complete, coverage=summaries))
        if not complete:
            raise RuntimeError("Collection incomplete. Rerun to resume from the last saved source.")
        for split, stats in summaries.items():
            print(f"[coverage:{split}] reached={stats['reached']}/{stats['planned']} "
                  f"varying_success={stats['varying_success']} all_fail={stats['all_fail']} "
                  f"all_success={stats['all_success']} recordings={len(stats['recordings'])} "
                  f"tasks={len(stats['tasks'])}", flush=True)
        print(f"[report] {report_path}", flush=True)


if __name__ == "__main__":
    main()
