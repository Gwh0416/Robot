# 用途：一键采集150个新场景节点，自动重放校验、三组配对未来、断点续跑及来源分组导出。
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_EXCLUSION = ROOT / "experiments/denoising_horizon/node_runs/nodes30_seed416_7b891c5371"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def parse_args():
    parser = argparse.ArgumentParser(description="采集新来源轨迹并自动完成多随机流执行长度对照")
    parser.add_argument("--exclude_run", type=Path, default=DEFAULT_EXCLUSION)
    parser.add_argument("--sequence_cache", type=Path, default=ROOT / "eval_sequences_1000.pt")
    parser.add_argument("--ckpt_path", type=Path, default=None)
    parser.add_argument("--dataset_path", type=Path, default=None)
    parser.add_argument("--num_nodes", type=int, default=150)
    parser.add_argument("--nodes_per_sequence", type=int, default=3)
    parser.add_argument("--pilot_nodes", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--phase_steps", default="0,24,60")
    parser.add_argument("--ep_len", type=int, default=360)
    parser.add_argument("--min_remaining", type=int, default=60)
    parser.add_argument("--seed", type=int, default=416)
    parser.add_argument("--selection_seed", type=int, default=20261103)
    parser.add_argument("--repeat_seed", type=int, default=20261103)
    parser.add_argument("--max_sequences", type=int, default=0, help="0表示使用全部可用新场景作为候选")
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--analyze_only", action="store_true")
    args = parser.parse_args()
    args.phase_steps = [int(v) for v in args.phase_steps.split(",")]
    if (args.num_nodes < 1 or not 1 <= args.pilot_nodes <= args.num_nodes or args.nodes_per_sequence < 1
            or args.repeats < 1 or args.max_sequences < 0 or not args.phase_steps
            or len(set(args.phase_steps)) != len(args.phase_steps) or not 15 <= args.min_remaining <= args.ep_len
            or any(v < 0 or v % 12 or args.ep_len - v < args.min_remaining for v in args.phase_steps)):
        parser.error("Invalid node limits or phase steps; phases must be fixed12 boundaries with enough remaining budget")
    args.nodes_per_sequence = min(args.nodes_per_sequence, len(args.phase_steps))
    return args


def prepare(args):
    import importlib.metadata
    import torch
    from experiments.denoising_horizon.node_io import sha256_file
    from .selection import make_plan, key

    old_path = args.exclude_run.resolve() / "manifest.json"
    old = read(old_path)
    if read(args.exclude_run / "status.json")["status"] != "complete":
        raise RuntimeError("Excluded source experiment must be complete")
    sequences = torch.load(args.sequence_cache, map_location="cpu", weights_only=False)
    cache_sha = hashlib.sha256(json.dumps(sequences).encode()).hexdigest()
    if cache_sha != old["config"]["sequences_sha256"]:
        raise RuntimeError("Sequence cache differs from the old run; refusing index-based exclusion")
    plan, exclusions = make_plan(sequences, old, args.selection_seed, args.max_sequences)
    minimum_sources = (args.num_nodes + args.nodes_per_sequence - 1) // args.nodes_per_sequence
    if len(plan) < minimum_sources:
        raise ValueError(f"Only {len(plan)} unique NEW scenes, need at least {minimum_sources}")
    ckpt = (args.ckpt_path or Path(old["config"]["ckpt_path"])).resolve()
    if sha256_file(ckpt) != old["config"]["ckpt_sha256"]:
        raise RuntimeError("Checkpoint must match the completed B/32 experiment")
    packages = {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "numpy", "pybullet")}
    if packages != old["packages"]:
        raise RuntimeError("Use the same Robot dependencies as the completed experiment")
    paths = [HERE / name for name in ("selection.py", "collector.py", "reporting.py", "run_dataset.py")]
    paths += [ROOT / name for name in ("experiments/denoising_horizon/node_agent.py", "experiments/denoising_horizon/node_io.py",
              "experiments/denoising_horizon/node_engine.py", "experiments/horizon_repeats/engine.py", "experiments/horizon_repeats/results.py",
              "evaluation_runtime.py", "SwinModel/inference/transformer_agent.py", "SwinModel/inference/horizon_config.py",
              "SwinModel/models/fusion/ModalityFusioner.py", "SwinModel/models/diffusion/diffusion_modules_Swin.py")]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in paths}
    config = dict(exclude_run=str(args.exclude_run.resolve()), excluded_manifest_sha256=sha256_file(old_path),
                  sequence_cache=str(args.sequence_cache.resolve()), sequences_sha256=cache_sha,
                  ckpt_path=str(ckpt), ckpt_sha256=old["config"]["ckpt_sha256"],
                  dataset_path=str((args.dataset_path or Path(old["config"]["dataset_path"])).resolve()),
                  num_nodes=args.num_nodes, nodes_per_sequence=args.nodes_per_sequence, pilot_nodes=args.pilot_nodes,
                  repeats=args.repeats, phase_steps=args.phase_steps, ep_len=args.ep_len, min_remaining=args.min_remaining,
                  seed=args.seed, selection_seed=args.selection_seed, repeat_seed=args.repeat_seed,
                  max_sequences=args.max_sequences, candidate_plan_sha256=key(plan),
                  speed_factor=old["config"]["speed_factor"], horizons=[9, 12, 15], baseline=12,
                  protocol="calvin_task_reset", split_policy="initial scene hash, precommitted approx80/20 development train/validation",
                  packages=packages)
    identity = key(dict(config=config, code=hashes))
    output = (args.output_dir or HERE / "runs" / f"nodes{args.num_nodes}_r{args.repeats}_{identity[:10]}").resolve()
    protected = args.exclude_run.resolve()
    if output == protected or protected in output.parents:
        raise ValueError("Output must be separate from the excluded old run")
    experiment = dict(identity=identity, config=config, code_sha256=hashes, candidate_plan=plan,
                      exclusions=exclusions, created=now(), python=sys.version)
    return sequences, experiment, output


def repeat_manifest(experiment, source, source_dir):
    from experiments.denoising_horizon.node_io import sha256_file
    from .selection import key
    cfg = experiment["config"]
    return dict(identity=key((experiment["identity"], "future_repeats_v1")), source_identity=source["identity"],
                config=dict(source_dir=str(source_dir), source_manifest_sha256=sha256_file(source_dir / "manifest.json"),
                            repeats=cfg["repeats"], repeat_seed=cfg["repeat_seed"], validation_nodes=cfg["pilot_nodes"],
                            ckpt_path=cfg["ckpt_path"], ckpt_sha256=cfg["ckpt_sha256"], speed_factor=cfg["speed_factor"]),
                nodes=source["nodes"], code_sha256=experiment["code_sha256"], created=now())


def main():
    args = parse_args()
    from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
    from .reporting import export_sources, summarize_dataset
    if args.analyze_only:
        output = args.output_dir or Path(read(HERE / "runs/latest_run.json")["output_dir"])
        with RunLock(output):
            result = summarize_dataset(output, read(output / "source/manifest.json"), read(output / "repeats/manifest.json"))
        print(json.dumps({k: result[k] for k in ("complete", "completed_branches", "expected_branches", "coverage", "by_horizon")}, ensure_ascii=False, indent=2))
        return
    sequences, experiment, output = prepare(args)
    if args.plan_only:
        print(json.dumps(dict(output=str(output), target_nodes=args.num_nodes, formal_branches=args.num_nodes*args.repeats*3,
                              eligible_new_scenes=len(experiment["candidate_plan"]), exclusions=experiment["exclusions"],
                              first_candidates=experiment["candidate_plan"][:6]), ensure_ascii=False, indent=2))
        return

    import gc
    import logging
    import os
    import traceback
    import torch
    import hydra
    from omegaconf import OmegaConf
    from evaluation_runtime import configure_determinism, make_env
    from experiments.denoising_horizon.node_agent import NodeAgent
    from experiments.horizon_repeats.engine import RepeatExperiment
    from .collector import DatasetCollector
    from .selection import key

    os.chdir(ROOT)
    configure_determinism(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the Robot CUDA environment")
    pointer = HERE / "runs/latest_run.json"
    with RunLock(output):
        experiment_path = output / "experiment.json"
        if experiment_path.is_file():
            saved = read(experiment_path)
            if saved["identity"] != experiment["identity"]:
                raise RuntimeError("Code/configuration changed; choose a new output directory")
            experiment = saved
        else:
            save_json(experiment_path, experiment)
        cfg = experiment["config"]
        source_dir = output / "source"
        path = source_dir / "manifest.json"
        source_id = key((experiment["identity"], "new_scene_collection_v1"))
        if path.is_file():
            source = read(path)
            if source["identity"] != source_id:
                raise RuntimeError("Collection manifest differs from this experiment")
        else:
            source = dict(identity=source_id, config=cfg, code_sha256=experiment["code_sha256"], packages=cfg["packages"],
                          nodes=[], completed_sequences=[], candidate_plan=experiment["candidate_plan"],
                          exclusions=experiment["exclusions"], created=now())
            save_json(path, source)
        for row in source["nodes"]:
            if sha256_file(source_dir / "nodes" / row["node_id"] / "node.pt") != row["node_sha256"]:
                raise RuntimeError(f"Saved node changed: {row['node_id']}")
        previous = read(output / "status.json") if (output / "status.json").is_file() else {}
        started = previous.get("started", now())
        def update(stage, **extra):
            save_json(output / "status.json", dict(status="running", stage=stage, started=started, updated=now(), **extra))
        def complete(result):
            save_json(output / "status.json", dict(status="complete", stage="complete", started=started, finished=now(),
                                                   completed_nodes=len(source["nodes"]), completed_branches=result["completed_branches"]))
            save_json(pointer, dict(output_dir=str(output), identity=experiment["identity"], status="complete", updated=now()))
            print(f"[DONE] {len(source['nodes'])} nodes, {result['completed_branches']} branches: {output / 'summary.json'}", flush=True)
        if (output / "repeats/manifest.json").is_file():
            repeated = read(output / "repeats/manifest.json")
            expected = repeat_manifest(experiment, source, source_dir)
            if repeated["identity"] != expected["identity"] or repeated["config"] != expected["config"] or repeated["nodes"] != source["nodes"]:
                raise RuntimeError("Repeated branch metadata differs from source collection")
            result = summarize_dataset(output, source, repeated)
            valid_path = output / "repeats/validation.json"
            if result["complete"] and valid_path.is_file() and read(valid_path).get("passed"):
                complete(result)
                return
        save_json(pointer, dict(output_dir=str(output), identity=experiment["identity"], status="running", updated=now()))
        update("loading")
        print(f"[output] {output}\n[plan] {args.num_nodes} NEW-scene nodes x {args.repeats} streams x 3 horizons; "
              f"at least {(args.num_nodes+args.nodes_per_sequence-1)//args.nodes_per_sequence} scenes; old scenes excluded", flush=True)
        env = None
        try:
            logging.getLogger("fvcore.nn.jit_analysis").setLevel(logging.ERROR)
            checkpoint = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=False, mmap=True)
            minimal = {k: checkpoint[k] for k in ("model_state_dict", "fusion_mode", "policy_config", "execution_horizon_config") if k in checkpoint}
            model = NodeAgent(minimal, speed_factor=cfg["speed_factor"])
            del checkpoint, minimal
            gc.collect()
            conf = ROOT / "calvin_models/conf"
            model.precompute_text_features(list(OmegaConf.load(conf / "annotations/new_playtable_validation.yaml").keys()))
            oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
            env = make_env(cfg["dataset_path"], show_gui=False)
            def collected(current):
                coverage = export_sources(output, current)
                save_json(source_dir / "collection_status.json", coverage)
                update("collecting", completed_nodes=len(current["nodes"]), source_sequences=coverage["source_sequences"])
            collector = DatasetCollector(model, env, oracle, sequences, source_dir, source, progress=collected)
            collector.collect(args.pilot_nodes)
            update("validating_collection", completed_nodes=len(source["nodes"]))
            collector.validate(args.pilot_nodes)
            collector.collect(args.num_nodes)
            export_sources(output, source)
            repeated = repeat_manifest(experiment, source, source_dir)
            repeat_path = output / "repeats/manifest.json"
            if repeat_path.is_file():
                saved = read(repeat_path)
                if saved["identity"] != repeated["identity"] or saved["config"] != repeated["config"] or saved["nodes"] != repeated["nodes"]:
                    raise RuntimeError("Source collection changed since branching started")
                repeated = saved
            else:
                save_json(repeat_path, repeated)
            branches = RepeatExperiment(model, env, oracle, source_dir, source, output / "repeats", repeated)
            update("validating_repeats", completed_nodes=len(source["nodes"]))
            branches.validate(args.pilot_nodes)
            def progress(completed, expected):
                update("branching", completed_nodes=len(source["nodes"]), completed_branches=completed, expected_branches=expected)
                if completed < expected and completed % (args.repeats * 3 * 10) == 0:
                    summarize_dataset(output, source, repeated)
            branches.run_repeats(progress)
            result = summarize_dataset(output, source, repeated)
            if not result["complete"]:
                raise RuntimeError("Dataset branches incomplete")
            complete(result)
        except Exception as exc:
            save_json(output / "failure.json", dict(error=str(exc), traceback=traceback.format_exc(), time=now()))
            save_json(output / "status.json", dict(status="failed", started=started, finished=now()))
            save_json(pointer, dict(output_dir=str(output), identity=experiment["identity"], status="failed", updated=now()))
            print(f"[FAILED] Details: {output / 'failure.json'}", flush=True)
            raise
        finally:
            if env is not None:
                env.close()
                env.ownsPhysicsClient = False


if __name__ == "__main__":
    main()
