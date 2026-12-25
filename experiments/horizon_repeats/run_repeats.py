# 用途：一键复用30个源节点，执行5组新的配对后续随机流分支，校验、断点续跑并汇总。
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT / "experiments/denoising_horizon/node_runs/nodes30_seed416_7b891c5371"


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def parse_args():
    parser = argparse.ArgumentParser(description="复用已保存动作块，仅更换其后的策略采样随机流")
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--repeat_seed", type=int, default=20261103)
    parser.add_argument("--validation_nodes", type=int, default=1)
    parser.add_argument("--node_ids", default=None, help="默认全部节点；可用逗号指定少量节点做工程检查")
    parser.add_argument("--ckpt_path", type=Path, default=None)
    parser.add_argument("--dataset_path", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--analyze_only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1 or args.validation_nodes < 1:
        parser.error("repeats and validation_nodes must be positive")
    return args


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare(args):
    from experiments.denoising_horizon.node_io import sha256_file
    source_dir = args.source_dir.resolve()
    source_path = source_dir / "manifest.json"
    source = read_json(source_path)
    validation, status, summary = (read_json(source_dir / p) for p in ("validation.json", "status.json", "summary.json"))
    if (not validation.get("passed") or validation.get("identity") != source["identity"]
            or status.get("status") != "complete" or not summary.get("complete")
            or summary.get("identity") != source["identity"]):
        raise RuntimeError("Source experiment is incomplete or failed validation")
    for relative, expected in source["code_sha256"].items():
        path = ROOT / relative.replace("\\", "/")
        if sha256_file(path) != expected:
            raise RuntimeError(f"Source implementation changed: {path}. Reproduce the source version before reusing its nodes.")
    selected = args.node_ids.split(",") if args.node_ids else [r["node_id"] for r in source["nodes"]]
    lookup = {r["node_id"]: r for r in source["nodes"]}
    if len(set(selected)) != len(selected) or any(n not in lookup for n in selected):
        raise ValueError("node_ids contain unknown or duplicate source nodes")
    rows = [lookup[n] for n in selected]
    if not rows or not 1 <= args.validation_nodes <= len(rows):
        raise ValueError("validation_nodes must fit selected source nodes")
    for row in rows:
        if sha256_file(source_dir / "nodes" / row["node_id"] / "node.pt") != row["node_sha256"]:
            raise RuntimeError(f"Source node file changed: {row['node_id']}")
    ckpt = (args.ckpt_path or Path(source["config"]["ckpt_path"])).resolve()
    if sha256_file(ckpt) != source["config"]["ckpt_sha256"]:
        raise RuntimeError("Checkpoint differs from source node collection")
    config = dict(source_dir=str(source_dir), source_manifest_sha256=sha256_file(source_path),
                  ckpt_path=str(ckpt), ckpt_sha256=source["config"]["ckpt_sha256"],
                  dataset_path=str((args.dataset_path or Path(source["config"]["dataset_path"])).resolve()),
                  node_ids=selected, repeats=args.repeats, repeat_seed=args.repeat_seed,
                  validation_nodes=args.validation_nodes, horizons=[9, 12, 15], subsequent_horizon=12,
                  speed_factor=source["config"]["speed_factor"],
                  intervention="only dedicated policy generator after shared A; environment/global RNG restored unchanged")
    hashes = {str((HERE / name).relative_to(ROOT)): sha256_file(HERE / name)
              for name in ("engine.py", "results.py", "run_repeats.py")}
    identity = hashlib.sha256(json.dumps(dict(source_identity=source["identity"], config=config, code=hashes), sort_keys=True).encode()).hexdigest()
    manifest = dict(identity=identity, source_identity=source["identity"], config=config,
                    code_sha256=hashes, source_code_sha256=source["code_sha256"], nodes=rows, created=now())
    output = (args.output_dir or HERE / "runs" / f"nodes{len(rows)}_r{args.repeats}_{identity[:10]}").resolve()
    if output == source_dir or source_dir in output.parents:
        raise ValueError("Repeat output must be outside the source run directory")
    return source, manifest, output


def main():
    args = parse_args()
    from experiments.denoising_horizon.node_io import RunLock, save_json
    from .results import summarize
    if args.analyze_only:
        output = args.output_dir or Path(read_json(HERE / "runs/latest_run.json")["output_dir"])
        with RunLock(output):
            result = summarize(output, read_json(output / "manifest.json"))
        print(json.dumps({k: result[k] for k in ("complete", "completed_branches", "expected_branches", "by_horizon", "repeatability_screen")}, ensure_ascii=False, indent=2))
        return

    import gc
    import importlib.metadata
    import logging
    import os
    import traceback
    import torch
    import hydra
    from omegaconf import OmegaConf
    from evaluation_runtime import configure_determinism, make_env
    from experiments.denoising_horizon.node_agent import NodeAgent
    from .engine import RepeatExperiment

    os.chdir(ROOT)
    configure_determinism(args.repeat_seed)
    if not torch.cuda.is_available():
        raise RuntimeError("Run in the Robot CUDA environment")
    source, manifest, output = prepare(args)
    packages = {name: importlib.metadata.version(name) for name in ("torch", "diffusers", "numpy", "pybullet")}
    if any(packages[name] != source["packages"][name] for name in packages):
        raise RuntimeError(f"Package versions differ from source run: current={packages}, source={source['packages']}")
    manifest.update(python=sys.version, packages=packages)
    pointer = HERE / "runs/latest_run.json"
    with RunLock(output):
        path = output / "manifest.json"
        if path.is_file():
            saved = read_json(path)
            if saved["identity"] != manifest["identity"]:
                raise RuntimeError("Source, configuration or code changed; choose a new --output_dir")
            manifest = saved
        else:
            save_json(path, manifest)
        result = summarize(output, manifest)
        if result["complete"] and read_json(output / "validation.json").get("passed"):
            previous = read_json(output / "status.json") if (output / "status.json").is_file() else {}
            save_json(output / "status.json", dict(status="complete", started=previous.get("started", manifest["created"]),
                                                   finished=previous.get("finished", now()),
                                                   completed_branches=result["completed_branches"], validation_passed=True))
            save_json(pointer, dict(output_dir=str(output), identity=manifest["identity"], status="complete", updated=now()))
            print(f"[DONE] All {result['completed_branches']} branches already completed: {output / 'summary.json'}", flush=True)
            return
        previous = read_json(output / "status.json") if (output / "status.json").is_file() else {}
        started = previous.get("started", now())
        save_json(pointer, dict(output_dir=str(output), identity=manifest["identity"], status="running", updated=now()))
        def progress(completed, expected):
            save_json(output / "status.json", dict(status="running", started=started, updated=now(),
                                                   completed_branches=completed, expected_branches=expected))
        progress(result["completed_branches"], result["expected_branches"])
        print(f"[output] {output}\n[source] {manifest['config']['source_dir']}\n"
              f"[plan] {len(manifest['nodes'])} nodes x {args.repeats} NEW future streams x 3 horizons; later fixed12; single policy/environment", flush=True)
        env = None
        try:
            logging.getLogger("fvcore.nn.jit_analysis").setLevel(logging.ERROR)
            checkpoint = torch.load(manifest["config"]["ckpt_path"], map_location="cpu", weights_only=False, mmap=True)
            minimal = {k: checkpoint[k] for k in ("model_state_dict", "fusion_mode", "policy_config", "execution_horizon_config") if k in checkpoint}
            model = NodeAgent(minimal, speed_factor=manifest["config"]["speed_factor"])
            del checkpoint, minimal
            gc.collect()
            conf = ROOT / "calvin_models/conf"
            annotations = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
            model.precompute_text_features(list(annotations.keys()))
            oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
            env = make_env(manifest["config"]["dataset_path"], show_gui=False)
            experiment = RepeatExperiment(model, env, oracle, manifest["config"]["source_dir"], source, output, manifest)
            experiment.validate(args.validation_nodes)
            experiment.run_repeats(progress)
            result = summarize(output, manifest)
            if not result["complete"]:
                raise RuntimeError("Repeat branches incomplete")
            save_json(output / "status.json", dict(status="complete", started=started, finished=now(),
                                                   completed_branches=result["completed_branches"], validation_passed=True))
            save_json(pointer, dict(output_dir=str(output), identity=manifest["identity"], status="complete", updated=now()))
            print(json.dumps(dict(by_horizon=result["by_horizon"], repeatability_screen=result["repeatability_screen"]), ensure_ascii=False, indent=2))
            print(f"[DONE] Results: {output / 'summary.json'}", flush=True)
        except Exception as exc:
            save_json(output / "failure.json", dict(error=str(exc), traceback=traceback.format_exc(), time=now()))
            save_json(output / "status.json", dict(status="failed", started=started, finished=now()))
            save_json(pointer, dict(output_dir=str(output), identity=manifest["identity"], status="failed", updated=now()))
            print(f"[FAILED] Details: {output / 'failure.json'}", flush=True)
            raise
        finally:
            if env is not None:
                env.close()
                env.ownsPhysicsClient = False


if __name__ == "__main__":
    main()
