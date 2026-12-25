# 用途：一键执行节点采集、精确重放校验、30节点9/12/15分支和结果汇总，支持安全续跑。
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt_path", type=Path, default=ROOT / "SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt")
    parser.add_argument("--dataset_path", type=Path, default=None)
    parser.add_argument("--sequence_cache", type=Path, default=ROOT / "eval_sequences_1000.pt")
    parser.add_argument("--num_nodes", type=int, default=30)
    parser.add_argument("--pilot_nodes", type=int, default=3)
    parser.add_argument("--max_sequences", type=int, default=100)
    parser.add_argument("--nodes_per_sequence", type=int, default=3)
    parser.add_argument("--phase_steps", default="0,24,60")
    parser.add_argument("--ep_len", type=int, default=360)
    parser.add_argument("--min_remaining", type=int, default=60)
    parser.add_argument("--seed", type=int, default=416)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--analyze_only", action="store_true")
    args = parser.parse_args()
    args.phase_steps = [int(v) for v in args.phase_steps.split(",")]
    if (args.num_nodes < 1 or not 1 <= args.pilot_nodes <= args.num_nodes or args.max_sequences < 1
            or args.nodes_per_sequence < 1 or not 15 <= args.min_remaining <= args.ep_len
            or not args.phase_steps or len(set(args.phase_steps)) != len(args.phase_steps)
            or any(v < 0 or v % 12 or args.ep_len - v < args.min_remaining for v in args.phase_steps)):
        parser.error("Invalid node limits or phase steps (must be fixed12 boundaries with enough remaining budget)")
    return args


def main():
    args = parse_args()
    from .node_io import save_json, sha256_file, RunLock
    from .node_engine import summarize
    if args.analyze_only:
        output = args.output_dir
        if output is None:
            output = Path(json.loads((HERE / "node_runs/latest_run.json").read_text(encoding="utf-8"))["output_dir"])
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        result = summarize(output, manifest)
        print(json.dumps({k: v for k, v in result.items() if k != "nodes"}, ensure_ascii=False, indent=2))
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
    from .node_agent import NodeAgent
    from .node_engine import NodeExperiment

    os.chdir(ROOT)
    configure_determinism(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("This experiment requires the Robot CUDA environment")
    if args.dataset_path is None:
        paths = json.loads((ROOT / "config_path.json").read_text(encoding="utf-8"))
        args.dataset_path = Path(paths["CALVIN_dataset_path"]) / "task_ABC_D"
    sequence_path = args.sequence_cache.resolve()
    if not sequence_path.is_file():
        raise FileNotFoundError(f"Sequence cache required: {sequence_path}; use the cache from the completed evaluation")
    sequences = torch.load(sequence_path, map_location="cpu", weights_only=False)
    if args.max_sequences > len(sequences):
        raise ValueError("max_sequences exceeds the supplied sequence cache")
    config = dict(ckpt_path=str(args.ckpt_path.resolve()), dataset_path=str(args.dataset_path.resolve()),
                  num_nodes=args.num_nodes, pilot_nodes=args.pilot_nodes,
                  max_sequences=args.max_sequences, nodes_per_sequence=args.nodes_per_sequence,
                  phase_steps=args.phase_steps, ep_len=args.ep_len, min_remaining=args.min_remaining,
                  seed=args.seed, horizons=[9, 12, 15], baseline=12, speed_factor=1.0,
                  protocol="calvin_task_reset", development_pilot=True,
                  ckpt_sha256=sha256_file(args.ckpt_path),
                  sequences_sha256=hashlib.sha256(json.dumps(sequences).encode()).hexdigest())
    sources = [HERE / p for p in ("node_agent.py", "node_io.py", "node_engine.py", "run_nodes.py")]
    sources += [ROOT / p for p in ("evaluation_runtime.py", "SwinModel/inference/transformer_agent.py",
                                  "SwinModel/inference/horizon_config.py", "SwinModel/models/fusion/ModalityFusioner.py",
                                  "SwinModel/models/diffusion/diffusion_modules_Swin.py")]
    hashes = {str(p.relative_to(ROOT)): sha256_file(p) for p in sources}
    identity = hashlib.sha256(json.dumps(dict(config=config, code=hashes), sort_keys=True).encode()).hexdigest()
    output = (args.output_dir or HERE / "node_runs" / f"nodes{args.num_nodes}_seed{args.seed}_{identity[:10]}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    pointer = HERE / "node_runs/latest_run.json"
    with RunLock(output):
        path = output / "manifest.json"
        if path.is_file():
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if manifest["identity"] != identity:
                raise RuntimeError("Configuration, weights or code changed; choose a new --output_dir")
        else:
            manifest = dict(identity=identity, config=config, code_sha256=hashes, nodes=[], created=now(),
                            python=sys.version, packages={name: importlib.metadata.version(name)
                                                        for name in ("torch", "diffusers", "numpy", "pybullet")})
            save_json(path, manifest)
        for row in manifest["nodes"]:
            if sha256_file(output / "nodes" / row["node_id"] / "node.pt") != row["node_sha256"]:
                raise RuntimeError("Saved node was modified; refusing to reuse labels")
        save_json(pointer, dict(output_dir=str(output), identity=identity, status="running", updated=now()))
        print(f"[output] {output}\n[config] fixed12 development collection; {args.num_nodes} nodes, h=9/12/15, seed={args.seed}", flush=True)
        env = None
        started = now()
        try:
            logging.getLogger("fvcore.nn.jit_analysis").setLevel(logging.ERROR)
            checkpoint = torch.load(args.ckpt_path, map_location="cpu", weights_only=False, mmap=True)
            minimal = {k: checkpoint[k] for k in ("model_state_dict", "fusion_mode", "policy_config", "execution_horizon_config") if k in checkpoint}
            model = NodeAgent(minimal)
            del checkpoint, minimal
            gc.collect()
            conf = ROOT / "calvin_models/conf"
            annotations = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
            model.precompute_text_features(list(annotations.keys()))
            oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
            env = make_env(args.dataset_path, show_gui=False)
            experiment = NodeExperiment(model, env, oracle, sequences, output, manifest)
            experiment.collect(args.pilot_nodes)
            experiment.validate(args.pilot_nodes)
            experiment.collect(args.num_nodes)
            experiment.run_branches()
            result = summarize(output, manifest)
            if not result["complete"]:
                raise RuntimeError("Node branches incomplete")
            save_json(output / "status.json", dict(status="complete", started=started, finished=now(), validation_passed=True))
            save_json(pointer, dict(output_dir=str(output), identity=identity, status="complete", updated=now()))
            print(f"[DONE] {len(manifest['nodes'])} nodes; results: {output / 'summary.json'}", flush=True)
        except Exception as exc:
            save_json(output / "failure.json", dict(error=str(exc), traceback=traceback.format_exc(), time=now()))
            save_json(output / "status.json", dict(status="failed", started=started, finished=now()))
            save_json(pointer, dict(output_dir=str(output), identity=identity, status="failed", updated=now()))
            print(f"[FAILED] Details saved to {output / 'failure.json'}", flush=True)
            raise
        finally:
            if env is not None:
                env.close()
                env.ownsPhysicsClient = False


if __name__ == "__main__":
    main()
