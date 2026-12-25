"""Compare two set-down paths on detected training anchors, without policy continuation."""
import argparse
from pathlib import Path

import numpy as np

from experiments.action_chunk_verifier.directed_push.run import CAMERA_OBS_SPACE, block_outcome, read, replay
from experiments.denoising_horizon.node_io import RunLock, save_json


def paths(detection, position_scale):
    delta = np.asarray(detection["current_xyz"]) - detection["initial_xyz"]
    lateral_steps, downward_steps, release_steps = 16, 14, 6
    release_start = lateral_steps + downward_steps
    base = np.zeros((release_start + release_steps, 7), dtype=np.float32)
    base[:lateral_steps, 1] = np.clip(-delta[1] / (lateral_steps * position_scale), -.85, .85)
    base[:release_start, 6] = -1
    base[release_start:, 6] = 1
    lowering = -np.clip((delta[2] - .012) / (downward_steps * position_scale), .1, .9)
    diagonal = base.copy()
    diagonal[:downward_steps, 2] = lowering
    staged = base.copy()
    staged[lateral_steps:release_start, 2] = lowering
    return {"diagonal": diagonal, "horizontal_first": staged}


def collect(run):
    from calvin_env.envs.play_table_env import get_env
    from threadpoolctl import threadpool_limits

    manifest = read(run / "manifest.json")
    directory = Path(manifest["config"]["collection_dir"])
    previous = Path(manifest["source"])
    rows = [row for row in manifest["rows"] if row["split"] == "train"]
    results = {}
    with threadpool_limits(limits=1):
        env = get_env(directory, obs_space=CAMERA_OBS_SPACE, show_gui=False)
        try:
            scale = env.robot.max_rel_pos * env.robot.magic_scaling_factor_pos
            for row in rows:
                name = row["source_id"]
                screen = read(run / "screen" / f"{name}.json")
                if screen["identity"] != manifest["identity"]:
                    raise ValueError(f"Screen identity mismatch for {name}")
                if screen["plan"] is None:
                    continue
                cached = read(previous / "sources" / f"{name}.json")
                variants = {}
                for variant, plan in paths(screen["detection"], scale).items():
                    _, obs, initial, info = replay(env, directory, row, cached)
                    trace = [block_outcome(initial, info, row["task"])]
                    for action in plan:
                        obs, _, _, info = env.step(action.copy())
                        trace.append(dict(tcp=obs["robot_obs"][:3], gripper_width_m=float(obs["robot_obs"][6]),
                                          **block_outcome(initial, info, row["task"])))
                    variants[variant] = dict(actions=plan, trace=trace)
                results[name] = variants
        finally:
            env.close()
            env.ownsPhysicsClient = False
    return dict(identity=manifest["identity"], scope="Training anchors; matched displacement and release timing.",
                cases=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    with RunLock(output):
        result = collect(args.run.resolve())
        save_json(output / "route_probe.json", result)
        for name, variants in result["cases"].items():
            for variant, entry in variants.items():
                final = entry["trace"][-1]
                print(f"{name} {variant}: support={final['on_original_support']} "
                      f"rise={final['block_rise_m']:.3f} m progress={final['progress_m']:.3f} m")


if __name__ == "__main__":
    main()
