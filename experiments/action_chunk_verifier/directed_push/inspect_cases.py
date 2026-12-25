"""Read-only replay of persistent training failures. Simulator poses are audit labels."""
import argparse
from pathlib import Path

import numpy as np

from evaluation_runtime import CAMERA_OBS_SPACE
from experiments.action_chunk_verifier.failure_replay.run import HERE as FAILURE_DIR
from experiments.action_chunk_verifier.run import read
from experiments.denoising_horizon.node_io import fingerprint, save_json
from experiments.multimodal_horizon.training_data import reset_recorded


SOURCE = FAILURE_DIR / "runs/failure_k2k4_a235518a4d"


def inspect(output):
    from calvin_env.envs.play_table_env import get_env

    manifest = read(SOURCE / "branch_manifest.json")
    directory = Path(manifest["config"]["collection_dir"])
    env = get_env(directory, obs_space=CAMERA_OBS_SPACE, show_gui=False)
    cases = []
    try:
        camera = next(c for c in env.cameras if c.name == "static")
        for row in manifest["sources"]:
            if row["split"] != "train" or row["group"] != "failure" or not row["task"].startswith("push_"):
                continue
            value = read(SOURCE / "sources" / f"{row['source_id']}.json")
            color = row["task"].split("_")[1]
            key = f"block_{color}"
            reset_recorded(env, row, row["environment_seed"], directory)
            obs, info = env.get_obs(), env.get_info()
            start = np.array(info["scene_info"]["movable_objects"][key]["current_pos"])
            for action in value["prefix_actions"]:
                obs, _, _, info = env.step(np.asarray(action, dtype=np.float32))
            if fingerprint(obs) != row["screen_anchor"]["obs"]:
                raise RuntimeError(f"Saved observation did not replay: {row['source_id']}")
            block = np.array(info["scene_info"]["movable_objects"][key]["current_pos"])
            rgb, depth = obs["rgb_obs"]["rgb_static"], obs["depth_obs"]["depth_static"]
            x, y = camera.project(np.r_[block, 1.0])
            crop = rgb[max(0,y-3):y+4, max(0,x-3):x+4]
            item = dict(source_id=row["source_id"], task=row["task"], phase=row["phase"],
                        all_random_failed=not any(t["success"] for pair in value["trials"] for t in pair),
                        start_block=start, anchor_block=block, block_displacement=block-start,
                        tcp=obs["robot_obs"][:3], tcp_minus_block=obs["robot_obs"][:3]-block,
                        target_pixel=[int(x),int(y)], projected_pixel_rgb=rgb[y,x].tolist() if 0 <= x < rgb.shape[1] and 0 <= y < rgb.shape[0] else None,
                        near_rgb_median=np.median(crop.reshape(-1,3),axis=0) if crop.size else None)
            save_json(output / f"{row['source_id']}.json", item)
            np.savez_compressed(output / f"{row['source_id']}.npz", rgb=rgb, depth=depth, block=block, tcp=obs["robot_obs"][:3],
                                view=np.asarray(camera.viewMatrix), focal=camera.height/(2*np.tan(np.deg2rad(camera.fov)/2)))
            cases.append(item)
    finally:
        env.close()
        env.ownsPhysicsClient = False
    save_json(output / "summary.json", cases)
    for item in cases:
        print(item["source_id"],item["task"],"step",item["phase"],"all_fail",item["all_random_failed"],
              "move",np.round(item["block_displacement"],3),"tcp-block",np.round(item["tcp_minus_block"],3),
              "rgb",item["near_rgb_median"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "runs" / "training_inspection")
    inspect(parser.parse_args().output)
