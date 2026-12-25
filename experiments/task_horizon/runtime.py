from contextlib import contextmanager
from pathlib import Path

from evaluation_runtime import CAMERA_OBS_SPACE
from experiments.multimodal_horizon.rollouts import runtime as policy_runtime


@contextmanager
def runtime(cfg, training=False, with_env=True):
    # Reuse the exact frozen policy and benchmark environment setup.
    with policy_runtime(cfg, collecting=False, with_env=with_env and not training) as (model, env, oracle):
        training_env = None
        handle = None
        try:
            if training and with_env:
                from calvin_env.envs.play_table_env import get_env
                training_env = get_env(Path(cfg["collection_dir"]), obs_space=CAMERA_OBS_SPACE, show_gui=False)
                env = training_env
            condition = []
            def capture(module, args, out):
                condition[:] = [out.detach()]
            handle = model.actor["modality_fusioner"].register_forward_hook(capture)
            yield model, env, oracle, condition
        finally:
            if handle is not None:
                handle.remove()
            if training_env is not None:
                training_env.close()
                training_env.ownsPhysicsClient = False
