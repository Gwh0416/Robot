import numpy as np

CONDITION_DIM = 1536
ROBOT_DIM = 15
SCHEMA = "task-start-fused-rgb-depth-language1536-robot15-task-onehot-v1"


def feature_vector(condition, robot_obs, task, vocabulary):
    if hasattr(condition, "detach"):
        condition = condition.detach().cpu().float().numpy()
    state = np.asarray(condition, dtype=np.float32).reshape(-1)
    robot = np.asarray(robot_obs, dtype=np.float32).reshape(-1)
    if state.size != CONDITION_DIM or robot.size != ROBOT_DIM:
        raise ValueError(f"Unexpected task-start features: {state.shape}, {robot.shape}")
    category = np.zeros(len(vocabulary), dtype=np.float32)
    if task in vocabulary:
        category[vocabulary.index(task)] = 1
    result = np.concatenate((state, robot, category))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite task-start input")
    return result
