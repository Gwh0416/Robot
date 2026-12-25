from collections import Counter
import numpy as np

from experiments.denoising_horizon.node_io import fingerprint
from .features import feature_vector

HORIZONS = (9, 12, 15)
MODES = ("fixed12", "task_lookup", "task_multimodal")


def choose(scores, margin):
    if margin is None or max(scores) <= margin:
        return 12
    return (9, 15)[int(np.argmax(scores))]


def decision(bundle, mode, task, vector):
    if mode == "fixed12":
        return 12, None, "fixed12"
    selector = bundle[mode]
    if task not in selector["seen_tasks"]:
        return 12, None, "unseen_task"
    if mode == "task_lookup":
        scores = selector["table"][task]
    elif mode == "task_multimodal":
        scores = selector["model"].predict(vector[None])[0].tolist()
    else:
        raise ValueError(f"Unknown policy mode: {mode}")
    if not np.isfinite(scores).all():
        raise ValueError("Selector returned non-finite advantages")
    h = choose(scores, selector["margin"])
    return h, list(scores), "advantage" if h != 12 else "default12"


class TaskPolicy:
    """The latch belongs to a sequence, never to the shared GPU model."""
    def __init__(self, model, bundle, condition, mode):
        if mode not in MODES:
            raise ValueError(mode)
        self.model, self.bundle, self.condition, self.mode = model, bundle, condition, mode
        self.records, self.vectors = [], []
        self.histogram = Counter()
        self.reset_task()

    def reset_task(self):
        # Called even when two consecutive atomic tasks have the same name.
        self.horizon, self.task = None, None

    def step(self, obs, task):
        first = self.horizon is None
        if not first and task != self.task:
            raise RuntimeError("Task changed without a task-boundary reset")
        if first and self.model.action_output_num != 0:
            raise RuntimeError("Task selection requires an empty action/history cache")
        # action_horizon is not included in the existing GPU slots. Set it on
        # EVERY call, including interleaved worker calls and subsequent chunks.
        self.model.action_horizon = 12 if first else self.horizon
        replanned = self.model.action_output_num == 0
        if first:
            self.condition.clear()
        action = self.model.step(obs, task)
        if first:
            if len(self.condition) != 1:
                raise RuntimeError("Missing fresh multimodal condition at task start")
            vector = feature_vector(self.condition[0], obs["robot_obs"], task, self.bundle["vocabulary"])
            h, scores, reason = decision(self.bundle, self.mode, task, vector)
            self.horizon, self.task = h, task
            # No env.step has happened yet. The common first action advanced the
            # cursor to 1; h>=9, so changing the length does not skip any action.
            if self.model.action_output_num != 1:
                raise RuntimeError("Unexpected first-action cursor")
            self.model.action_horizon = self.model.active_horizon = h
            self.model.last_horizon_decision.update(selected_horizon=h, mode=self.mode)
            self.model.last_step_info.update(selected_horizon=h)
            self.records.append(dict(task=task, horizon=h, predicted_advantages=scores, reason=reason,
                                     feature_sha256=fingerprint(vector), steps=0, predictions=0))
            self.vectors.append(vector)
        if self.model.active_horizon != self.horizon:
            raise RuntimeError("Execution horizon changed inside an atomic task")
        self.records[-1]["steps"] += 1
        if replanned:
            self.histogram[str(self.horizon)] += 1
            self.records[-1]["predictions"] += 1
        return action

    def finish(self, completed):
        if len(self.records) != min(5, completed + 1):
            raise RuntimeError("Task trace does not match chain completion")
        for i, row in enumerate(self.records):
            row["success"] = i < completed
            if row["predictions"] != (row["steps"] + row["horizon"] - 1) // row["horizon"]:
                raise RuntimeError("Task did not use a constant execution horizon")
        return self.records
