# 用途：复用原策略，只读记录末3次DDPM动作估计、任务条件，并保存/恢复节点的策略状态。
import copy
import queue

import numpy as np
import torch

from SwinModel.inference.transformer_agent import GPTAgent

BUFFERS = ("rgb_statics", "rgb_grippers", "depth_statics", "depth_grippers", "action")
QUEUES = ("rgb_static_queue", "rgb_gripper_queue", "depth_static_queue", "depth_gripper_queue")
SCALARS = ("action_output_num", "active_horizon", "chunk_id", "last_horizon_decision", "last_step_info")


def features_from_records(records, condition, plan):
    clipped = torch.stack([row[1] for row in records])[:, 0, 1:16].float().cpu()
    raw = torch.stack([row[2] for row in records])[:, 0, 1:16].float().cpu()
    changes = clipped.diff(dim=0)
    final = plan[1:16].detach().float().cpu()
    per_action = {
        "translation_change": changes[..., :3].norm(dim=-1).mean(0).tolist(),
        "rotation_change": changes[..., 3:6].norm(dim=-1).mean(0).tolist(),
        "gripper_change": changes[..., 6].abs().mean(0).tolist(),
        "gripper_sign_flips": ((clipped[1:, :, 6] > 0) != (clipped[:-1, :, 6] > 0)).sum(0).tolist(),
        "clipped_fraction": (raw.abs() > 1).float().mean((0, 2)).tolist(),
    }
    return dict(timesteps=[row[0] for row in records], predicted_x0=clipped,
                unclipped_x0=raw, condition=condition.detach().float().cpu(),
                final_actions=final, per_action=per_action)


class RecordingScheduler:
    def __init__(self, scheduler):
        self.base = scheduler
        self.records = []
        self.enabled = False

    def __getattr__(self, name):
        return getattr(self.base, name)

    def step(self, *args, **kwargs):
        # Delegate ONCE, preserving the real generator and its exact consumption.
        result = self.base.step(*args, **kwargs)
        if self.enabled:
            t = int(kwargs["timestep"])
            x, noise = kwargs["sample"].detach(), kwargs["model_output"].detach()
            alpha = self.base.alphas_cumprod[t].to(device=x.device, dtype=x.dtype)
            raw = (x - (1 - alpha).sqrt() * noise) / alpha.sqrt()
            self.records.append((t, result.pred_original_sample.detach().clone(), raw))
            self.records = self.records[-3:]
        return result


class NodeAgent(GPTAgent):
    def __init__(self, checkpoint, speed_factor=1.0):
        super().__init__(checkpoint, speed_factor, action_horizon=12, horizon_options={"mode": "fixed"})
        self.checkpoint = None
        self.attach_recorder()

    def attach_recorder(self):
        self.noise_scheduler = RecordingScheduler(self.noise_scheduler)
        self.last_features = None

    @torch.no_grad()
    def step(self, obs, language):
        if self.action_output_num != 0:
            return super().step(obs, language)
        scheduler = self.noise_scheduler
        scheduler.records = []
        scheduler.enabled = True
        conditions = []
        handle = self.actor["modality_fusioner"].register_forward_hook(
            lambda module, inputs, output: conditions.append(output.detach()))
        try:
            action = super().step(obs, language)
            self.last_features = features_from_records(scheduler.records, conditions[0], self.action)
            return action
        finally:
            handle.remove()
            scheduler.enabled = False
            scheduler.records = []


def snapshot_policy(model):
    state = {name: None if getattr(model, name) is None else getattr(model, name).detach().cpu().clone()
             for name in BUFFERS}
    state.update({name: [value.detach().cpu().clone() for value in getattr(model, name).queue]
                  for name in QUEUES})
    state.update({name: copy.deepcopy(getattr(model, name)) for name in SCALARS})
    state["generator"] = model.generator.get_state().clone()
    return state


def restore_policy(model, state):
    for name in BUFFERS:
        value = state[name]
        setattr(model, name, None if value is None else value.to(model.device).clone())
    for name in QUEUES:
        values = queue.Queue()
        for value in state[name]:
            values.put(value.to(model.device).clone())
        setattr(model, name, values)
    for name in SCALARS:
        setattr(model, name, copy.deepcopy(state[name]))
    model.generator = torch.Generator(device=model.device)
    model.generator.set_state(state["generator"])
    model.action_horizon = 12

