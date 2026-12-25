"""Capture the native proposal once and sample alternatives from its condition."""
import numpy as np
import torch
from diffusers import DDPMScheduler


class Proposals:
    def __init__(self, model):
        self.model = model
        self.scheduler = DDPMScheduler.from_config(model.noise_scheduler.config)

    @torch.no_grad()
    def sample(self, obs, task, alternative_seeds):
        model = self.model
        if model.action_output_num != 0 or model.action_horizon != 12 or model.horizon_selector is not None:
            raise RuntimeError("Candidate sampling requires a fixed-12 replan boundary")
        previous = model.action.detach().cpu().numpy().copy() if model.action is not None else None
        conditions = []
        hook = model.actor["modality_fusioner"].register_forward_hook(
            lambda _module, _inputs, output: conditions.append(output.detach()))
        try:
            native_first = model.step(obs, task)
        finally:
            hook.remove()
        if len(conditions) != 1 or model.action_output_num != 1:
            raise RuntimeError("Expected one native proposal with its first action prepared")
        condition = conditions[0]
        plans = [model.action.detach().clone()]
        native_rng = model.generator.get_state()
        for seed in alternative_seeds:
            generator = torch.Generator(device=model.device).manual_seed(seed)
            sample = torch.randn((1, model.pred_horizon, 7), device=model.device, generator=generator)
            self.scheduler.set_timesteps(model.num_diffusion_iters)
            for step in self.scheduler.timesteps:
                prediction = model.actor["noise_pred_net"](sample=sample, timestep=step, global_cond=condition)
                sample = self.scheduler.step(prediction, step, sample, generator=generator).prev_sample
            plans.append(sample[0])
        if not torch.equal(native_rng, model.generator.get_state()):
            raise RuntimeError("Alternative sampling advanced the native RNG")
        plans = torch.stack(plans).cpu().numpy()
        commands = plans[:, 1:13].copy()
        commands[..., :6] *= model.speed_factor
        commands[..., 6] = np.where(commands[..., 6] > 0, 1, -1)
        if not np.all(np.isfinite(plans)) or not np.all(np.isfinite(condition.cpu().numpy())):
            raise RuntimeError("Nonfinite proposal or condition")
        np.testing.assert_array_equal(commands[0, 0], native_first)
        return dict(plans=plans, commands=commands, previous_plan=previous,
                    condition=condition.cpu().numpy().reshape(-1))
