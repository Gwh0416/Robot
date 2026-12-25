"""Fixed-12 collection with a single GPU owner and local, per-step CALVIN checks."""

from dataclasses import dataclass

import numpy as np


def capture_denoiser(model):
    """Capture only the FP32 Swin forward. DDPM sampling and its generators stay eager."""
    import torch

    net = model.actor["noise_pred_net"]
    device = model.device
    timesteps = torch.arange(model.num_diffusion_iters, device=device)
    sample_buffer = torch.zeros(1, 16, 7, device=device)
    condition = torch.zeros(1, 1536, device=device)
    step = timesteps[-1:].clone()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.no_grad(), torch.cuda.stream(stream):
        for _ in range(4):
            net(sample_buffer, step, condition)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph, stream=stream):
        prediction = net(sample_buffer, step, condition)

    class CapturedDenoiser(torch.nn.Module):
        def forward(self, sample, timestep, global_cond):
            # The parent process serves requests serially on one CUDA stream.
            index = int(timestep)
            step.copy_(timesteps[index:index + 1])
            sample_buffer.copy_(sample)
            condition.copy_(global_cond)
            graph.replay()
            return prediction.clone()

    captured = CapturedDenoiser().eval()
    with torch.no_grad():
        for index in (9, 0):
            x = torch.full_like(sample_buffer, 0.25 + index / 20)
            c = torch.full_like(condition, 0.5 - index / 20)
            t = torch.tensor(index, dtype=torch.long)
            expected = net(x, t, c)
            actual = captured(x, t, c)
            if not torch.isfinite(actual).all() or not torch.equal(expected, actual):
                raise RuntimeError("CUDA Graph and eager Swin predictions differ")
    # Keep the weights alive at the exact addresses referenced by the graph.
    captured.original = net
    return captured


@dataclass(frozen=True)
class Fixed12Chunks:
    # Only this flag is sent to workers. The graph lives on the parent's model.
    use_cuda_graph: bool = True

    def prepare(self, model):
        if (model.obs_horizon != 2 or model.pred_horizon != 16 or model.action_horizon != 12
                or model.horizon_selector is not None or model.num_diffusion_iters != 10
                or model.actor["noise_pred_net"].training or model.speed_factor != 1.0):
            raise ValueError("Chunk collection requires the frozen fixed-12 DDPM policy")
        backend = "chunks_eager"
        if self.use_cuda_graph:
            try:
                model.actor["noise_pred_net"] = capture_denoiser(model)
                backend = "chunks_cuda_graph"
            except RuntimeError as error:
                print(f"[collect] CUDA Graph unavailable, using eager DDPM: {error}", flush=True)
        print(f"[collect] backend={backend} history=2 horizon=12", flush=True)
        return backend

    @staticmethod
    def replan(model, task, observations):
        # The previous plan's first action was emitted by model.step. The worker
        # executed the rest. Only observations after actions 11 and 12 survive
        # in the two-frame queue at the next planning boundary.
        if model.action_output_num != 1 or model.active_horizon != 12:
            raise RuntimeError("Unexpected policy cursor at the end of a fixed-12 chunk")
        previous, current = observations
        model.action_output_num = 11
        model.step(previous, task)
        if model.last_step_info["replanned"] or model.action_output_num != 0:
            raise RuntimeError("Unexpected replan on the penultimate observation")
        first = model.step(current, task)
        if not model.last_step_info["replanned"] or model.action_output_num != 1:
            raise RuntimeError("Missing replan at the fixed-12 boundary")
        commands = model.action[1:13].detach().cpu().numpy().copy()
        if not np.isfinite(commands).all():
            raise RuntimeError("Nonfinite continuation plan")
        commands[:, 6] = np.where(commands[:, 6] > 0, 1, -1)
        np.testing.assert_array_equal(first, commands[0])
        return commands

    @staticmethod
    def steps(env, commands, budget, request):
        history = []
        for start in range(0, budget, 12):
            if start:
                commands = request("chunk", observations=history)
            if commands.shape != (12, 7):
                raise RuntimeError("Expected 12 seven-dimensional actions")
            history = []
            for index in range(min(12, budget - start)):
                action = commands[index].copy()
                if index >= 10:
                    obs, _, _, info = env.step(action)
                    history.append(obs)
                else:
                    # CALVIN renders every camera in env.cameras inside step().
                    # Keep physics, scene updates, robot observations and task info.
                    cameras = env.cameras
                    env.cameras = []
                    try:
                        obs, _, _, info = env.step(action)
                    finally:
                        env.cameras = cameras
                yield action, obs, info
