import time
import numpy as np
import torch
import psutil
import os


def make_dummy_obs(hw=(224, 224), chw=False):
    H, W = hw
    if chw:
        # CHW -> 你的代码用 Image.fromarray 会容易出问题，所以这里只是提供选项
        rgb = (np.random.rand(3, H, W) * 255).astype(np.uint8)
        depth = (np.random.rand(3, H, W) * 255).astype(np.uint8)
    else:
        rgb = (np.random.rand(H, W, 3) * 255).astype(np.uint8)
        depth = (np.random.rand(H, W, 3) * 255).astype(np.uint8)

    obs = {
        "rgb_obs": {
            "rgb_static": rgb,
            "rgb_gripper": rgb.copy(),
        },
        "depth_obs": {
            "depth_static": depth,
            "depth_gripper": depth.copy(),
        },
    }
    return obs

def benchmark_agent(agent, obs, language="pick up the block", iters=200, warmup=20, reset_each_iter=False):
    agent.actor.eval()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    proc = psutil.Process(os.getpid())
    rss_before = proc.memory_info().rss

    # warmup（让 CUDA kernel、cuDNN、缓存都稳定）
    for _ in range(warmup):
        if reset_each_iter:
            agent.reset()
        _ = agent.step(obs, language)
    torch.cuda.synchronize()

    # timed
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times_ms = []

    for _ in range(iters):
        if reset_each_iter:
            agent.reset()

        starter.record()
        _ = agent.step(obs, language)
        ender.record()
        torch.cuda.synchronize()
        times_ms.append(starter.elapsed_time(ender))

    rss_after = proc.memory_info().rss

    times_ms = np.array(times_ms, dtype=np.float64)
    peak_mem_mib = torch.cuda.max_memory_allocated() / (1024**2)
    cur_mem_mib = torch.cuda.memory_allocated() / (1024**2)

    out = {
        "lat_ms_mean": float(times_ms.mean()),
        "lat_ms_p50": float(np.percentile(times_ms, 50)),
        "lat_ms_p95": float(np.percentile(times_ms, 95)),
        "throughput_step_per_s": float(1000.0 / times_ms.mean()),
        "gpu_mem_alloc_MiB": float(cur_mem_mib),
        "gpu_mem_peak_MiB": float(peak_mem_mib),
        "cpu_rss_delta_MiB": float((rss_after - rss_before) / (1024**2)),
        "iters": int(iters),
        "warmup": int(warmup),
        "note": "end-to-end GPTAgent.step() including preprocessing + CLIP text + fusion + diffusion loop",
    }
    return out
