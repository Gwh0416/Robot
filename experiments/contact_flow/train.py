"""Train standard Flow with a learned push-phase prior for the starting actions."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.datasets.calvin import VISUAL_KEYS
from experiments.depth_state_scratch.train import DEVICE, train_from_cli
from .data import prepare_variant
from .prior import OBJECTIVE


def output_dir(run_dir, smoke):
    root = Path(__file__).resolve().parent / "runs"
    return Path(run_dir).resolve() if run_dir else root / ("smoke" if smoke else "b32")


def contact_flow_loss(policy, prior, batch, generator=None):
    observations, text, actions = batch
    text = text.to(DEVICE, non_blocking=True)
    actions = actions.to(DEVICE, non_blocking=True)
    visuals = [observations[name].to(DEVICE, non_blocking=True) for name in VISUAL_KEYS]
    task = observations["push_task"].to(DEVICE, non_blocking=True)
    phase = observations["push_phase"].to(DEVICE, non_blocking=True)
    state = observations["push_state"].to(DEVICE, non_blocking=True)
    with torch.autocast("cuda", dtype=torch.float16):
        if policy.have_connector:
            text = policy.nets["language_connecter"](text)
        condition = policy.nets["modality_fusioner"](*visuals, text)
        logits = prior.phase_logits(condition.detach(), state)
        noise = torch.randn(actions.shape, device=DEVICE, dtype=actions.dtype, generator=generator)
        start = prior.initial_sample(noise, task, logits.detach())
        time = torch.rand(len(actions), device=DEVICE, dtype=torch.float32, generator=generator)
        velocity = actions - start
        sample = start + time[:, None, None] * velocity
        predicted = policy.nets["noise_pred_net"](sample, time, global_cond=condition)
    active = task != 0
    phase_loss = F.binary_cross_entropy_with_logits(logits.float(), phase, reduction="none")
    phase_loss = (phase_loss * active).sum() / active.sum().clamp_min(1)
    return F.mse_loss(predicted.float(), velocity) + 0.1 * phase_loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(arm="contact_flow")
    train_from_cli(parser, output_dir, default_first_batch_size=32, batch_loss=contact_flow_loss,
                   objective=OBJECTIVE, prepare_variant=prepare_variant)


if __name__ == "__main__":
    main()
