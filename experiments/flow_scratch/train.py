"""Train the original SwinRobo architecture with standard flow matching."""

import argparse
from functools import partial
from pathlib import Path

from experiments.depth_state_scratch.train import loss_for_batch, train_from_cli
from .flow_matching import OBJECTIVE, flow_target


def output_dir(run_dir, smoke):
    root = Path(__file__).resolve().parent / "runs"
    return Path(run_dir).resolve() if run_dir else root / ("smoke_stage_batch" if smoke else "b32_stage_batch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.set_defaults(arm="flow")
    train_from_cli(parser, output_dir, default_first_batch_size=32,
                   batch_loss=partial(loss_for_batch, target_fn=flow_target), objective=OBJECTIVE)


if __name__ == "__main__":
    main()
