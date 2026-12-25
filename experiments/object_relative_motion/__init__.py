"""Object-relative motion supervision for the fixed-12 SwinRobo policy."""
from pathlib import Path


ARM = "motion"
ARMS = (ARM, "baseline")


def output_dir(run_dir, smoke):
    if run_dir is not None:
        return Path(run_dir).resolve()
    return Path(__file__).resolve().parent / "runs" / ("smoke_fabric" if smoke else "b32_fabric")
