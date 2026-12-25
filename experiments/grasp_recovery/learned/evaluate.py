"""Evaluate a trained correction policy on all 1000 standard CALVIN chains."""

import argparse
from collections import deque
from pathlib import Path
import time

import numpy as np
import torch

from evaluation_runtime import CALVIN_TASK_RESET_ROLLOUT, reset_environment, rollout, sequence_seed
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from experiments.grasp_recovery.run import metrics, prepare as fixed12_reference, read
from experiments.horizon_dataset.selection import key
from .collect import RUNS
from .features import ACTION_STEPS, IMAGE_SIZE, TASKS, TASK_INDEX, features
from .model import CorrectionNet, commands_from_output
from .parallel import collect
from .train import MODEL


MAX_CORRECTION_STEPS = 96


class LearnedCorrection:
    def __init__(self, model, task, threshold):
        self.model, self.task, self.threshold = model, task, threshold
        self.actions = deque()
        self.event = None
        self.executed = 0
        self.calls = 0
        self.consecutive = 0

    @torch.inference_mode()
    def predict(self, obs):
        image, state = features(obs)
        output, logit = self.model(torch.from_numpy(image[None]), torch.from_numpy(state[None]),
                                   torch.tensor([TASK_INDEX[self.task]], dtype=torch.long))
        self.calls += 1
        if not torch.isfinite(output).all() or not torch.isfinite(logit).all():
            raise RuntimeError("Correction model outputs nonfinite actions")
        return commands_from_output(output[0].numpy()), float(logit[0].sigmoid())

    def step(self, obs, elapsed, budget):
        if self.event is None and elapsed >= 24 and elapsed % 12 == 0 and budget - elapsed >= 24:
            actions, score = self.predict(obs)
            self.consecutive = self.consecutive + 1 if score > self.threshold else 0
            if self.consecutive >= 2:
                state = obs["robot_obs"]
                self.event = dict(reason="learned", step=elapsed, probability=score,
                                  holding=bool(state[-1] < 0 and .022 <= state[6] <= .074))
                self.actions.extend(actions)
        if self.event is not None and self.executed < MAX_CORRECTION_STEPS:
            if not self.actions:
                actions, _ = self.predict(obs)
                self.actions.extend(actions)
            self.executed += 1
            return self.actions.popleft()
        return None


def factory(cfg):
    from evaluation_runtime import make_env
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits

    threadpool_limits(limits=1)
    torch.set_num_threads(1)
    checkpoint = torch.load(cfg["learned_checkpoint"], map_location="cpu", weights_only=True)
    correction = CorrectionNet().eval()
    correction.load_state_dict(checkpoint["weights"])
    env = make_env(cfg["dataset_path"], show_gui=False)
    oracle = instantiate(OmegaConf.load(cfg["task_config"]))

    def run(policy, job):
        initial, tasks = job["sequence"]
        reset_environment(env, initial, job["policy_seed"])
        records = []
        timing = dict(env=0., model=0., steps=0)
        budget = cfg["ep_len"]
        for task in tasks:
            learner = LearnedCorrection(correction, task, checkpoint["threshold"]) if task in TASK_INDEX else None
            elapsed = predictions = 0
            restarted = False

            def step(obs, language):
                nonlocal elapsed, predictions, restarted
                proposed = learner.step(obs, elapsed, budget) if learner is not None else None
                elapsed += 1
                if proposed is not None:
                    return proposed
                if learner is not None and learner.event is not None and not restarted:
                    policy.reset()
                    restarted = True
                action = policy.step(obs, language)
                predictions += bool(policy.last_step_info["replanned"])
                return action

            success = rollout(env, step, oracle, task, timing, ep_len=budget,
                              reset_fn=policy.reset, protocol=CALVIN_TASK_RESET_ROLLOUT)
            records.append(dict(task=task, success=success, steps=elapsed, predictions=predictions,
                                correction_steps=learner.executed if learner else 0,
                                correction_calls=learner.calls if learner else 0,
                                recovery=learner.event if learner else None))
            if not success:
                break
        return dict(id=job["id"], index=job["id"], completed=sum(row["success"] for row in records),
                    predictions=sum(row["predictions"] for row in records), steps=timing["steps"], tasks=records)

    return env, run


def validate(result, manifest, sequences):
    index = result["index"]
    base = manifest["rows"][index]
    records, score = result["tasks"], result["completed"]
    if (result["identity"] != manifest["identity"] or result["id"] != index
            or [r["task"] for r in records] != list(sequences[index][1][:len(records)])
            or len(records) != min(score + 1, 5)
            or [r["success"] for r in records] != [True] * score + [False] * (len(records) - score)
            or sum(r["steps"] for r in records) != result["steps"]
            or sum(r["predictions"] for r in records) != result["predictions"]):
        raise ValueError(f"Inconsistent chain result {index}")
    armed = False
    for record in records:
        event, steps = record["recovery"], record["steps"]
        if not 1 <= steps <= manifest["config"]["ep_len"]:
            raise ValueError(f"Invalid task duration on sequence {index}")
        if event is not None:
            armed = True
            if (record["task"] not in TASK_INDEX or not 24 <= event["step"] < steps
                    or record["correction_steps"] != min(MAX_CORRECTION_STEPS, steps-event["step"])):
                raise ValueError(f"Invalid correction on sequence {index}")
        elif record["correction_steps"] != 0:
            raise ValueError(f"Unexpected control on sequence {index}")
    if not armed and (score, result["steps"], result["predictions"]) != (
            base["fixed12"], base["steps"], base["predictions"]):
        raise ValueError(f"Disabled recovery differs from the fixed-12 baseline on sequence {index}")


def execute(output, manifest, sequences, workers, limit):
    path = output / "manifest.json"
    if path.is_file() and read(path) != manifest:
        raise ValueError("The output directory is for a different model or protocol")
    save_json(path, manifest)
    cfg, results, pending = manifest["config"], {}, []
    for index, sequence in enumerate(sequences):
        path = output / "chains" / f"{index:04d}.json"
        if path.is_file():
            result = read(path)
            if result["index"] != index:
                raise ValueError(f"Wrong sequence in {path}")
            validate(result, manifest, sequences)
            results[index] = result
        else:
            pending.append(dict(id=index, sequence=sequence, policy_seed=sequence_seed(cfg["seed"], index)))
    pending = pending[:limit]
    print(f"[resume] {len(results)}/1000 completed; {len(pending)} scheduled", flush=True)
    start = time.perf_counter()

    def report():
        pairs = [(manifest["rows"][index], value) for index, value in sorted(results.items())]
        save_json(output / "report.json", dict(identity=manifest["identity"],
                  status="complete" if len(results) == len(sequences) else "partial",
                  indices=sorted(results), model_sha256=manifest["learned_sha256"],
                  correction_calls=sum(r["correction_calls"] for v in results.values() for r in v["tasks"]),
                  **metrics(pairs, sequences)))

    def save(result):
        index = result["index"]
        result["identity"] = manifest["identity"]
        validate(result, manifest, sequences)
        save_json(output / "chains" / f"{index:04d}.json", result)
        results[index] = result
        print(f"[chain] {len(results)}/1000 index={index} "
              f"{manifest['rows'][index]['fixed12']}->{result['completed']} "
              f"elapsed={time.perf_counter() - start:.0f}s", flush=True)
        if len(results) % 10 == 0:
            report()

    if pending:
        from experiments.multimodal_horizon.rollouts import runtime
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1), runtime(cfg, collecting=False, with_env=False) as (model, _, _):
            collect(model, cfg, pending, factory, workers, save)
    report()
    print(f"[report] {output / 'report.json'}", flush=True)


def main():
    default_checkpoint = MODEL / "best.pt"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=default_checkpoint)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--allow_smoke", action="store_true")
    args = parser.parse_args()
    if args.num_workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use positive worker and limit counts")
    path = args.checkpoint.resolve()
    if not path.is_file():
        if path == default_checkpoint.resolve():
            script = Path(__file__).with_name("train.ps1")
            parser.exit(2, f"Trained checkpoint is missing: {path}\n"
                        f"Run in PowerShell: & '{script}'\n"
                        "Wait for [ready] and the checkpoint path before starting evaluation.\n")
        parser.error(f"Checkpoint file does not exist: {path}")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["smoke"] and not (args.allow_smoke and args.limit):
        raise ValueError("Use a trained model for the full evaluation")
    base, sequences = fixed12_reference()
    if (bundle["tasks"] != list(TASKS) or bundle["horizon"] != ACTION_STEPS
            or bundle["image_size"] != IMAGE_SIZE or bundle["base_checkpoint_sha256"] != base["checkpoint_sha256"]
            or not 0. <= bundle["threshold"] <= 1.):
        raise ValueError("Correction model and base evaluation do not match")
    cfg = dict(base["config"], learned_checkpoint=str(path))
    code = {p.name: sha256_file(p) for p in Path(__file__).parent.glob("*.py")}
    manifest = dict(config=cfg, rows=base["rows"], base_identity=base["identity"],
                    learned_sha256=sha256_file(path), model_epoch=bundle["epoch"], code=code)
    manifest["identity"] = key(manifest)
    output = RUNS / f"learned_full_{manifest['identity'][:10]}"
    print(f"[plan] 1000 sequences, fixed-12 baseline reused, model epoch={bundle['epoch']}\n[output] {output}",
          flush=True)
    if not args.plan_only:
        with RunLock(output):
            execute(output, manifest, sequences, args.num_workers, args.limit)


if __name__ == "__main__":
    main()
