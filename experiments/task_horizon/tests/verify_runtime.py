"""Real-GPU engineering check with forced task choices, not an accuracy experiment."""
import copy
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.denoising_horizon.node_io import fingerprint, save_json
from experiments.horizon_dataset.run_dataset import ROOT, read
from experiments.task_horizon.evaluation import execute_pending
from experiments.task_horizon.run import trained_run, benchmark_inputs
from experiments.task_horizon.runtime import runtime


class ForcedHead:
    def __init__(self, vocabulary, table):
        self.vocabulary, self.table = vocabulary, table

    def predict(self, vectors):
        return np.array([self.table[self.vocabulary[int(np.argmax(x[-len(self.vocabulary):]))]] for x in vectors])


def main():
    output, experiment = trained_run(None, True)
    cfg = experiment["config"]
    sequences = benchmark_inputs(cfg)
    vocabulary = cfg["vocabulary"]
    table = {t: [0.0, 0.0] for t in vocabulary}
    for i, task in enumerate(sequences[2][1]):
        table[task] = ([.2, -.1], [0.0, 0.0], [-.1, .2])[i % 3]
    bundle = dict(vocabulary=vocabulary,
        task_lookup=dict(table=table, margin=.02, seen_tasks=vocabulary),
        task_multimodal=dict(model=ForcedHead(vocabulary, table), margin=.02, seen_tasks=vocabulary))
    jobs = [(2, "fixed12"), (2, "task_lookup"), (3, "task_multimodal"), (2, "task_multimodal")]
    runs = {}
    with runtime(cfg, with_env=True) as (model, env, oracle, condition), threadpool_limits(limits=1):
        for workers in (1, 4):
            values = {}
            def completed(index, mode, score, policy, times):
                records = policy.finish(score)
                values[f"{index}_{mode}"] = dict(completed=score, tasks=copy.deepcopy(records),
                    histogram=dict(policy.histogram), steps=times["steps"], features_sha256=fingerprint(policy.vectors))
                print(f"[runtime check] workers={workers} index={index} mode={mode} completed={score}", flush=True)
            execute_pending(model, env, oracle, condition, cfg, bundle, sequences, jobs, workers, completed)
            runs[str(workers)] = values
    assert runs["1"] == runs["4"], "Serial/parallel task decisions, states or costs differ"
    assert {t["horizon"] for v in runs["1"].values() for t in v["tasks"]} == {9, 12, 15}
    assert runs["1"]["2_task_lookup"] == runs["1"]["2_task_multimodal"], "Identical forced choices should produce identical traces"
    old = read(ROOT / "experiments/multimodal_horizon/runs/nodes450_r3_a7348e6947/closed/0002_fixed12.json")
    value = runs["1"]["2_fixed12"]
    assert (value["completed"], value["steps"], value["histogram"]) == (old["completed"], old["times"]["steps"], old["horizons"])
    target = output / "runtime_verification.json"
    save_json(target, dict(passed=True, purpose="engineering parity with forced task choices; not benchmark accuracy",
                          historical_fixed12_matches=True, serial_parallel_equal=True, cases=runs["1"]))
    print(json.dumps(dict(passed=True, report=str(target))), flush=True)


if __name__ == "__main__":
    main()
