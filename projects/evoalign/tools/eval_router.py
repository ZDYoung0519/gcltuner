"""Report top-1 task classification on seen datasets, without selecting weights."""
import argparse
import csv
from pathlib import Path

import torch
from mmengine.config import Config
from gcltuner.tools.task_order import resolve_task_order
from projects.evoalign.tools.features import configure, load_features, options


def evaluate(cfg, root, stage, state, tests):
    order = resolve_task_order(cfg, stage)
    if state["order"] != order[:stage + 1]:
        raise ValueError("Checkpoint and evaluation task orders differ")
    names = [cfg.test_dataset[i].metainfo.name for i in order]
    cfg.router.feature_type = state.get("feature_type", "both")
    cfg.router.text_feature = state.get("text_feature", "pooled")
    weight = state["router"]["weight"]
    if weight.shape[0] != stage + 1:
        raise ValueError("Incorrect number of router classes")
    scores, correct, total = [], 0, 0
    for label, index in enumerate(state["order"]):
        key = (index, cfg.router.feature_type, cfg.router.text_feature)
        if key not in tests:
            tests[key] = load_features(cfg, index, "test")
        x = tests[key]
        hits = int(((x @ weight.T).argmax(1) == label).sum())
        scores.append(100 * hits / len(x))
        correct += hits
        total += len(x)
        print(f"  {names[label]}: {hits}/{len(x)} ({scores[-1]:.2f}%)")
    macro, micro = sum(scores) / len(scores), 100 * correct / total
    print(f"Stage {stage} macro {macro:.2f}% micro {micro:.2f}%", flush=True)
    with (root / "accuracy.csv").open("w" if stage == 0 else "a", newline="") as file:
        writer = csv.writer(file)
        if stage == 0:
            writer.writerow(["stage", "trained_on", *names, "macro_top1_pct", "micro_top1_pct"])
        writer.writerow([stage, names[stage], *[round(x, 4) for x in scores],
                         *([""] * (len(order)-len(scores))), round(macro, 4), round(micro, 4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--work-dir", type=Path, required=True)
    options(parser)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    configure(cfg, args)
    tests = {}
    for stage in range(len(resolve_task_order(cfg))):
        state = torch.load(args.work_dir / "router" / f"task{stage}.pth",
                           map_location="cpu", weights_only=True)
        if state.get("limit") != args.limit:
            raise ValueError("Use the same --limit as training")
        evaluate(cfg, args.work_dir, stage, state, tests)
