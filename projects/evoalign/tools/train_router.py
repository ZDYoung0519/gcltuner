"""Train the stage router from current training images and Gaussian replay."""
import argparse
from pathlib import Path

import torch
from torch import nn
from mmengine.config import Config
from sklearn.cluster import MiniBatchKMeans

from gcltuner.tools.task_order import resolve_task_order
from projects.evoalign.tools.eval_router import evaluate
from projects.evoalign.tools.features import configure, folder, load_features, metadata, options


def collate(rows):
    return torch.stack([x["pixel_values"] for x in rows]), [x["text"] for x in rows]


def summarize(features, clusters):
    labels = MiniBatchKMeans(n_clusters=min(clusters, len(features)), random_state=42,
                             n_init=3).fit_predict(features.numpy())
    groups = [features[labels == i] for i in sorted(set(labels))]
    return torch.stack([x.mean(0) for x in groups]), torch.stack(
        [x.var(0, unbiased=False).clamp_min(1e-6).sqrt() for x in groups])


def fit(memory, previous, settings, device):
    # Rehearse all seen tasks with equal probability. Never select on test data.
    width = memory[0][0].size(1)
    head = nn.Linear(width, len(memory), bias=False).to(device)
    if previous:
        with torch.no_grad():
            head.weight[:-1].copy_(previous["weight"])
    if len(memory) == 1:
        return head.cpu().state_dict()
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings.lr,
                                  weight_decay=settings.weight_decay)
    memory = [(mean.to(device), std.to(device)) for mean, std in memory]
    for _ in range(settings.epochs):
        for _ in range(settings.clusters):
            samples, labels = [], []
            count = max(1, settings.batch_size // len(memory))
            for stage, (mean, std) in enumerate(memory):
                ids = torch.randint(len(mean), (count,), device=device)
                samples.append(mean[ids] + torch.randn_like(std[ids]) * std[ids])
                labels.append(torch.full((count,), stage, device=device))
            loss = nn.functional.cross_entropy(head(torch.cat(samples)), torch.cat(labels))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return head.cpu().state_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("--cur-task", type=int, help="Single stage for the main training script")
    parser.add_argument("--work-dir", required=True, type=Path)
    options(parser)
    parser.add_argument("--feature-type", choices=["vision", "text", "both"])
    parser.add_argument("--text-feature", choices=["first", "pooled"])
    parser.add_argument("--clusters", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--weight-decay", type=float)
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    configure(cfg, args)
    for key in ("feature_type", "text_feature", "clusters", "epochs", "lr", "batch_size", "weight_decay"):
        value = getattr(args, key)
        if value is not None:
            cfg.router[key] = value
    order = resolve_task_order(cfg, args.cur_task)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    root = args.work_dir / "router"
    full = args.cur_task is None
    if full:
        for index in order:
            for split in ("train", "test"):
                if not metadata(cfg, index, split):
                    raise RuntimeError(f"Extract features first: {folder(cfg, index)} ({split})")
    root.mkdir(exist_ok=not full, parents=True)
    print("Output:", args.work_dir, "Order:", order, "Settings:", cfg.router)
    tests = {}
    memory, previous = [], None
    for stage in range(len(order)) if full else [args.cur_task]:
        index = order[stage]
        if not full and stage:
            state = torch.load(root / f"task{stage-1}.pth", map_location="cpu", weights_only=True)
            if (state["order"] != order[:stage] or state.get("limit") != args.limit
                    or state.get("feature_type", "both") != cfg.router.feature_type
                    or state.get("text_feature", "pooled") != cfg.router.text_feature):
                raise ValueError("Previous router settings differ. Choose a fresh WORK_DIR.")
            memory, previous = state["memory"], state["router"]
        if not full and not metadata(cfg, index, "train"):
            from projects.evoalign.tools.extract_clip_features import extract
            extract(cfg, [index], ["train"], device)
        torch.manual_seed(42)
        print(f"Training stage {stage}, dataset {index}", flush=True)
        x = load_features(cfg, index, "train")
        memory.append(summarize(x, cfg.router.clusters))
        del x
        previous = fit(memory, previous, cfg.router, device)
        if not torch.isfinite(previous["weight"]).all():
            raise ValueError("Non-finite router weights")
        state = dict(memory=memory, router=previous, order=order[:stage+1],
                     feature_type=cfg.router.feature_type, text_feature=cfg.router.text_feature,
                     limit=args.limit, settings=dict(cfg.router))
        output = root / f"task{stage}.pth"
        torch.save(state, output.with_suffix(".tmp"))
        output.with_suffix(".tmp").replace(output)
        if full:
            evaluate(cfg, args.work_dir, stage, state, tests)


if __name__ == "__main__":
    main()
