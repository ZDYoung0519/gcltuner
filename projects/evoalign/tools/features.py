"""UCIT feature files are indexed by dataset, independently of training order."""
import json
from pathlib import Path

import torch

KINDS = ("vision", "text_first", "text_pooled")


def select_features(vision, first, pooled, feature_type, text_feature):
    text = {"first": first, "pooled": pooled}[text_feature]
    if feature_type == "vision":
        return vision
    if feature_type == "text":
        return text
    if feature_type == "both":
        return torch.cat((vision, text), dim=-1)
    raise ValueError(feature_type)


def folder(cfg, index):
    return Path(cfg.router.feature_dir).expanduser() / cfg.test_dataset[index].metainfo.name


def signature(cfg, index, split):
    ds = cfg[split + "_dataset"][index]
    clip = Path(cfg.visual_encoder_name_or_path)
    files = [Path(ds.data_path), clip / "pytorch_model.bin", clip / "config.json",
             clip / "preprocessor_config.json", clip / "tokenizer_config.json",
             clip / "vocab.json", clip / "merges.txt"]
    if ds.get("offline_processed_text_folder"):
        tokens = Path(ds.offline_processed_text_folder)
        files.extend(sorted(tokens.glob("*.arrow")))
    return dict(version=1, split=split, limit=cfg.router.get("limit"),
                image_folder=ds.image_folder, pad=ds.pad_image_to_square,
                template=str(cfg.prompt_template), sample_ratio=ds.get("sample_ratio", 1),
                files=[[str(p), p.stat().st_size, p.stat().st_mtime_ns] for p in files])


def metadata(cfg, index, split):
    root = folder(cfg, index)
    try:
        info = json.loads((root / f"{split}.json").read_text())
        if info["signature"] != signature(cfg, index, split):
            return None
        for kind in KINDS:
            if (root / f"{kind}_{split}.pt").stat().st_size != info["bytes"][kind]:
                return None
        return info
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_features(cfg, index, split):
    info = metadata(cfg, index, split)
    root = folder(cfg, index)
    if not info:
        raise RuntimeError(f"Missing or stale {root}/{split}. Run scripts/extract_features.sh first.")
    mode, text = cfg.router.feature_type, cfg.router.text_feature
    values = []
    for kind in KINDS:
        if (kind == "vision" and mode == "text") or (
                kind != "vision" and (mode == "vision" or kind != "text_" + text)):
            values.append(None)
            continue
        file = root / f"{kind}_{split}.pt"
        x = torch.load(file, map_location="cpu", weights_only=True)
        if list(x.shape) != info["shapes"][kind] or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid features: {file}")
        values.append(x)
    return select_features(*values, mode, text)


def options(parser):
    parser.add_argument("--feature-dir")
    parser.add_argument("--task-orders", type=int, nargs="+")
    parser.add_argument("--limit", type=int, help="Isolated smoke cache, first N rows of each split")


def configure(cfg, args):
    if args.feature_dir:
        cfg.router.feature_dir = args.feature_dir
    if args.task_orders is not None:
        cfg.task_orders = args.task_orders
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be positive")
        cfg.router.limit = args.limit
        cfg.router.feature_dir = str(Path(cfg.router.feature_dir) / f"smoke_{args.limit}")
        cfg.dataloader_num_workers = 0
