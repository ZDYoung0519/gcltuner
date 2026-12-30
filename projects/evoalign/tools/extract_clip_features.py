"""Extract CLIP once and commit each dataset split separately."""
import argparse
import fcntl
import json

import torch
from mmengine.config import Config
from torch.utils.data import DataLoader, Subset
from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModel

from gcltuner.tools.task_order import resolve_task_order
from projects.evoalign.model.llava import instruction_outputs
from projects.evoalign.tools.features import KINDS, configure, folder, metadata, options, signature
from xtuner.registry import BUILDER


def collate(rows):
    return torch.stack([x["pixel_values"] for x in rows]), [x["text"] for x in rows]


@torch.no_grad()
def extract(cfg, indices, splits, device, force=False):
    vision = None
    path = cfg.visual_encoder_name_or_path
    for index in indices:
        root = folder(cfg, index)
        root.mkdir(parents=True, exist_ok=True)
        for split in splits:
            with (root / f".{split}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not force and metadata(cfg, index, split):
                    print("Cached", root, split, flush=True)
                    continue
                info = dict(signature=signature(cfg, index, split), shapes={}, bytes={})
                if vision is None:
                    vision = CLIPVisionModel.from_pretrained(path).float().eval().to(device)
                    text = CLIPTextModel.from_pretrained(path).float().eval().to(device)
                    tokenizer = CLIPTokenizer.from_pretrained(path)
                dataset = BUILDER.build(cfg[split + "_dataset"][index])
                if cfg.router.get("limit"):
                    dataset = Subset(dataset, range(min(len(dataset), cfg.router.limit)))
                loader = DataLoader(dataset, batch_size=cfg.router.feature_batch_size,
                                    num_workers=cfg.dataloader_num_workers, collate_fn=collate)
                chunks = {key: [] for key in KINDS}
                for step, (pixels, prompts) in enumerate(loader):
                    image = vision(pixels.to(device)).last_hidden_state[:, 0]
                    encoded = instruction_outputs(text, tokenizer, prompts, device)
                    for key, x in zip(KINDS, (image, encoded.last_hidden_state[:, 0], encoded.pooler_output)):
                        chunks[key].append(x.detach().to("cpu", copy=True).contiguous())
                    if step % 100 == 0:
                        print(root.name, split, step + 1, "/", len(loader), flush=True)

                marker = root / f"{split}.json"
                marker.unlink(missing_ok=True)
                for key in KINDS:
                    x = torch.cat(chunks.pop(key))
                    if len(x) != len(dataset) or not torch.isfinite(x).all():
                        raise ValueError(f"Bad features: {root}/{key}_{split}")
                    file = root / f"{key}_{split}.pt"
                    tmp = file.with_suffix(".tmp")
                    torch.save(x, tmp)
                    tmp.replace(file)
                    info["shapes"][key] = list(x.shape)
                    info["bytes"][key] = file.stat().st_size
                tmp = marker.with_suffix(".tmp")
                tmp.write_text(json.dumps(info, indent=2))
                tmp.replace(marker)
                print("Saved", root, split, info["shapes"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    options(parser)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    args = parser.parse_args()
    cfg = Config.fromfile(args.config)
    configure(cfg, args)
    splits = ["train", "test"] if args.split == "both" else [args.split]
    extract(cfg, resolve_task_order(cfg), splits, "cuda" if torch.cuda.is_available() else "cpu", args.force)
