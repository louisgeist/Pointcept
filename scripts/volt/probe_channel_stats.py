#!/usr/bin/env python
"""Per-channel mean / std of a frozen backbone's probe input on a downstream train split.

Writes {"mean": (C,), "std": (C,), "n_points", "n_samples", "config", "weight"} for
GridProbeSegmentorV2(channel_stats=...) / feat_norm="standardize" (a fixed StandardScaler on the
probe input, as in a classical linear probe). Samples go through the config's train transforms
(augmentations included), with the frozen backbone in eval mode under fp16 autocast, as in training.

    python scripts/volt/probe_channel_stats.py --config configs/dales/volt-...-study.py \
        --n-samples 48 --out ckpt/volt-tfix/channel_stats_dales_study.pt
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from pointcept.datasets import build_dataset, point_collate_fn  # noqa: E402
from pointcept.models import build_model  # noqa: E402
from pointcept.utils.config import Config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--weight", default=None, help="default: cfg.weight")
    ap.add_argument("--n-samples", type=int, default=48)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    cfg.model.pop("channel_stats", None)  # the statistics are what we compute here
    cfg.model.probes = {k: {**v, "feat_norm": None} for k, v in list(cfg.model.probes.items())[:1]}
    weight = args.weight or cfg.weight
    model = build_model(cfg.model).cuda().eval()
    state = torch.load(weight, map_location="cpu", weights_only=False)["state_dict"]
    info = model.load_state_dict({k.replace("module.", "", 1): v for k, v in state.items()}, strict=False)
    missing = [k for k in info.missing_keys if not k.startswith("heads.")]
    if missing:
        raise RuntimeError(f"backbone keys missing from {weight}: {missing[:5]}")

    ds = build_dataset(cfg.data.train)
    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(ds), generator=g)[: args.n_samples].tolist()
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, idx), batch_size=1, num_workers=args.num_workers,
        collate_fn=point_collate_fn,
    )
    s1 = s2 = None
    n = 0
    t0 = time.time()
    for i, batch in enumerate(loader):
        batch = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=bool(cfg.enable_amp)):
            model._fill_masked_feat_with_learned_value(batch)
            feat, _ = model._forward_backbone(batch)
        feat = feat[..., model.drop_leading_channels:].double()
        s1 = feat.sum(0) if s1 is None else s1 + feat.sum(0)
        s2 = (feat**2).sum(0) if s2 is None else s2 + (feat**2).sum(0)
        n += feat.shape[0]
        print(f"[{i + 1}/{len(idx)}] {feat.shape[0]} pts, {time.time() - t0:.0f}s", flush=True)
    mean = s1 / n
    std = (s2 / n - mean**2).clamp_min(0).sqrt()
    out = dict(mean=mean.float().cpu(), std=std.float().cpu(), n_points=n, n_samples=len(idx),
               config=args.config, weight=weight)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)
    print(f"saved {args.out}: C={mean.numel()}, n={n}, std median {std.median():.3f} "
          f"min {std.min():.3g} max {std.max():.3g}")


if __name__ == "__main__":
    main()
