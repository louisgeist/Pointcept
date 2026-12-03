"""Build slim, Hugging Face-ready checkpoints of the released MALiBU3D backbones.

Training checkpoints carry optimizer / scheduler / scaler / hook state (~2/3 of the file) and, for Sonata,
the teacher + mask/unmask heads. A release keeps only what inference and frozen-backbone probing need:

* ``multitask`` entries (LitePT-B / PTv3 / SpUNet / KPConvX / Sonata-FT): the full ``state_dict`` of
  ``MultiTaskSegmentorV2`` (backbone + task heads + learned mask values), ``module.`` prefix stripped.
* ``ssl`` entry (Sonata pretrained): ``student.backbone.*`` renamed ``backbone.*``, plus the learned fill-in
  values of the masked inputs stored at the model root (``color_mask_value``, ``strength_mask_value``,
  shared by student and teacher). Probe and fine-tuning configs load both through
  ``CheckpointLoader(keywords="module.student.backbone", replacement="module.backbone")``: the backbone keys
  already have their final name, the mask values keep theirs.

Sources are the coordinate-fix checkpoints (retrain campaign, Jean Zay jobs listed in ENTRIES), copied to
``ckpt/coordfix/<run>/`` with their training ``config.py``. The model is rebuilt from this repository's
configs (``configs/malibu3d/``), and each training config's ``model`` block is checked against it.

Output (``<out>/<name>/``): ``model.pth`` (tensors + plain numbers only, ``torch.load(weights_only=True)``
safe), ``meta.json``. Also ``<out>/SHA256SUMS`` and ``<out>/_local/provenance.json`` (source paths + hashes;
NOT for upload).

Every output is verified: tensor-by-tensor equality with the source, then (unless --no-strict-load) a
``strict=True`` ``load_state_dict`` into the model rebuilt from the repository config.

    export PYTHONPATH=$PWD
    CUDA_VISIBLE_DEVICES=0 python scripts/hf_release/prepare_release.py --out ckpt_cleaned_coordfix
    CUDA_VISIBLE_DEVICES=0 python scripts/hf_release/prepare_release.py --only ptv3 --dry-run
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

from pointcept.models import build_model
from pointcept.utils.config import Config

REPO = Path(__file__).resolve().parents[2]

# name -> source checkpoint (coord-fix retrain), training config, repository config, kind.
ENTRIES = [
    dict(name="litept-b", job="2189301", wandb="louisgeist-ENPC/malibu3d_multi/a68y23bw", kind="multitask",
         src="ckpt/coordfix/litept-b-s2/model_best.pth", train_cfg="ckpt/coordfix/litept-b-s2/config.py",
         cfg="configs/malibu3d/multi-litept-b-v1m0-malibu3d.py"),
    dict(name="ptv3", job="1888234", wandb="louisgeist-ENPC/malibu3d_multi/qe977h0e", kind="multitask",
         src="ckpt/coordfix/ptv3/model_best.pth", train_cfg="ckpt/coordfix/ptv3/config.py",
         cfg="configs/malibu3d/multi-ptv3-v1m0-malibu3d.py"),
    dict(name="spunet", job="2135221", wandb="louisgeist-ENPC/malibu3d_multi/czed1ouc", kind="multitask",
         src="ckpt/coordfix/spunet/model_best.pth", train_cfg="ckpt/coordfix/spunet/config.py",
         cfg="configs/malibu3d/multi-spunet-v1m0-malibu3d.py"),
    dict(name="kpconvx", job="1888236", wandb="louisgeist-ENPC/malibu3d_multi/mngdq6y8", kind="multitask",
         src="ckpt/coordfix/kpconvx/model_best.pth", train_cfg="ckpt/coordfix/kpconvx/config.py",
         cfg="configs/malibu3d/multi-kpconvx-v1m0-malibu3d.py"),
    # Selected epoch: best in-domain linear probe (land cover, val mIoU), see the retrain campaign notes.
    dict(name="sonata-pretrained", job="1949608", wandb="louisgeist-ENPC/malibu3d_sonata/40z395er", kind="ssl",
         src="ckpt/coordfix/sonata-pretrain/epoch_140.pth", train_cfg="ckpt/coordfix/sonata-pretrain/config.py",
         cfg="configs/malibu3d/pretrain-sonata-v1m2-malibu3d.py"),
    # Multitask fine-tuning of sonata-pretrained (epoch 140).
    dict(name="sonata-ft", job="371375", wandb="louisgeist-ENPC/malibu3d_multi/hr1mxq45", kind="multitask",
         src="ckpt/coordfix/sonata-ft/model_best.pth", train_cfg="ckpt/coordfix/sonata-ft/config.py",
         cfg="configs/malibu3d/multi-sonata-ft-v1m0-malibu3d.py"),
]

SSL_PREFIX = "module.student.backbone."


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def to_plain(x):
    if isinstance(x, dict):
        return {k: to_plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_plain(v) for v in x]
    return x


def strip_module(k):
    return k[len("module."):] if k.startswith("module.") else k


def ssl_mask_keys(cfg_model):
    fmv = cfg_model.get("feature_mask_values") or {}
    if not fmv.get("enable", False):
        return []
    return [f"{k}_mask_value" for k in fmv.get("masked_feat_keys", [])]


def clean_state_dict(entry, ckpt, mask_keys=()):
    sd = {(k if k.startswith("module.") else "module." + k): v for k, v in ckpt["state_dict"].items()}
    if entry["kind"] == "ssl":
        out = {"backbone." + k[len(SSL_PREFIX):]: v for k, v in sd.items() if k.startswith(SSL_PREFIX)}
        if not out:
            raise RuntimeError(f"{entry['name']}: no '{SSL_PREFIX}*' keys in checkpoint")
        for m in mask_keys:
            if "module." + m not in sd:
                raise RuntimeError(f"{entry['name']}: learned mask value '{m}' missing from the checkpoint")
            out[m] = sd["module." + m]
    else:
        out = {strip_module(k): v for k, v in sd.items()}
    # detach + clone: drop any shared storage / autograd metadata so the file holds exactly the tensors
    return {k: v.detach().clone().contiguous() for k, v in out.items()}


def load_cfg_model(path):
    return to_plain(Config.fromfile(str(REPO / path)).model)


def diff_dicts(a, b, prefix=""):
    """List the differing leaves of two plain config dicts."""
    out = []
    for k in sorted(set(a) | set(b), key=str):
        p = f"{prefix}.{k}" if prefix else str(k)
        if k not in a or k not in b:
            out.append(f"{p}: {a.get(k, '<absent>')!r} != {b.get(k, '<absent>')!r}")
        elif isinstance(a[k], dict) and isinstance(b[k], dict):
            out += diff_dicts(a[k], b[k], p)
        elif a[k] != b[k]:
            out.append(f"{p}: {a[k]!r} != {b[k]!r}")
    return out


def verify_equal(expected, cleaned_path):
    got = torch.load(cleaned_path, map_location="cpu", weights_only=True)["state_dict"]
    assert set(got) == set(expected), (
        f"key mismatch: only-cleaned={sorted(set(got) - set(expected))[:3]} "
        f"only-source={sorted(set(expected) - set(got))[:3]}")
    for k, v in expected.items():
        assert got[k].dtype == v.dtype and torch.equal(got[k], v), f"tensor differs: {k}"
    assert not any(k.startswith("module.") for k in got), "module. prefix left in keys"
    return got


def verify_strict_load(entry, cfg_model, state_dict, mask_keys):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if entry["kind"] == "ssl":
        model = build_model(cfg_model["backbone"]).to(device)
        sd = {k[len("backbone."):]: v for k, v in state_dict.items() if k.startswith("backbone.")}
        res = model.load_state_dict(sd, strict=False)
        # embedding.mask_token only exists in the pretraining model (masked SSL); kept in the release
        # (like Meta's official Sonata ckpt) so pretraining can be resumed, ignored by probe models.
        assert not res.missing_keys, f"missing keys: {res.missing_keys[:5]}"
        assert set(res.unexpected_keys) <= {"embedding.mask_token"}, res.unexpected_keys
        rest = sorted(set(state_dict) - {"backbone." + k for k in sd})
        assert rest == sorted(mask_keys), f"non-backbone keys {rest} != learned mask values {mask_keys}"
    else:
        model = build_model(cfg_model).to(device)
        model.load_state_dict(state_dict, strict=True)  # raises on missing / unexpected / shape mismatch
    return device


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="ckpt_cleaned")
    ap.add_argument("--only", nargs="*", help="entry names to (re)build; default all")
    ap.add_argument("--dry-run", action="store_true", help="report sizes / keys / config diffs, write nothing")
    ap.add_argument("--no-strict-load", action="store_true", help="skip the model rebuild + strict load")
    args = ap.parse_args()

    out_root = REPO / args.out
    entries = [e for e in ENTRIES if not args.only or e["name"] in args.only]
    unknown = set(args.only or []) - {e["name"] for e in ENTRIES}
    if unknown:
        sys.exit(f"unknown entries: {sorted(unknown)} (known: {[e['name'] for e in ENTRIES]})")

    provenance = {}
    for e in entries:
        src = REPO / e["src"]
        print(f"\n=== {e['name']} ({e['kind']}, job {e['job']}) <- {e['src']}")
        cfg_model = load_cfg_model(e["cfg"])
        diffs = diff_dicts(load_cfg_model(e["train_cfg"]), cfg_model)
        print(f"  model block: training config vs {e['cfg']}: "
              + ("identical" if not diffs else f"{len(diffs)} difference(s)"))
        for d in diffs:
            print(f"    {d}")
        mask_keys = ssl_mask_keys(cfg_model) if e["kind"] == "ssl" else []

        src_ckpt = torch.load(src, map_location="cpu", weights_only=False)
        sd = clean_state_dict(e, src_ckpt, mask_keys)
        n_params = sum(v.numel() for v in sd.values())
        dtypes = sorted({str(v.dtype) for v in sd.values()})
        print(f"  tensors={len(sd)} params={n_params / 1e6:.2f}M dtypes={dtypes} "
              f"epoch={src_ckpt.get('epoch')} best_metric_value={src_ckpt.get('best_metric_value')}")
        for m in mask_keys:
            print(f"  {m} = {sd[m].flatten().tolist()}")
        if args.dry_run:
            continue

        dst = out_root / e["name"]
        dst.mkdir(parents=True, exist_ok=True)
        payload = {"state_dict": sd, "epoch": int(src_ckpt["epoch"])}
        if e["kind"] == "multitask":
            payload["best_metric_value"] = float(src_ckpt["best_metric_value"])
        torch.save(payload, dst / "model.pth")
        del src_ckpt

        verify_equal(sd, dst / "model.pth")
        print("  [ok] tensor-by-tensor equal to source, weights_only=True loadable")
        if not args.no_strict_load:
            dev = verify_strict_load(e, cfg_model,
                                     torch.load(dst / "model.pth", weights_only=True)["state_dict"], mask_keys)
            print(f"  [ok] strict load into the model rebuilt from {e['cfg']} ({dev})")

        meta = dict(
            name=e["name"], kind=e["kind"],
            backbone_type=cfg_model["backbone"]["type"],
            n_params=n_params, n_tensors=len(sd), epoch=payload["epoch"],
            size_bytes=(dst / "model.pth").stat().st_size,
            config=e["cfg"],
        )
        if e["kind"] == "multitask":
            meta["best_val_mIoU_segment"] = payload["best_metric_value"]
            meta["tasks"] = list(cfg_model["task_configs"])
        else:
            meta["learned_mask_values"] = mask_keys
        (dst / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        provenance[e["name"]] = dict(src=e["src"], src_sha256=sha256(src), src_size=src.stat().st_size,
                                     job=e["job"], train_cfg=e["train_cfg"], cfg=e["cfg"], wandb=e["wandb"],
                                     model_block_diffs=diffs)

    if args.dry_run:
        return
    sums = []
    for p in sorted(out_root.glob("*/*")):
        if p.is_file() and p.parent.name != "_local":
            sums.append(f"{sha256(p)}  {p.relative_to(out_root).as_posix()}")
    (out_root / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    prov_path = out_root / "_local" / "provenance.json"
    prov_path.parent.mkdir(exist_ok=True)
    old = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    old.update(provenance)
    prov_path.write_text(json.dumps(old, indent=2) + "\n")
    print(f"\nDone -> {out_root}  ({len(sums)} files hashed in SHA256SUMS)")


if __name__ == "__main__":
    main()
