"""
Which Volt features to probe: DALES GridProbe (standard protocol: 400 epochs, 12 lr, CE + Lovasz, no
input normalization), four feature sets x 12 lr = 48 probes sharing one frozen-backbone forward.

Backbone output (1280 ch, ordered so that every feature set is a contiguous slice = a view):
    [ dec 0:128 | block-12 token 128:512 | block-8 token 512:896 | block-4 token 896:1280 ]
Feature sets:
    dec128   decoder output alone (128, one vector per 0.3 m voxel)
    tok384   last-block token alone (384, one vector per 1.5 m patch)
    dt512    dec + last-block token (512)
    all1280  dec + tokens of blocks 12, 8, 4 (1280; three depths, all at the 1.5 m patch resolution)

Grid phase only (DALES has no validation split: validation runs on the test split, as in the
standard DALES configs). The winner over all 48 probes is selected as usual.
"""

_base_ = ["./volt-s-v1m0-dales-lin-grid-dec-blk12.py"]

probe_features = ("dec", 12, 8, 4)
backbone_out_channels = 1280
grid_probe_backward = "per_probe"  # 48 probe graphs at batch 24 would not fit at once

_feature_sets = {
    "dec128": (0, 128),
    "tok384": (128, 512),
    "dt512": (0, 512),
    "all1280": (0, 1280),
}
_lrs = {
    "1e-4": 1e-4,
    "2e-4": 2e-4,
    "5e-4": 5e-4,
    "1e-3": 1e-3,
    "2e-3": 2e-3,
    "5e-3": 5e-3,
    "1e-2": 1e-2,
    "2e-2": 2e-2,
    "5e-2": 5e-2,
    "1e-1": 1e-1,
    "2e-1": 2e-1,
    "5e-1": 5e-1,
}
_criteria = [
    dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=8),
    dict(type="LovaszLoss", mode="multiclass", loss_weight=1.0, ignore_index=8),
]
_featset_probes = {
    f"{fs}_lr{lr_name}": dict(
        criteria=_criteria,
        channels=channels,
        input_norm=None,
        feat_norm=None,
        dropout=0.0,
        optimizer=dict(type="AdamW", lr=lr, weight_decay=0.0),
        scheduler=dict(
            type="OneCycleLR",
            max_lr=lr,
            pct_start=0.05,
            anneal_strategy="cos",
            div_factor=10.0,
            final_div_factor=1000.0,
        ),
        grad_clip=3.0,
    )
    for fs, channels in _feature_sets.items()
    for lr_name, lr in _lrs.items()
}
del _feature_sets, _lrs, _criteria

# _delete_: replace (not merge with) the 12 probes / task configs of the base config.
probes = dict(_delete_=True, **_featset_probes)

model = dict(
    probes=dict(_delete_=True, **_featset_probes),
    backbone_out_channels=backbone_out_channels,
    backbone=dict(probe_features=probe_features),
)

data = dict(
    task_configs=dict(
        _delete_=True,
        **{
            name: dict(
                task_type="semantic",
                num_classes=8,
                ignore_index=8,
                names=[
                    "Ground", "Vegetation", "Cars", "Trucks", "Power lines", "Fences", "Poles",
                    "Buildings", "Unknown",
                ],
            )
            for name in _featset_probes
        },
    ),
)

wandb_run_name = (
    "Volt-S pool3-k5-tfix ep190 GridProbe DALES feature sets "
    "(dec128/tok384/dt512/all1280 x 12 lr, no norm), 48 probes, epoch=400"
)
