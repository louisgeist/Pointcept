#!/usr/bin/env bash
# Night of 2026-12-01: once the EZ-SP probe queue on hecate GPU1 is over (grid AND its 10 seeds,
# scripts/probe_w117_hecate.sh in superpixel_transformer_dev) and GPU1 is empty, run the Volt-S
# downstream probes with the dt512 feature set (dec 128 + block-12 token 384 = configs *-dec-blk12)
# on OpenGF (test T1), ECLAIR, H3D, PureForest. The DALES feature-set study keeps running on GPU0.
#
#   tmux new-session -d -s volt-probe-gpu1 "bash scripts/volt/launch_after_ezsp_gpu1.sh"
set -u
cd "$(dirname "$0")/../.."
LOG=exp/volt_probe/launch_after_ezsp_gpu1.log
stamp() { date "+%F %T"; }

echo "$(stamp) waiting for the EZ-SP queue on GPU1 to end" >> "$LOG"
while pgrep -f "^bash scripts/probe_w117_hecate.sh 1" >/dev/null || pgrep -f "^\S*python\S* src/train.py experiment=probe/w117" >/dev/null; do
    sleep 300
done
echo "$(stamp) EZ-SP queue gone" >> "$LOG"
# GPU1 must be (nearly) empty: someone else may have taken it in the meantime.
until [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')" -lt 2000 ]; do
    echo "$(stamp) GPU1 busy, waiting" >> "$LOG"; sleep 600
done

# DALES feature-set study, best test mIoU over the 12 lr per set at the last validated block (for the record).
python3 - >> "$LOG" 2>&1 <<'EOF'
import csv, collections
r = list(csv.DictReader(open("exp/volt_probe/tfix-ep190-dales-featsets/grid_probe_miou_history.csv")))
ep = max(int(x["epoch"]) for x in r)
best = collections.defaultdict(lambda: (0.0, ""))
for x in r:
    if int(x["epoch"]) != ep:
        continue
    fs, lr = x["probe_name"].split("_lr")
    best[fs] = max(best[fs], (float(x["mIoU"]), lr))
print(f"DALES feature sets at val block {ep}:", {k: (round(v[0] * 100, 1), v[1]) for k, v in best.items()})
EOF

echo "$(stamp) start probe_hecate.sh dt512 (dec-blk12) on GPU1: opengf eclair h3d pureforest" >> "$LOG"
GPU=1 VARIANT=dec-blk12 TAG=tfix-ep190 EXTRA="num_worker=8" \
    bash scripts/volt/probe_hecate.sh opengf eclair h3d pureforest
echo "$(stamp) probe_hecate.sh exit $?" >> "$LOG"
