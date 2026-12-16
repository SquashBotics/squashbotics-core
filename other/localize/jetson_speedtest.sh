#!/bin/bash
# Speed test of the live pipeline (courtloc live) on the Jetson: is it real time?
#
#   ./jetson_speedtest.sh DETECTOR.pt TAKE_DIR CONFIG START_S [SECONDS]
#   e.g. ./jetson_speedtest.sh ~/detector_soup5_t2.pt ~/data/2026-10-16_18-01-20 2026-10-16 120 60   (robot moving)
#        ./jetson_speedtest.sh ~/detector_soup5_t2.pt ~/data/2026-11-06_13-43-16 2026-11-06 354 60   (robot parked)
#
# Runs the same stretch three ways and prints each one's ms per frame:
#   1. torch on the GPU (the .pt as it is)
#   2. the .onnx with onnxruntime (TensorRT fp16 when this onnxruntime has it; its first run
#      builds the engine, a few minutes, so that run is a warm-up and not reported)
#   3. 2 again with the player check (YOLO) off, to see what it costs
# The number that decides real time is ms_per_frame_all: the ball loop and the localizer run side
# by side, the slower sets the pace. The cameras give ~114 fps, so it must be under ~8.8 ms
# (8 ms for 125 fps). ms_per_frame breaks it down per stage.
#
# Needs: this branch checked out; python with torch (CUDA), opencv, numpy; pip install numba onnx
# and an onnxruntime with the TensorRT provider (onnxruntime-gpu for JetPack; a plain
# `pip install onnxruntime` on the Jetson is CPU only: the script says so and still runs 1).
# Set PY to your python if it isn't python3. Pick a START_S early in the take: the videos are
# decoded from their beginning to reach it (that time isn't in the numbers, only in the wait).
set -e
PT=$(realpath "$1"); TAKE=$(realpath "$2"); CFG=$3; S0=$4; LEN=${5:-60}
PY=${PY:-python3}
HERE=$(cd "$(dirname "$0")" && pwd); OUT=${OUT:-$HERE/speedtest_out}; mkdir -p "$OUT"
cd "$HERE"
export PYTHONPATH=$HERE/../../tracking:$PYTHONPATH
export PYTORCH_NVML_BASED_CUDA_CHECK=0 PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync

echo "== setup"
$PY - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
try:
    import numba; print("numba", numba.__version__, "(compiled localizer: on)")
except ImportError:
    print("numba MISSING: the localizer runs its slower numpy path (pip install numba)")
try:
    import onnxruntime as o; p = o.get_available_providers(); print("onnxruntime", o.__version__, p)
    if "TensorrtExecutionProvider" not in p:
        print("  no TensorRT provider: the .onnx runs will use", "CUDA" if "CUDAExecutionProvider" in p else "the CPU")
except ImportError:
    print("onnxruntime MISSING: only the torch run will work")
EOF

ONNX=${PT%.pt}.onnx
if [ ! -f "$ONNX" ]; then
  echo "== exporting $ONNX"
  (cd "$HERE/../../tracking" && $PY -m balltrack.net.export "$PT" "$ONNX")
fi

read A B < <($PY -c "
import sys, numpy as np; sys.path.insert(0, '.')
from courtloc.take import Take
t = Take('$TAKE'); tt = np.array([t.pair_time(p) for p in range(len(t.pairs))])
print(int(np.searchsorted(tt, $S0)), int(np.searchsorted(tt, $S0 + $LEN)))")
C="--rig config/$CFG/rig.json --court config/$CFG/court.json"

run() {   # name detector [extra args]
  local name=$1 det=$2; shift 2
  echo "== $name: pairs $A-$B ($LEN s from $S0 s)"
  $PY -m courtloc live "$TAKE" --start $A --stop $B --detector "$det" $C --out "$OUT/$name" "$@" > "$OUT/$name.log" 2>&1 \
    || { echo "  FAILED, see $OUT/$name.log"; tail -n 5 "$OUT/$name.log"; return; }
  $PY - "$OUT/$name/live.json" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
ok = "REAL TIME" if d["ms_per_frame_all"] <= 8.8 else "too slow"
print(f"  ms_per_frame_all {d['ms_per_frame_all']}  ({ok}; ball loop {d['ms_per_frame_ball']}, localizer {d['ms_per_frame']['pose']})")
print("  per stage:", d["ms_per_frame"], "| localizer in parallel:", d["localizer_in_parallel"], "| ball seen", d["ball_seen"], "/", d["frames"])
EOF
}

run torch_gpu "$PT"
if $PY -c "import onnxruntime" 2>/dev/null; then
  B0=$B; B=$((A + 600)); echo "== warm-up (builds the TensorRT engine the first time; not reported)"
  $PY -m courtloc live "$TAKE" --start $A --stop $B --detector "$ONNX" $C --out "$OUT/warmup" > "$OUT/warmup.log" 2>&1 || true
  B=$B0
  run onnx "$ONNX"
  run onnx_no_players "$ONNX" --no-players
fi
echo "== done: send ms_per_frame_all of each run (and $OUT/*/live.json if you can)"
