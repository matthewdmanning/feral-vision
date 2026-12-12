#!/usr/bin/env bash
# Run replay_probe.py for one experiment axis.
#
# Usage: run_axis.sh LABEL [extra replay_probe.py args, e.g. --only PAIRS --save-full]
#
# Environment (all required except ARMPY):
#   WORK    scratch directory holding venv, venv2, venv3, armroot, armsite, data/coco
#   ARMPY   aarch64 CPython 3.13 interpreter (needed for the D_* labels)
# Outputs go to $WORK/out/LABEL; one line per run is appended to $WORK/times.log.
# Environment set-up is in docs/external_refs/2026-12-12-replay-sensitivity-results.md.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
P=$REPO/tools/replay_probe/replay_probe.py
F=$REPO/tests/fixtures
LABEL=$1
shift
cd "$WORK"
ARGS=("$F/images" data/coco --masks "$F/annotations" --out out --label "$LABEL")
ARM=(env QEMU_LD_PREFIX=armroot PYTHONPATH=armsite qemu-aarch64)

start=$(date +%s)
case $LABEL in
  A_default | A_repeat) venv/bin/python -I "$P" "${ARGS[@]}" "$@" ;;
  A_1thread) venv/bin/python -I "$P" "${ARGS[@]}" --threads 1 "$@" ;;
  A_noopt) venv/bin/python -I "$P" "${ARGS[@]}" --no-opt "$@" ;;
  A_cvsse) OPENCV_CPU_DISABLE="AVX512-SKX,AVX2,FMA3,AVX,FP16" venv/bin/python -I "$P" "${ARGS[@]}" "$@" ;;
  A_npybase) NPY_DISABLE_CPU_FEATURES="X86_V3 X86_V4 AVX512_ICL AVX512_SPR" venv/bin/python -I "$P" "${ARGS[@]}" "$@" ;;
  A_nofma) GLIBC_TUNABLES=glibc.cpu.hwcaps=-AVX2,-FMA,-AVX512F venv/bin/python -I "$P" "${ARGS[@]}" "$@" ;;
  A_simsimd) venv/bin/python -I "$P" "${ARGS[@]}" --simsimd-serial "$@" ;;
  A_cv2v5) venv2/bin/python -I "$P" "${ARGS[@]}" "$@" ;;
  A_numpy22) venv3/bin/python -I "$P" "${ARGS[@]}" "$@" ;;
  B_haswell) qemu-x86_64 -cpu Haswell venv/bin/python -I "$P" "${ARGS[@]}" --limit 16 "$@" ;;
  C_nehalem) qemu-x86_64 -cpu Nehalem venv/bin/python -I "$P" "${ARGS[@]}" --limit 16 "$@" ;;
  D_arm64) "${ARM[@]}" "$ARMPY" -P -s "$P" "${ARGS[@]}" --limit 16 "$@" ;;
  D_arm64_n1) "${ARM[@]}" -cpu neoverse-n1 "$ARMPY" -P -s "$P" "${ARGS[@]}" --limit 16 "$@" ;;
  D_arm64_v1) "${ARM[@]}" -cpu neoverse-v1 "$ARMPY" -P -s "$P" "${ARGS[@]}" --limit 16 "$@" ;;
  *) echo "unknown label: $LABEL" >&2; exit 2 ;;
esac
echo "$LABEL $* seconds=$(($(date +%s) - start))" >>times.log
