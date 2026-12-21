#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <case_name> [build_dir] [--threads N|auto] [--ctl file.ctl]" >&2
  echo "Cases: m1_commemi2d1, m2_threeblock, m3_dipping, m4_continuous, m5_topography, coprod2" >&2
  exit 1
fi

CASE_NAME="$1"
shift
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build"
FREQ_THREADS="${PSMT2D_FREQ_THREADS:-1}"
CTL_FILE="run.ctl"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --threads|-j)
      FREQ_THREADS="$2"
      shift 2
      ;;
    --threads=*)
      FREQ_THREADS="${1#*=}"
      shift
      ;;
    --ctl)
      CTL_FILE="$2"
      shift 2
      ;;
    --ctl=*)
      CTL_FILE="${1#*=}"
      shift
      ;;
    *)
      BUILD_DIR="$1"
      shift
      ;;
  esac
done

# Canonicalize BUILD_DIR to an absolute path before changing directories
if [[ ! -d "${BUILD_DIR}" ]]; then
  echo "Build directory not found: ${BUILD_DIR}" >&2
  exit 1
fi
BUILD_DIR="$(cd "${BUILD_DIR}" && pwd)"

CASE_DIR="${SCRIPT_DIR}/${CASE_NAME}"
if [[ ! -f "${CASE_DIR}/${CTL_FILE}" ]]; then
  echo "Control file not found: ${CASE_DIR}/${CTL_FILE}" >&2
  exit 1
fi

INV2D_BIN="${BUILD_DIR}/inv2d/inv2d"
OS_NAME="$(uname -s)"
if [[ "${OS_NAME}" == "Darwin" ]]; then
  EXT_PREF="dylib"; EXT_ALT="so"
else
  EXT_PREF="so"; EXT_ALT="dylib"
fi
if [[ -f "${BUILD_DIR}/psmt2d_fwd/libpsmt2d_fwd.${EXT_PREF}" ]]; then
  FWD_LIB="${BUILD_DIR}/psmt2d_fwd/libpsmt2d_fwd.${EXT_PREF}"
elif [[ -f "${BUILD_DIR}/psmt2d_fwd/libpsmt2d_fwd.${EXT_ALT}" ]]; then
  FWD_LIB="${BUILD_DIR}/psmt2d_fwd/libpsmt2d_fwd.${EXT_ALT}"
else
  echo "libpsmt2d_fwd not found in ${BUILD_DIR}/psmt2d_fwd" >&2
  exit 1
fi

if [[ ! -x "${INV2D_BIN}" ]]; then
  echo "inv2d binary not found at ${INV2D_BIN}" >&2
  exit 1
fi

# Parse target output directory from the selected control file (default: out)
OUT_SUBDIR="$(awk '$1=="output"{print $2; exit}' "${CASE_DIR}/${CTL_FILE}")"
if [[ -z "${OUT_SUBDIR}" ]]; then
  OUT_SUBDIR="out"
fi

cd "${CASE_DIR}"
if [[ "${OUT_SUBDIR}" != "/" && "${OUT_SUBDIR}" != "." && "${OUT_SUBDIR}" != ".." ]]; then
  rm -rf "${OUT_SUBDIR}"
fi

export INV2D_MT2D_LIB="${FWD_LIB}"
export KMP_USE_SHM=0
export MKL_THREADING_LAYER=SEQUENTIAL
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PSMT2D_FREQ_THREADS="${FREQ_THREADS}"
export PSMT2D_AMR_AUTO_L0="${PSMT2D_AMR_AUTO_L0:-1}"

exec "${INV2D_BIN}" "${CTL_FILE}"
