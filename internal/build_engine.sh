#!/usr/bin/env bash
# aether 1.0.0 - phase 4: build custom sm_70 volta engine and test pcie p2p
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCAN_JSON="${1:-/var/lib/aether/hardware_scan.json}"
INSTALL_PREFIX="${AETHER_PREFIX:-/opt/aether}"
SRC_DIR="${INSTALL_PREFIX}/src/llama.cpp-aether"
BUILD_DIR="${INSTALL_PREFIX}/build"
BIN_DIR="${INSTALL_PREFIX}/bin"

export CUDA_HOME="/usr/local/cuda-12.8"
export PATH="${CUDA_HOME}/bin:${PATH}"

mkdir -p "${INSTALL_PREFIX}/src" "${BUILD_DIR}" "${BIN_DIR}"

V100_UUIDS="$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["nvidia_smi"].get("v100_uuids_csv",""))' "$SCAN_JSON")"
if [ -z "$V100_UUIDS" ]; then
  echo "[error] no active v100 cards visible in nvidia-smi. please reboot if you just installed drivers." >&2
  exit 1
fi

echo "--> [step 4.1] testing direct pcie p2p speed between your two v100 cards..."
nvcc -O3 -arch=sm_70 -Wno-deprecated-gpu-targets "${ROOT_DIR}/patches/p2p_probe.cu" -o "${BIN_DIR}/aether-p2p-probe"
P2P_JSON="$(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$V100_UUIDS" "${BIN_DIR}/aether-p2p-probe")"
echo "    p2p result: ${P2P_JSON}"
echo "$P2P_JSON" > /var/lib/aether/p2p_probe.json

LLAMA_REPO="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}"
LLAMA_COMMIT="${LLAMA_CPP_COMMIT:-5e2a182}"

echo "--> [step 4.2] downloading llama.cpp source into ${SRC_DIR}..."
if [ ! -d "${SRC_DIR}/.git" ]; then
  git clone "${LLAMA_REPO}" "${SRC_DIR}"
fi

git -C "${SRC_DIR}" reset --hard
git -C "${SRC_DIR}" clean -fd
if git -C "${SRC_DIR}" cat-file -e "${LLAMA_COMMIT}^{commit}" 2>/dev/null; then
  git -C "${SRC_DIR}" checkout "${LLAMA_COMMIT}"
else
  git -C "${SRC_DIR}" fetch origin "${LLAMA_COMMIT}" && git -C "${SRC_DIR}" checkout "${LLAMA_COMMIT}" || true
fi

echo "--> [step 4.3] applying aether volta sm_70 flashattention and hugepage patches..."
if git -C "${SRC_DIR}" apply --check "${ROOT_DIR}/patches/aether_volta_sm70.patch" 2>/dev/null; then
  git -C "${SRC_DIR}" apply "${ROOT_DIR}/patches/aether_volta_sm70.patch"
  echo "    [ok] applied aether_volta_sm70.patch cleanly."
else
  python3 "${ROOT_DIR}/patches/apply_patches.py" "${SRC_DIR}"
fi

echo "--> [step 4.4] compiling native sm_70 engine with split-precision kv support..."
CCACHE_ARGS=()
command -v ccache >/dev/null 2>&1 && CCACHE_ARGS=(-DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache)

cmake -G Ninja -S "${SRC_DIR}" -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES="70" \
  -DCMAKE_CUDA_COMPILER="${CUDA_HOME}/bin/nvcc" \
  -DGGML_NATIVE=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_FA_QUANTS="f16-f16,bf16-bf16,q8_0-q8_0,q8_0-q5_0,q8_0-q4_1,q8_0-q4_0,q5_0-q5_0,q5_0-q4_0,q4_1-q4_1,q4_0-q4_0,f8_e4m3-f8_e4m3" \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_CUDA_COMPRESSION_MODE=speed \
  "${CCACHE_ARGS[@]}"

ninja -C "${BUILD_DIR}" -j "$(nproc)" llama-server llama-cli llama-bench llama-perplexity
cp -af "${BUILD_DIR}"/bin/* "${BIN_DIR}/"
echo "    [ok] aether engine installed in ${BIN_DIR}"
