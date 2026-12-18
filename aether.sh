#!/usr/bin/env bash
# ==============================================================================
# aether 1.0.1 - interactive installer for dual nvidia v100 32gb setups
#
# usage:
#   sudo ./aether.sh
#
# after a driver or grub reboot, simply run the exact same command again:
#   sudo ./aether.sh
# ==============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VERSION="$(tr -d '[:space:]' < "${ROOT_DIR}/version" 2>/dev/null || echo "1.0.1")"
STATE_DIR="/var/lib/aether"
INSTALL_PREFIX="${AETHER_PREFIX:-/opt/aether}"
MODELS_DIR="${AETHER_MODELS_DIR:-${INSTALL_PREFIX}/models}"

RESUME=0
NON_INTERACTIVE=0
MODELS_ARG=""
ACTIVE_MODEL_ARG=""
CONTEXT_ARG="default"
HERMES_MODE="auto"
PORT_ARG="8080"
RUN_USER="${SUDO_USER:-$(logname 2>/dev/null || echo root)}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version|-v)
      echo "aether ${VERSION}"
      exit 0
      ;;
    --resume)
      RESUME=1
      shift
      ;;
    --non-interactive)
      NON_INTERACTIVE=1
      shift
      ;;
    --models)
      MODELS_ARG="$2"
      shift 2
      ;;
    --active-model)
      ACTIVE_MODEL_ARG="$2"
      shift 2
      ;;
    --context)
      CONTEXT_ARG="$2"
      shift 2
      ;;
    --hermes)
      HERMES_MODE="$2"
      shift 2
      ;;
    --port)
      PORT_ARG="$2"
      shift 2
      ;;
    --user)
      RUN_USER="$2"
      shift 2
      ;;
    -h|--help)
      cat <<EOF
aether ${VERSION} - single-script interactive installer for dual v100 32gb cards

usage:
  sudo ./aether.sh

optional automation flags:
  --non-interactive            run without prompts using defaults or flags below
  --models <id1,id2>           1 to 3 model ids from catalog/models.json
  --active-model <id>          which model to start first
  --context <default|500k|1m>  memory window preset (default: default)
  --hermes <auto|existing|fresh|skip>
  --port <port>                local server port (default: 8080)
  --version                    show aether version
EOF
      exit 0
      ;;
    *)
      echo "[error] unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

if [ "$(id -u)" -ne 0 ]; then
  echo "[error] please run aether with sudo: sudo ./aether.sh" >&2
  exit 1
fi

mkdir -p "$STATE_DIR" "$INSTALL_PREFIX" "$MODELS_DIR"

if [ -f "${STATE_DIR}/resume_stage2" ]; then
  RESUME=1
fi

BANNER_ARGS=("${VERSION}")
[ "$NON_INTERACTIVE" -eq 1 ] && BANNER_ARGS+=(--non-interactive)
if command -v python3 >/dev/null 2>&1 && [ -f "${ROOT_DIR}/internal/banner.py" ]; then
  python3 "${ROOT_DIR}/internal/banner.py" "${BANNER_ARGS[@]}"
else
  cat <<EOF
==========================================================================
  aether ${VERSION}
  turn two nvidia v100 32gb cards into a fast, long-context local ai setup
==========================================================================
EOF
fi

echo "--> [phase 1/6] scanning your cpu, ram, and v100 graphics cards..."
python3 "${ROOT_DIR}/internal/scan_hardware.py" --json-out "${STATE_DIR}/hardware_scan.json"

V100_COUNT="$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["pci"]["v100_pci_devices"]))' "${STATE_DIR}/hardware_scan.json")"
if [ "${V100_COUNT:-0}" -lt 2 ]; then
  echo "[warning] aether is built for two v100 32gb cards, and detected ${V100_COUNT} v100 card(s) on pci."
  if [ "$NON_INTERACTIVE" -eq 0 ]; then
    read -r -p "continue anyway? [y/n] (default: n): " CONT_ANS
    if [[ ! "${CONT_ANS,,}" =~ ^y ]]; then
      echo "stopping setup without making changes."
      exit 1
    fi
  elif [ "${V100_COUNT:-0}" -eq 0 ]; then
    echo "[error] no v100 cards found on pci bus." >&2
    exit 1
  fi
fi

if [ "$RESUME" -eq 0 ]; then
  if [ "$NON_INTERACTIVE" -eq 0 ]; then
    read -r -p "press enter to start installing drivers, system tweaks, and the aether engine (or ctrl+c to cancel)... " _
  fi
  echo "--> [phase 2/6] setting up drivers, cuda 12.8, pcie bridge, and 2 mb hugepages..."
  bash "${ROOT_DIR}/internal/setup_host.sh"

  if [ "$(cat "${STATE_DIR}/needs_reboot" 2>/dev/null || echo 0)" = "1" ]; then
    touch "${STATE_DIR}/resume_stage2"
    cat <<EOF

==========================================================================
  almost ready - one quick reboot needed
==========================================================================
  aether installed v100 drivers or unlocked the direct pcie bridge in grub.
  after your machine restarts, run the exact same command again to finish:

      cd "${ROOT_DIR}" && sudo ./aether.sh
==========================================================================
EOF
    if [ "$NON_INTERACTIVE" -eq 0 ]; then
      read -r -p "reboot now? [y/n] (default: y): " REB_ANS
      if [[ -z "$REB_ANS" || "${REB_ANS,,}" =~ ^y ]]; then
        reboot
      fi
    fi
    exit 0
  fi
else
  echo "--> [resume] reboot complete - picking up right where we left off..."
  rm -f "${STATE_DIR}/resume_stage2" "${STATE_DIR}/needs_reboot"
  /usr/local/sbin/aether-host-tune aether || true
  python3 "${ROOT_DIR}/internal/scan_hardware.py" --json-out "${STATE_DIR}/hardware_scan.json" --quiet
fi

echo "--> [phase 3/6] enabling automatic v100 temperature protection..."
install -m 0755 "${ROOT_DIR}/internal/thermal_guard.py" /usr/local/sbin/aether-thermal-guard
V100_UUIDS="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["nvidia_smi"].get("v100_uuids_csv",""))' "${STATE_DIR}/hardware_scan.json")"

cat >/etc/systemd/system/aether-thermal.service <<EOF
[Unit]
Description=aether ${VERSION} passive v100 temperature and hbm2 power-brake guard
After=multi-user.target nvidia-persistenced.service aether-tune.service

[Service]
Type=simple
Environment="V100_UUIDS=${V100_UUIDS}"
ExecStart=/usr/bin/python3 /usr/local/sbin/aether-thermal-guard
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now aether-thermal.service >/dev/null 2>&1 || true
echo "    [ok] aether-thermal.service is active."

echo "--> [phase 4/6] building the custom v100 engine and testing card-to-card speed..."
AETHER_PREFIX="$INSTALL_PREFIX" bash "${ROOT_DIR}/internal/build_engine.sh" "${STATE_DIR}/hardware_scan.json"

echo "--> [phase 5/6] model download and memory window setup..."
PY_ARGS=(
  --scan-json "${STATE_DIR}/hardware_scan.json"
  --models-root "$MODELS_DIR"
  --install-prefix "$INSTALL_PREFIX"
  --port "$PORT_ARG"
  --run-user "$RUN_USER"
  --context "$CONTEXT_ARG"
)
[ "$NON_INTERACTIVE" -eq 1 ] && PY_ARGS+=(--non-interactive)
[ -n "$MODELS_ARG" ] && PY_ARGS+=(--models "$MODELS_ARG")
[ -n "$ACTIVE_MODEL_ARG" ] && PY_ARGS+=(--active-model "$ACTIVE_MODEL_ARG")
python3 "${ROOT_DIR}/internal/select_and_download.py" "${PY_ARGS[@]}"

echo "--> [phase 6/6] connecting hermes and running a live test..."
H_ARGS=(
  --active-json "${STATE_DIR}/active_llm.json"
  --install-prefix "$INSTALL_PREFIX"
  --user "$RUN_USER"
  --mode "$HERMES_MODE"
)
[ "$NON_INTERACTIVE" -eq 1 ] && H_ARGS+=(--non-interactive)
python3 "${ROOT_DIR}/internal/wire_hermes.py" "${H_ARGS[@]}"

cat <<EOF

==========================================================================
  aether ${VERSION} setup complete
==========================================================================
  check status anytime : aether status
  switch memory window : sudo aether switch default
                         sudo aether switch 500k
                         sudo aether switch 1m
  test card bridge     : aether p2p
  start chatting       : hermes
==========================================================================
EOF
