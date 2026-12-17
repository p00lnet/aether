#!/usr/bin/env bash
# aether 1.0.0 - phase 2: drivers, cuda 12.8 pin, pcie p2p unlock, and host tuning
set -euo pipefail

STATE_DIR="/var/lib/aether"
mkdir -p "$STATE_DIR"

echo "--> [step 2.1] installing ubuntu build tools and python packages..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -yq
apt-get install -yq \
  build-essential dkms cmake ninja-build pkg-config ccache \
  git curl wget ca-certificates gnupg lsb-release jq \
  pciutils dmidecode numactl libssl-dev libcurl4-openssl-dev \
  python3 python3-venv python3-pip python3-dev

install_kernel_headers() {
  local installed_any=0
  local kver
  for kver in "$(uname -r)" $(for v in /boot/vmlinuz-*; do [ -e "$v" ] && echo "${v#/boot/vmlinuz-}"; done); do
    [ -n "$kver" ] || continue
    if [ -d "/lib/modules/${kver}/build" ]; then
      installed_any=1
      continue
    fi
    if apt-cache show "linux-headers-${kver}" >/dev/null 2>&1; then
      apt-get install -yq "linux-headers-${kver}" && installed_any=1 || true
    fi
  done
  if [ "$installed_any" -eq 0 ]; then
    apt-get install -yq linux-headers-generic || true
  fi
}

UBU_VER="$(. /etc/os-release && echo "${VERSION_ID//./}")"
case "$UBU_VER" in
  2204|2404) CUDA_DIST="ubuntu${UBU_VER}" ;;
  *)         CUDA_DIST="ubuntu2404" ;;
esac

ensure_nvidia_cuda_repo() {
  # block cuda 13+, all driver/userland 590+/600+ versions, and open kernel modules (unsupported on volta sm_70)
  cat >/etc/apt/preferences.d/99-aether-volta-pin <<'EOF'
Package: cuda-toolkit-13* cuda-toolkit-14* cuda-13* cuda-14* cuda-runtime-13* cuda-runtime-14* cuda-compat-13* cuda-compat-14*
Pin: release *
Pin-Priority: -1

Package: cuda cuda-toolkit cuda-runtime
Pin: version 13*
Pin-Priority: -1

Package: cuda cuda-toolkit cuda-runtime
Pin: version 14*
Pin-Priority: -1

Package: nvidia-open* nvidia-driver-*-open* nvidia-dkms-*-open* nvidia-kernel-open-* nvidia-headless-*-open* linux-modules-nvidia-*-open*
Pin: release *
Pin-Priority: -1

Package: nvidia-* libnvidia-* libxnvctrl* xserver-xorg-video-nvidia* cuda-drivers*
Pin: version 59[0-9]*
Pin-Priority: -1

Package: nvidia-* libnvidia-* libxnvctrl* xserver-xorg-video-nvidia* cuda-drivers*
Pin: version [6-9][0-9][0-9]*
Pin-Priority: -1
EOF

  if [ ! -f /etc/apt/sources.list.d/cuda-${CUDA_DIST}-x86_64.list ] && ! ls /etc/apt/sources.list.d/*cuda* >/dev/null 2>&1; then
    echo "--> [step 2.2] adding official nvidia cuda repository for ${CUDA_DIST}..."
    local kr="/tmp/cuda-keyring.deb"
    curl -fsSL "https://developer.download.nvidia.com/compute/cuda/repos/${CUDA_DIST}/x86_64/cuda-keyring_1.1-1_all.deb" -o "$kr"
    dpkg -i "$kr"
    rm -f "$kr"
    apt-get update -yq
  fi
}

install_volta_driver() {
  install_kernel_headers

  cat >/etc/modprobe.d/blacklist-aether-nouveau.conf <<'EOF'
blacklist nouveau
options nouveau modeset=0
EOF

  local installed_drv=""
  local cand
  for cand in \
    "nvidia-driver-570 nvidia-dkms-570" \
    "cuda-drivers-570" \
    "nvidia-driver-580 nvidia-dkms-580" \
    "cuda-drivers-580" \
    "nvidia-driver-570-server" \
    "nvidia-driver-580-server"; do
    # shellcheck disable=SC2086
    if apt-get install -s -yq $cand >/dev/null 2>&1; then
      echo "    selecting conflict-free proprietary v100 driver package set: ${cand}"
      # shellcheck disable=SC2086
      if apt-get install -yq $cand; then
        installed_drv="$cand"
        break
      fi
    fi
  done

  if [ -z "$installed_drv" ]; then
    echo "    [error] could not resolve a conflict-free nvidia 570/580 proprietary driver set via apt." >&2
    exit 1
  fi

  # *-server packages bundle and conflict with standalone nvidia-persistenced;
  # install standalone nvidia-persistenced only when not already provided.
  if ! command -v nvidia-persistenced >/dev/null 2>&1; then
    if apt-get install -s -yq nvidia-persistenced >/dev/null 2>&1; then
      apt-get install -yq nvidia-persistenced || true
    fi
  fi

  if command -v dkms >/dev/null 2>&1; then
    local kdir
    for kdir in /lib/modules/*; do
      [ -d "${kdir}/build" ] || continue
      dkms autoinstall -k "$(basename "$kdir")" >/dev/null 2>&1 || true
    done
  fi

  systemctl enable nvidia-persistenced.service >/dev/null 2>&1 || true
  update-initramfs -u >/dev/null 2>&1 || true
}

NEEDS_REBOOT=0

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  CUR_DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | tr -d ' ')"
  CUR_MAJ="${CUR_DRV%%.*}"
  echo "    [ok] active nvidia driver found: ${CUR_DRV}"
  if [ "${CUR_MAJ:-0}" -ge 590 ]; then
    echo "    [error] driver ${CUR_DRV} (>=590) drops v100 support. please use driver 570 or 580." >&2
    exit 1
  fi
  ensure_nvidia_cuda_repo
else
  echo "--> [step 2.2] installing v100-compatible proprietary nvidia driver (570/580)..."
  ensure_nvidia_cuda_repo
  install_volta_driver
  NEEDS_REBOOT=1
fi

if [ -x /usr/local/cuda-12.8/bin/nvcc ]; then
  echo "    [ok] cuda 12.8 compiler found at /usr/local/cuda-12.8/bin/nvcc"
else
  echo "--> [step 2.3] installing cuda toolkit 12.8 (pinned for v100 volta support)..."
  ensure_nvidia_cuda_repo
  apt-get install -yq cuda-toolkit-12-8
fi

cat >/etc/profile.d/aether-cuda128.sh <<'EOF'
export CUDA_HOME="/usr/local/cuda-12.8"
export PATH="/usr/local/cuda-12.8/bin:/opt/aether/bin:${PATH}"
export LD_LIBRARY_PATH="/opt/aether/bin:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}"
EOF

echo "--> [step 2.4] checking grub kernel flags for direct dual-v100 pcie p2p..."
CMDLINE="$(cat /proc/cmdline)"
if [[ "$CMDLINE" != *"intel_iommu=off"* ]] || [[ "$CMDLINE" != *"amd_iommu=off"* ]]; then
  if [ -f /etc/default/grub ]; then
    [ ! -f /etc/default/grub.bak_aether ] && cp -a /etc/default/grub /etc/default/grub.bak_aether
    python3 - <<'PYEOF'
from pathlib import Path
import re
p = Path("/etc/default/grub")
txt = p.read_text(encoding="utf-8")
m = re.search(r'^GRUB_CMDLINE_LINUX_DEFAULT="([^"]*)"', txt, re.M)
if m:
    tokens = m.group(1).strip().split()
    for flag in ("intel_iommu=off", "amd_iommu=off"):
        if flag not in tokens:
            tokens.append(flag)
    txt = txt[:m.start()] + f'GRUB_CMDLINE_LINUX_DEFAULT="{" ".join(tokens)}"' + txt[m.end():]
else:
    txt += '\nGRUB_CMDLINE_LINUX_DEFAULT="intel_iommu=off amd_iommu=off"\n'
p.write_text(txt, encoding="utf-8")
print("    updated /etc/default/grub with: intel_iommu=off amd_iommu=off")
PYEOF
    update-grub
    NEEDS_REBOOT=1
  fi
else
  echo "    [ok] direct pcie p2p bridge already unlocked in kernel cmdline"
fi

echo "--> [step 2.5] installing aether-tune.service (max v100 clocks, 250w cap, 2 mb hugepages)..."
cat >/etc/sysctl.d/99-aether.conf <<'EOF'
vm.swappiness = 10
vm.max_map_count = 1048576
EOF
sysctl --system >/dev/null 2>&1 || true

cat >/usr/local/sbin/aether-host-tune <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
MODE="${1:-aether}"

if [ "$MODE" = "aether" ]; then
  GOV="performance"
  THP="always"
else
  GOV="powersave"
  THP="madvise"
fi

for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "$g" ] && echo "$GOV" > "$g" || true
done
[ -w /sys/kernel/mm/transparent_hugepage/enabled ] && echo "$THP" > /sys/kernel/mm/transparent_hugepage/enabled || true
[ -w /sys/kernel/mm/transparent_hugepage/defrag ] && echo "madvise" > /sys/kernel/mm/transparent_hugepage/defrag || true

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
  systemctl start nvidia-persistenced >/dev/null 2>&1 || true
  nvidia-smi -pm 1 >/dev/null 2>&1 || true
  while IFS=',' read -r uuid name max_mem max_sm max_pl; do
    uuid="$(echo "$uuid" | xargs)"
    name="$(echo "$name" | xargs)"
    max_mem="$(echo "$max_mem" | xargs | cut -d'.' -f1)"
    max_sm="$(echo "$max_sm" | xargs | cut -d'.' -f1)"
    max_pl="$(echo "$max_pl" | xargs | cut -d'.' -f1)"
    if [[ "${name^^}" == *"V100"* ]]; then
      if [ "$MODE" = "aether" ]; then
        [[ "$max_pl" =~ ^[0-9]+$ ]] && nvidia-smi -i "$uuid" -pl "$max_pl" >/dev/null 2>&1 || true
        if [[ "$max_mem" =~ ^[0-9]+$ ]] && [[ "$max_sm" =~ ^[0-9]+$ ]]; then
          nvidia-smi -i "$uuid" -ac "${max_mem},${max_sm}" >/dev/null 2>&1 || true
        fi
      else
        nvidia-smi -i "$uuid" -rac >/dev/null 2>&1 || true
      fi
    fi
  done < <(nvidia-smi --query-gpu=uuid,name,clocks.max.memory,clocks.max.sm,power.max_limit --format=csv,noheader,nounits)
fi
EOF
chmod +x /usr/local/sbin/aether-host-tune

cat >/etc/systemd/system/aether-tune.service <<'EOF'
[Unit]
Description=aether 1.0.0 host and v100 gpu clock/hugepage optimizer
After=multi-user.target nvidia-persistenced.service
Wants=nvidia-persistenced.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/aether-host-tune aether
ExecStop=/usr/local/sbin/aether-host-tune default

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable aether-tune.service >/dev/null 2>&1 || true
if [ "$NEEDS_REBOOT" -eq 0 ]; then
  /usr/local/sbin/aether-host-tune aether
fi

echo "$NEEDS_REBOOT" > "${STATE_DIR}/needs_reboot"
exit 0
