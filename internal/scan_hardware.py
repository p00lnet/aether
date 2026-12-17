#!/usr/bin/env python3
"""
aether 1.0.0 - phase 1: system hardware and pcie topology scanner
"""
from __future__ import annotations
import argparse
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

V100_PCI_IDS = {
    "10de:1db4": "nvidia tesla v100 pcie 16gb",
    "10de:1db5": "nvidia tesla v100 sxm2 16gb",
    "10de:1db6": "nvidia tesla v100 pcie 32gb",
    "10de:1db7": "nvidia tesla v100 fhhl 16gb",
    "10de:1db8": "nvidia tesla v100 sxm2 32gb",
    "10de:1df6": "nvidia tesla v100s pcie 32gb",
}


def run_cmd(cmd: list[str], timeout: int = 10) -> tuple[int, str]:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return res.returncode, (res.stdout or "") + (res.stderr or "")
    except Exception as exc:
        return 1, str(exc)


def scan_pci_gpus() -> dict:
    rc, out = run_cmd(["lspci", "-Dnn"])
    v100_pci, other_nvidia, other_display = [], [], []
    if rc == 0:
        for line in out.splitlines():
            if not any(k in line for k in ("3D controller", "VGA compatible controller", "Display controller")):
                continue
            bdf = line.split()[0]
            ids = re.findall(r"\[([0-9a-fA-F]{4}:[0-9a-fA-F]{4})\]", line)
            pci_id = ids[0].lower() if ids else ""
            lnk_cap, lnk_sta, subsys = "", "", ""
            rc_v, v_out = run_cmd(["lspci", "-vv", "-s", bdf])
            if rc_v == 0:
                m_sub = re.search(r"Subsystem:\s*(.+)", v_out)
                if m_sub:
                    subsys = m_sub.group(1).strip()
                m_cap = re.search(r"LnkCap:.*?Speed\s+([^,]+),\s*Width\s+(x\d+)", v_out)
                if m_cap:
                    lnk_cap = f"{m_cap.group(1).strip()} {m_cap.group(2).strip()}"
                m_sta = re.search(r"LnkSta:.*?Speed\s+([^,]+).*?Width\s+(x\d+)", v_out)
                if m_sta:
                    lnk_sta = f"{m_sta.group(1).strip()} {m_sta.group(2).strip()}"

            entry = {
                "bdf": bdf,
                "pci_id": pci_id,
                "desc": line.strip().lower(),
                "subsystem": subsys.lower(),
                "is_hpe": any(t in subsys.upper() for t in ("HEWLETT", "HPE", "1590:")),
                "lnk_cap": lnk_cap.lower(),
                "lnk_sta": lnk_sta.lower(),
            }
            if pci_id in V100_PCI_IDS:
                entry["model_family"] = V100_PCI_IDS[pci_id]
                v100_pci.append(entry)
            elif pci_id.startswith("10de:"):
                other_nvidia.append(entry)
            else:
                other_display.append(entry)
    return {
        "v100_pci_devices": v100_pci,
        "auxiliary_nvidia_devices": other_nvidia,
        "other_display_devices": other_display,
    }


def scan_nvidia_smi() -> dict:
    if not shutil.which("nvidia-smi"):
        return {"driver_active": False, "driver_version": None, "v100_gpus": [], "aux_gpus": []}

    rc, out = run_cmd(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,uuid,name,memory.total,vbios_version,driver_version,"
            "clocks.max.memory,clocks.max.sm,power.max_limit,power.default_limit,ecc.mode.current",
            "--format=csv,noheader,nounits",
        ]
    )
    if rc != 0:
        return {"driver_active": False, "driver_version": None, "v100_gpus": [], "aux_gpus": []}

    v100s, aux = [], []
    drv_ver = None
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 12:
            continue
        idx, bus_id, uuid, name, mem_mib, vbios, drv, max_mem_clk, max_sm_clk, p_max, p_def, ecc = parts[:12]
        drv_ver = drv

        def _num(s: str, default: float = 0.0) -> float:
            try:
                return float(s)
            except ValueError:
                return default

        mem_val = _num(mem_mib)
        mem_clk = int(_num(max_mem_clk, 877))
        sm_clk = int(_num(max_sm_clk, 1380))
        info = {
            "index": int(_num(idx)),
            "bus_id": bus_id.lower(),
            "uuid": uuid,
            "name": name.lower(),
            "memory_mib": mem_val,
            "vbios": vbios.lower(),
            "max_mem_clock_mhz": mem_clk,
            "max_sm_clock_mhz": sm_clk,
            "is_v100s": mem_clk >= 1050 or "V100S" in name.upper(),
            "hbm2_bandwidth_gbs": 1134 if (mem_clk >= 1050 or "V100S" in name.upper()) else 900,
            "max_power_w": _num(p_max, 250.0),
            "default_power_w": _num(p_def, 250.0),
            "ecc_mode": ecc.lower(),
        }
        if "V100" in name.upper():
            v100s.append(info)
        else:
            aux.append(info)

    return {
        "driver_active": True,
        "driver_version": drv_ver,
        "v100_gpus": v100s,
        "v100_uuids_csv": ",".join(g["uuid"] for g in v100s),
        "aux_gpus": aux,
    }


def scan_cpu_and_ram() -> dict:
    cpu_model = "unknown cpu"
    flags: set[str] = set()
    logical_cpus = os.cpu_count() or 1
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("model name") and cpu_model == "unknown cpu":
                cpu_model = line.split(":", 1)[1].strip().lower()
            elif line.startswith("flags") and not flags:
                flags = set(line.split(":", 1)[1].strip().split())
    except OSError:
        pass

    seen_cores: set[tuple[str, str]] = set()
    phys_cpu_ids: list[int] = []
    for cdir in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*"), key=lambda p: int(p.name[3:])):
        cid = int(cdir.name[3:])
        topo = cdir / "topology"
        pkg_f, core_f = topo / "physical_package_id", topo / "core_id"
        if pkg_f.exists() and core_f.exists():
            key = (pkg_f.read_text().strip(), core_f.read_text().strip())
            if key not in seen_cores:
                seen_cores.add(key)
                phys_cpu_ids.append(cid)
    if not phys_cpu_ids:
        phys_cpu_ids = list(range(max(1, logical_cpus // 2)))

    if phys_cpu_ids == list(range(phys_cpu_ids[0], phys_cpu_ids[-1] + 1)):
        taskset_spec = f"{phys_cpu_ids[0]}-{phys_cpu_ids[-1]}"
    else:
        taskset_spec = ",".join(str(c) for c in phys_cpu_ids)

    mem_kib = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                mem_kib = int(line.split()[1])
                break
    except OSError:
        pass
    mem_gib = round(mem_kib / (1024.0 * 1024.0), 1)
    if mem_gib >= 175.0:
        ram_tier = "256gb"
    elif mem_gib >= 110.0:
        ram_tier = "128gb"
    else:
        ram_tier = "64gb"

    dimms_populated = 0
    dimm_speeds: set[str] = set()
    dimm_types: set[str] = set()
    if os.geteuid() == 0 and shutil.which("dmidecode"):
        rc, dout = run_cmd(["dmidecode", "-t", "memory"])
        if rc == 0:
            for block in dout.split("Memory Device"):
                if re.search(r"^\s*Size:\s*(\d+\s*[GM]B)", block, re.M):
                    dimms_populated += 1
                    m_sp = re.search(r"^\s*Configured Memory Speed:\s*(.+)", block, re.M)
                    if m_sp and "Unknown" not in m_sp.group(1):
                        dimm_speeds.add(m_sp.group(1).strip().lower())
                    m_ty = re.search(r"^\s*Type:\s*(DDR\d+)", block, re.M)
                    if m_ty:
                        dimm_types.add(m_ty.group(1).strip().lower())

    numa_nodes = len(list(Path("/sys/devices/system/node").glob("node[0-9]*"))) if Path("/sys/devices/system/node").exists() else 1

    return {
        "cpu_model": cpu_model,
        "logical_threads": logical_cpus,
        "physical_cores": len(phys_cpu_ids),
        "physical_core_ids": phys_cpu_ids,
        "taskset_spec": taskset_spec,
        "numa_nodes": max(1, numa_nodes),
        "has_avx2": "avx2" in flags,
        "has_avx512": any(f.startswith("avx512") for f in flags),
        "ram_total_gib": mem_gib,
        "ram_tier": ram_tier,
        "dimms_populated": dimms_populated,
        "dimm_types": sorted(dimm_types),
        "dimm_speeds": sorted(dimm_speeds),
    }


def scan_platform_and_kernel() -> dict:
    cmdline = Path("/proc/cmdline").read_text().strip() if Path("/proc/cmdline").exists() else ""
    iommu_disabled = ("intel_iommu=off" in cmdline) or ("amd_iommu=off" in cmdline)
    iommu_groups = list(Path("/sys/kernel/iommu_groups").glob("*")) if Path("/sys/kernel/iommu_groups").exists() else []
    iommu_active = len(iommu_groups) > 0 and not iommu_disabled

    os_pretty = "ubuntu linux"
    if Path("/etc/os-release").exists():
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                os_pretty = line.split("=", 1)[1].strip().strip('"').lower()

    st = os.statvfs("/opt") if Path("/opt").exists() else os.statvfs("/")
    free_opt_gib = round((st.f_bavail * st.f_frsize) / (1024.0**3), 1)

    return {
        "os_pretty": os_pretty,
        "kernel_release": os.uname().release.lower(),
        "iommu_disabled_in_cmdline": iommu_disabled,
        "needs_iommu_grub_fix": iommu_active or not iommu_disabled,
        "free_disk_gib": free_opt_gib,
    }


def print_pretty_summary(report: dict) -> None:
    pci = report["pci"]
    smi = report["nvidia_smi"]
    cpu = report["cpu_ram"]
    plat = report["platform"]

    print("\n" + "-" * 74)
    print("  aether 1.0.0 - system hardware check")
    print("-" * 74)
    print(f"  os & kernel   : {plat['os_pretty']} ({plat['kernel_release']})")
    print(f"  processor     : {cpu['cpu_model']} ({cpu['physical_cores']} physical cores / {cpu['logical_threads']} threads)")
    dimm_note = f" ({cpu['dimms_populated']} dimms: {' '.join(cpu['dimm_types'] + cpu['dimm_speeds'])})" if cpu["dimms_populated"] else ""
    print(f"  system ram    : {cpu['ram_total_gib']} gib -> matched tier: [{cpu['ram_tier']}]{dimm_note}")
    print(f"  free storage  : {plat['free_disk_gib']} gib free on /opt")
    print(f"  gpu bridge    : {'unlocked (direct pcie p2p ready)' if not plat['needs_iommu_grub_fix'] else 'locked (aether will unlock iommu in grub)'}")
    print("-" * 74)
    print(f"  detected v100 cards ({len(pci['v100_pci_devices'])}):")
    for idx, dev in enumerate(pci["v100_pci_devices"], 1):
        oem = "hpe" if dev["is_hpe"] else (dev["subsystem"] or "nvidia")
        lnk = dev["lnk_sta"] or "pcie x16"
        print(f"    [{idx}] {dev['bdf']} | {dev['model_family']} ({oem}) | link: {lnk}")
    if pci["auxiliary_nvidia_devices"]:
        print("  extra display gpu (aether will keep ai workloads off this card):")
        for aux in pci["auxiliary_nvidia_devices"]:
            print(f"    [aux] {aux['bdf']} | {aux['desc']}")
    if smi["driver_active"]:
        print(f"  nvidia driver : {smi['driver_version']} (active)")
        for g in smi["v100_gpus"]:
            variant = "v100s (1,134 gb/s)" if g["is_v100s"] else "v100 (900 gb/s)"
            print(f"    -> gpu {g['index']} ({g['uuid'].lower()}): {g['memory_mib']:.0f} mib | {variant} | "
                  f"max clocks {g['max_mem_clock_mhz']},{g['max_sm_clock_mhz']} mhz | ecc={g['ecc_mode']}")
    else:
        print("  nvidia driver : not loaded yet (aether will install driver 570/580 + cuda 12.8)")
    print("-" * 74 + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="aether 1.0.0 hardware scanner")
    ap.add_argument("--json-out", help="write json scan report to path")
    ap.add_argument("--quiet", action="store_true", help="hide summary output")
    args = ap.parse_args()

    report = {
        "pci": scan_pci_gpus(),
        "nvidia_smi": scan_nvidia_smi(),
        "cpu_ram": scan_cpu_and_ram(),
        "platform": scan_platform_and_kernel(),
    }
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not args.quiet:
        print_pretty_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
