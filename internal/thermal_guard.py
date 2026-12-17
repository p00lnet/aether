#!/usr/bin/env python3
"""
aether 1.0.0 - phase 3: passive v100 32gb die & hbm2 thermal power-brake guard
"""
from __future__ import annotations
import json
import os
import signal
import subprocess
import time
from pathlib import Path

STATE_PATH = Path("/run/aether-thermal-guard.json")
POLL_SEC = float(os.environ.get("AETHER_POLL_SEC", "2.0"))
DEFAULT_WATTS = int(os.environ.get("AETHER_DEFAULT_WATTS", "250"))
STAGE1_WATTS = int(os.environ.get("AETHER_STAGE1_WATTS", "190"))
STAGE2_WATTS = int(os.environ.get("AETHER_STAGE2_WATTS", "150"))

RUNNING = True


def _sig_handler(_signum: int, _frame) -> None:
    global RUNNING
    RUNNING = False


def query_v100s(target_uuids: set[str] | None) -> list[dict]:
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,uuid,name,temperature.gpu,temperature.memory,power.draw,power.limit",
        "--format=csv,noheader,nounits",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    if res.returncode != 0:
        return []
    out = []
    for line in res.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx, uuid, name, t_gpu, t_mem, p_draw, p_lim = parts[:7]
        if target_uuids and uuid not in target_uuids:
            continue
        if not target_uuids and "V100" not in name.upper():
            continue

        def _f(v: str) -> float:
            try:
                return float(v)
            except ValueError:
                return -1.0

        out.append(
            {
                "index": idx,
                "uuid": uuid,
                "name": name.lower(),
                "temp_gpu_c": _f(t_gpu),
                "temp_hbm2_c": _f(t_mem),
                "power_draw_w": _f(p_draw),
                "power_limit_w": _f(p_lim),
            }
        )
    return out


def set_power_limit(uuid: str, watts: int) -> None:
    subprocess.run(["nvidia-smi", "-i", uuid, "-pl", str(watts)], capture_output=True, text=True, timeout=5)


def main() -> int:
    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    env_uuids = os.environ.get("V100_UUIDS", "").strip()
    target_uuids = {u.strip() for u in env_uuids.split(",") if u.strip()} or None
    stage_by_uuid: dict[str, int] = {}
    print("[aether-thermal] monitoring passive v100 die and hbm2 temperatures...", flush=True)

    try:
        while RUNNING:
            gpus = query_v100s(target_uuids)
            for g in gpus:
                uid = g["uuid"]
                die, hbm = g["temp_gpu_c"], g["temp_hbm2_c"]
                cur = stage_by_uuid.get(uid, 0)

                if die >= 80.0 or hbm >= 83.0:
                    nxt = 2
                elif die >= 77.0 or hbm >= 80.0:
                    nxt = max(cur, 1)
                elif die <= 71.0 and (hbm < 0 or hbm <= 74.0):
                    nxt = 0
                else:
                    nxt = cur

                if nxt != cur:
                    watts = DEFAULT_WATTS if nxt == 0 else (STAGE1_WATTS if nxt == 1 else STAGE2_WATTS)
                    print(f"[aether-thermal] {uid.lower()} stage {cur}->{nxt} (die={die}c, hbm2={hbm}c) -> cap {watts}w", flush=True)
                    set_power_limit(uid, watts)
                    stage_by_uuid[uid] = nxt

            try:
                STATE_PATH.write_text(json.dumps({"ts": time.time(), "gpus": gpus, "stages": stage_by_uuid}, indent=2), encoding="utf-8")
            except OSError:
                pass
            time.sleep(POLL_SEC)
    finally:
        for uid in list(stage_by_uuid.keys()):
            set_power_limit(uid, DEFAULT_WATTS)
        print("[aether-thermal] clean exit; restored 250w limit.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
