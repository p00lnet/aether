#!/usr/bin/env python3
"""
aether 1.0.1 - phase 5: model & context selector, hugging face downloader, and systemd setup
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

TIER_ORDER = {"64gb": 1, "128gb": 2, "256gb": 3}


def ensure_hf_venv(venv_dir: Path) -> Path:
    py_bin = venv_dir / "bin" / "python"
    if not py_bin.exists():
        print(f"--> [step 5.1] setting up hugging face downloader environment in {venv_dir}...")
        subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True)
    res = subprocess.run([str(py_bin), "-c", "import huggingface_hub, yaml, ruamel.yaml"], capture_output=True)
    if res.returncode != 0:
        subprocess.run(
            [
                str(py_bin),
                "-m",
                "pip",
                "install",
                "--upgrade",
                "pip",
                "huggingface_hub[hf_transfer]",
                "pyyaml",
                "ruamel.yaml",
            ],
            check=True,
        )
    return py_bin


def verify_gguf_header(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            magic = f.read(4)
        return magic == b"GGUF"
    except OSError:
        return False


def resolve_glob(base_dir: Path, pattern_pipe: str) -> Path | None:
    if not pattern_pipe:
        return None
    for pat in pattern_pipe.split("|"):
        matches = sorted(p for p in base_dir.glob(pat.strip()) if p.is_file())
        if "mmproj" not in pat and "mtp" not in pat:
            matches = [m for m in matches if "mmproj" not in m.name.lower() and not m.name.lower().startswith("mtp-")]
        if matches:
            return matches[0]
    return None


def download_from_hf(py_bin: Path, model_cfg: dict, models_root: Path, hf_token: str | None) -> Path:
    dest_dir = models_root / model_cfg["id"]
    dest_dir.mkdir(parents=True, exist_ok=True)

    st = os.statvfs(str(models_root))
    free_gib = (st.f_bavail * st.f_frsize) / (1024.0**3)
    need_gib = float(model_cfg["approx_download_gib"])
    existing_entry = resolve_glob(dest_dir, model_cfg["entry_glob"])
    if not existing_entry and free_gib < need_gib + 5.0:
        raise RuntimeError(
            f"not enough free disk space on {models_root}: {free_gib:.1f} gib free, "
            f"need at least {need_gib + 5.0:.1f} gib for {model_cfg['id']}."
        )

    print(f"\n--> downloading {model_cfg['id']} from hugging face ({model_cfg['hf_repo'].lower()}) -> {dest_dir}")
    print(f"    estimated size: ~{need_gib:.1f} gib (resumes automatically if interrupted)")

    dl_code = """
import json, os, sys
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
local_dir = sys.argv[2]
patterns = json.loads(sys.argv[3])
token = os.environ.get("HF_TOKEN") or None

snapshot_download(
    repo_id=repo_id,
    local_dir=local_dir,
    allow_patterns=patterns,
    token=token,
    max_workers=4,
)
"""
    env = os.environ.copy()
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    if hf_token:
        env["HF_TOKEN"] = hf_token

    rc = subprocess.run(
        [str(py_bin), "-c", dl_code, model_cfg["hf_repo"], str(dest_dir), json.dumps(model_cfg["include_patterns"])],
        env=env,
    ).returncode
    if rc != 0:
        print("    [retry] retrying download with standard https chunked resume...")
        env["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
        subprocess.run(
            [str(py_bin), "-c", dl_code, model_cfg["hf_repo"], str(dest_dir), json.dumps(model_cfg["include_patterns"])],
            env=env,
            check=True,
        )

    entry = resolve_glob(dest_dir, model_cfg["entry_glob"])
    if not entry or not verify_gguf_header(entry):
        raise RuntimeError(f"downloaded gguf file check failed in {dest_dir} (entry={entry})")
    print(f"    [ok] verified gguf file: {entry}")
    return dest_dir


def stage_runtime_files(root_dir: Path, install_prefix: Path) -> Path:
    share_dir = install_prefix / "share"
    (share_dir / "catalog").mkdir(parents=True, exist_ok=True)
    (share_dir / "internal").mkdir(parents=True, exist_ok=True)

    src_cat = root_dir / "catalog" / "models.json"
    if src_cat.exists() and src_cat.resolve() != (share_dir / "catalog" / "models.json").resolve():
        shutil.copy2(src_cat, share_dir / "catalog" / "models.json")

    for name in ("banner.py", "select_and_download.py", "wire_hermes.py", "thermal_guard.py", "scan_hardware.py"):
        src_f = root_dir / "internal" / name
        dst_f = share_dir / "internal" / name
        if src_f.exists() and src_f.resolve() != dst_f.resolve():
            shutil.copy2(src_f, dst_f)
            dst_f.chmod(0o755)
    return share_dir


def write_systemd_and_cli(
    scan: dict,
    catalog: dict,
    active_model_id: str,
    active_preset: str,
    models_root: Path,
    install_prefix: Path,
    share_dir: Path,
    port: int,
    run_user: str,
) -> dict:
    state_dir = Path("/var/lib/aether")
    state_dir.mkdir(parents=True, exist_ok=True)

    models_by_id = {m["id"]: m for m in catalog["models"]}
    mcfg = models_by_id[active_model_id]
    pcfg = mcfg["presets"][active_preset]
    mdir = models_root / active_model_id

    entry = resolve_glob(mdir, mcfg["entry_glob"])
    if not entry:
        raise RuntimeError(
            f"model files for '{active_model_id}' were not found in {mdir}. "
            f"run 'sudo ./aether.sh' to download it from hugging face first."
        )
    mmproj = resolve_glob(mdir, mcfg.get("mmproj_glob", ""))
    draft = resolve_glob(mdir, mcfg.get("draft_glob", ""))

    v100_uuids = scan["nvidia_smi"].get("v100_uuids_csv", "")
    phys_cores = int(scan["cpu_ram"]["physical_cores"])
    taskset_spec = scan["cpu_ram"]["taskset_spec"]
    bin_dir = install_prefix / "bin"

    auto_fit = bool(pcfg.get("auto_fit_vram", mcfg.get("auto_fit_vram", False)))
    logical_threads = int(scan["cpu_ram"]["logical_threads"])
    n_threads = min(logical_threads, max(phys_cores, 10)) if auto_fit else phys_cores

    cmd_parts = (
        [] if auto_fit else ["/usr/bin/taskset", "-c", taskset_spec]
    ) + [
        str(bin_dir / "llama-server"),
        "-m", str(entry),
        "--alias", mcfg["id"],
        "--host", "127.0.0.1",
        "--port", str(port),
    ] + (
        ["--fit", "on"] if auto_fit else ["-ngl", "99"]
    ) + [
        "--split-mode", pcfg.get("split_mode", mcfg["split_mode"]),
        "--tensor-split", pcfg["tensor_split"],
        "--load-mode", "none" if auto_fit else "mmap",
        "-c", str(pcfg["ctx"]),
        "-np", str(pcfg["n_parallel"]),
        "-fa", "on",
        "--cache-type-k", pcfg["kv_k"],
        "--cache-type-v", pcfg["kv_v"],
        "-t", str(n_threads),
        "-b", "2048",
        "-ub", "1024" if active_preset == "default" else "512",
    ]
    if mmproj:
        cmd_parts += ["--mmproj", str(mmproj)]
    for ot in mcfg.get("override_tensors", []):
        cmd_parts += ["-ot", ot]
    if pcfg.get("kvu"):
        cmd_parts += ["-cb", "-kvu"]
    use_mtp = pcfg.get("enable_mtp", True)
    if use_mtp and mcfg.get("builtin_mtp") and mcfg.get("mtp_draft_max", 0) > 0:
        cmd_parts += [
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(mcfg["mtp_draft_max"]),
            "--spec-draft-type-k", pcfg["kv_k"],
            "--spec-draft-type-v", pcfg["kv_v"],
            "--spec-draft-n-ubatch", "256",
        ]
    elif use_mtp and draft and mcfg.get("mtp_draft_max", 0) > 0:
        cmd_parts += [
            "--spec-type", "draft-mtp",
            "-md", str(draft),
            "--spec-draft-n-max", str(mcfg["mtp_draft_max"]),
            "--spec-draft-type-k", pcfg["kv_k"],
            "--spec-draft-type-v", pcfg["kv_v"],
            "--spec-draft-n-ubatch", "256",
        ]
    cmd_parts += mcfg.get("extra_flags", [])

    active_state = {
        "project": "aether",
        "version": "1.0.1",
        "active_model_id": active_model_id,
        "active_model_name": mcfg["name"],
        "active_preset": active_preset,
        "context_length": pcfg["ctx"],
        "port": port,
        "base_url": f"http://127.0.0.1:{port}/v1",
        "has_vision": bool(mmproj),
        "models_root": str(models_root),
        "install_prefix": str(install_prefix),
        "run_user": run_user,
    }
    (state_dir / "active_llm.json").write_text(json.dumps(active_state, indent=2) + "\n", encoding="utf-8")

    launcher = bin_dir / "run-active-llm.sh"
    launcher.parent.mkdir(parents=True, exist_ok=True)
    quoted = " ".join(subprocess.list2cmdline([p]) if (" " in p or "\\" in p) else f'"{p}"' for p in cmd_parts)
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f'export LD_LIBRARY_PATH="{bin_dir}:/usr/local/cuda-12.8/lib64:${{LD_LIBRARY_PATH:-}}"\n'
        'export CUDA_DEVICE_ORDER="PCI_BUS_ID"\n'
        f'export CUDA_VISIBLE_DEVICES="{v100_uuids}"\n'
        f"exec {quoted}\n",
        encoding="utf-8",
    )
    launcher.chmod(0o755)

    unit_txt = f"""[Unit]
Description=aether 1.0.1 local model server ({mcfg['id']} @ {pcfg['label']})
After=network.target nvidia-persistenced.service aether-tune.service
Wants=aether-tune.service

[Service]
Type=simple
User={run_user}
ExecStart={launcher}
Restart=on-failure
RestartSec=5
LimitMEMLOCK=infinity
LimitNOFILE=1048576

[Install]
WantedBy=multi-user.target
"""
    Path("/etc/systemd/system/aether-llm.service").write_text(unit_txt, encoding="utf-8")
    subprocess.run(["systemctl", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "enable", "aether-llm.service"], check=True)
    subprocess.run(["systemctl", "restart", "aether-llm.service"], check=True)

    ctl_path = Path("/usr/local/bin/aether")
    ctl_path.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
CMD="${{1:-status}}"
shift || true
case "$CMD" in
  version|--version|-v)
    echo "aether 1.0.1"
    ;;
  status)
    cat /var/lib/aether/active_llm.json
    echo "---"
    systemctl --no-pager --full status aether-llm.service | head -n 18
    ;;
  switch)
    if [ "$(id -u)" -ne 0 ]; then
      echo "please run switch with sudo: sudo aether switch <default|500k|1m> [model_id]" >&2
      exit 1
    fi
    PRESET="${{1:-default}}"
    MID="${{2:-$(python3 -c 'import json; print(json.load(open("/var/lib/aether/active_llm.json"))["active_model_id"])')}}"
    RUSER="$(python3 -c 'import json; print(json.load(open("/var/lib/aether/active_llm.json")).get("run_user","root"))')"
    python3 "{share_dir}/internal/select_and_download.py" \\
      --scan-json /var/lib/aether/hardware_scan.json \\
      --models-root "{models_root}" \\
      --install-prefix "{install_prefix}" \\
      --run-user "$RUSER" \\
      --non-interactive --models "$MID" --active-model "$MID" --context "$PRESET" --skip-download
    if [ -f "{share_dir}/internal/wire_hermes.py" ]; then
      for TARGET_USER in "$RUSER" "${{SUDO_USER:-}}"; do
        [ -n "$TARGET_USER" ] || continue
        if [ "$TARGET_USER" = "${{SUDO_USER:-}}" ] && [ "$TARGET_USER" = "$RUSER" ] && [ "${{_WIRED_PRIMARY:-0}}" = "1" ]; then
          continue
        fi
        UHOME="$(getent passwd "$TARGET_USER" | cut -d: -f6 || true)"
        if [ -n "$UHOME" ] && [ -f "$UHOME/.hermes/config.yaml" ]; then
          python3 "{share_dir}/internal/wire_hermes.py" \\
            --active-json /var/lib/aether/active_llm.json \\
            --install-prefix "{install_prefix}" \\
            --user "$TARGET_USER" --mode existing --non-interactive --skip-smoke
        fi
        [ "$TARGET_USER" = "$RUSER" ] && _WIRED_PRIMARY=1
      done
    fi
    HURL="$(python3 -c 'import json; print(json.load(open("/var/lib/aether/active_llm.json"))["base_url"].replace("/v1","") + "/health")')"
    for _ in $(seq 1 60); do
      if curl -fsS --max-time 2 "$HURL" 2>/dev/null | grep -q '"ok"'; then
        break
      fi
      sleep 2
    done
    ;;
  p2p)
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="{v100_uuids}" "{bin_dir}/aether-p2p-probe"
    ;;
  *)
    echo "usage: aether {{status | switch <default|500k|1m> [model_id] | p2p | version}}"
    exit 1
    ;;
esac
""",
        encoding="utf-8",
    )
    ctl_path.chmod(0o755)
    return active_state


def main() -> int:
    ap = argparse.ArgumentParser(description="aether 1.0.1 model selector and hugging face downloader")
    ap.add_argument("--scan-json", default="/var/lib/aether/hardware_scan.json")
    ap.add_argument("--models-root", default=os.environ.get("AETHER_MODELS_DIR", "/opt/aether/models"))
    ap.add_argument("--install-prefix", default=os.environ.get("AETHER_PREFIX", "/opt/aether"))
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--run-user", default=os.environ.get("SUDO_USER") or "root")
    ap.add_argument("--non-interactive", action="store_true")
    ap.add_argument("--models", help="comma-separated model ids to download (1-3)")
    ap.add_argument("--active-model", help="active model id to run")
    ap.add_argument("--context", choices=["default", "500k", "1m"], default="default")
    ap.add_argument("--skip-download", action="store_true", help="switch active model or context without downloading")
    args = ap.parse_args()

    root_dir = Path(__file__).resolve().parent.parent
    install_prefix = Path(args.install_prefix)
    share_dir = stage_runtime_files(root_dir, install_prefix)

    cat_path = root_dir / "catalog" / "models.json"
    if not cat_path.exists():
        cat_path = share_dir / "catalog" / "models.json"
    catalog = json.loads(cat_path.read_text(encoding="utf-8"))
    scan = json.loads(Path(args.scan_json).read_text(encoding="utf-8"))

    detected_tier = str(scan["cpu_ram"]["ram_tier"]).lower()
    max_rank = TIER_ORDER.get(detected_tier, 1)
    eligible = [m for m in catalog["models"] if TIER_ORDER[m["min_ram_tier"].lower()] <= max_rank]

    models_root = Path(args.models_root)
    models_root.mkdir(parents=True, exist_ok=True)
    if args.run_user and args.run_user != "root":
        try:
            shutil.chown(models_root, user=args.run_user, group=args.run_user)
        except LookupError:
            pass

    selected_ids: list[str] = []
    active_id = args.active_model or ""
    chosen_ctx = args.context
    hf_token = os.environ.get("HF_TOKEN", "").strip() or None

    if args.non_interactive:
        if args.models:
            selected_ids = [x.strip() for x in args.models.split(",") if x.strip()]
        else:
            rec = [m["id"] for m in eligible if m["recommended_for_tier"].lower() == detected_tier]
            selected_ids = [rec[0] if rec else eligible[0]["id"]]
        if not active_id:
            active_id = selected_ids[0]
    else:
        print("\n" + "-" * 74)
        print(f"  choose 1 to 3 models for your two v100 32gb cards + [{detected_tier}] ram")
        print("  aether downloads them directly from hugging face with automatic resume.")
        print("-" * 74)
        for idx, m in enumerate(eligible, 1):
            badge = " * recommended for your ram *" if m["recommended_for_tier"].lower() == detected_tier else f" ({m['min_ram_tier']} tier)"
            print(f"  [{idx}] {m['name']}  [~{m['approx_download_gib']:.1f} gib]{badge}")
            print(f"      source  : https://huggingface.co/{m['hf_repo']}")
            print(f"      summary : {m['summary']}")
        print("-" * 74)

        default_idx = next((i for i, m in enumerate(eligible, 1) if m["recommended_for_tier"].lower() == detected_tier), 1)
        raw_sel = input(f"enter 1-3 model numbers separated by commas [default: {default_idx}]: ").strip()
        if not raw_sel:
            picks = [default_idx]
        else:
            picks = [int(x.strip()) for x in raw_sel.split(",") if x.strip().isdigit()]
            picks = [p for p in picks if 1 <= p <= len(eligible)][:3] or [default_idx]
        selected_ids = [eligible[p - 1]["id"] for p in picks]

        if len(selected_ids) == 1:
            active_id = selected_ids[0]
        else:
            print(f"\nselected models to download: {', '.join(selected_ids)}")
            raw_act = input(f"which model should start first? [default: {selected_ids[0]}]: ").strip().lower()
            active_id = raw_act if raw_act in selected_ids else selected_ids[0]

        m_active = next(m for m in catalog["models"] if m["id"] == active_id)
        print("\n" + "-" * 74)
        print(f"  choose a memory window (context size) for {m_active['id']}")
        print("-" * 74)
        print(f"  [1] {m_active['presets']['default']['label']}  (fastest everyday speed)")
        print(f"  [2] {m_active['presets']['500k']['label']}  (fits large codebases & books)")
        print(f"  [3] {m_active['presets']['1m']['label']}    (maximum 1 million token memory)")
        raw_ctx = input("pick a memory window [1=default, 2=500k, 3=1m] (default: 1): ").strip().lower()
        chosen_ctx = {"1": "default", "2": "500k", "3": "1m", "default": "default", "500k": "500k", "1m": "1m"}.get(raw_ctx, "default")

        if not hf_token and not args.skip_download:
            tok_in = input("\noptional hugging face token (press enter for free public download): ").strip()
            if tok_in:
                hf_token = tok_in

    models_by_id = {m["id"]: m for m in catalog["models"]}
    for mid in selected_ids:
        if mid not in models_by_id:
            raise RuntimeError(f"unknown model id '{mid}'. valid ids: {', '.join(models_by_id)}")

    if not args.skip_download:
        py_bin = ensure_hf_venv(install_prefix / "hf-venv")
        for mid in selected_ids:
            mdir = download_from_hf(py_bin, models_by_id[mid], models_root, hf_token)
            if args.run_user and args.run_user != "root":
                for p in [mdir, *mdir.rglob("*")]:
                    try:
                        shutil.chown(p, user=args.run_user, group=args.run_user)
                    except OSError:
                        pass

    state = write_systemd_and_cli(
        scan=scan,
        catalog=catalog,
        active_model_id=active_id,
        active_preset=chosen_ctx,
        models_root=models_root,
        install_prefix=install_prefix,
        share_dir=share_dir,
        port=args.port,
        run_user=args.run_user,
    )
    print(f"\n[ok] aether model server is running: {state['active_model_id']} @ {state['context_length']:,} tokens ({state['base_url']})")
    print("     tip: change context size anytime with: sudo aether switch <default|500k|1m>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
