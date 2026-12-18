#!/usr/bin/env python3
"""
aether 1.0.1 - phase 6: connect fresh or existing hermes install and run a live check
"""
from __future__ import annotations
import argparse
import json
import os
import pwd
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERMES_INSTALL_URL = "https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh"
AETHER_PROVIDER_NAME = "aether (local dual v100)"
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
LONG_CTX_TIMEOUT_SECONDS = 3600


def get_user_home(username: str) -> tuple[Path, int, int]:
    pw = pwd.getpwnam(username)
    return Path(pw.pw_dir), pw.pw_uid, pw.pw_gid


def _chown_if_exists(path: Path, uid: int, gid: int) -> None:
    try:
        if path.exists():
            os.chown(path, uid, gid)
    except OSError:
        pass


def detect_existing_hermes(home_dir: Path, username: str) -> dict:
    hermes_dir = home_dir / ".hermes"
    candidates = [
        home_dir / ".local" / "bin" / "hermes",
        hermes_dir / "hermes-agent" / ".hermes" / "bin" / "hermes",
        hermes_dir / "hermes-agent" / "venv" / "bin" / "hermes",
    ]
    hermes_bin = candidates[0]
    for cand in candidates:
        if cand.exists():
            hermes_bin = cand
            break
    else:
        which_h = shutil.which("hermes")
        if which_h:
            wp = Path(which_h).resolve()
            in_foreign_home = (
                (str(wp).startswith("/root/") and username != "root")
                or (str(wp).startswith("/home/") and not str(wp).startswith(str(home_dir.resolve()) + "/"))
            )
            if not in_foreign_home:
                hermes_bin = Path(which_h)

    has_repo = (hermes_dir / "hermes-agent").exists()
    has_cfg = (hermes_dir / "config.yaml").exists()
    has_userdata = has_cfg or (hermes_dir / "state.db").exists() or (hermes_dir / "sessions").exists()
    return {
        "installed": hermes_bin.exists() or has_repo,
        "has_config": has_cfg,
        "has_userdata": has_userdata,
        "hermes_dir": hermes_dir,
        "hermes_bin": hermes_bin,
    }


def install_fresh_hermes(username: str) -> None:
    print(f"--> [step 6.1] installing a fresh copy of hermes for user '{username}'...")
    cmd = (
        f"curl -fsSL '{HERMES_INSTALL_URL}' | bash -s -- --skip-setup --skip-browser --skip-computer-use || "
        f"curl -fsSL '{HERMES_INSTALL_URL}' | bash -s -- --skip-setup || "
        f"(mkdir -p ~/.hermes ~/.local/bin && "
        f"if [ ! -d ~/.hermes/hermes-agent/.git ]; then git clone https://github.com/NousResearch/hermes-agent.git ~/.hermes/hermes-agent; fi && "
        f"python3 -m venv ~/.hermes/hermes-agent/venv && "
        f"~/.hermes/hermes-agent/venv/bin/pip install --upgrade pip -e ~/.hermes/hermes-agent && "
        f"ln -sf ~/.hermes/hermes-agent/venv/bin/hermes ~/.local/bin/hermes)"
    )
    if os.geteuid() == 0 and username != "root":
        subprocess.run(["su", "-", username, "-c", cmd], check=True)
    else:
        subprocess.run(["bash", "-lc", cmd], check=True)


def resolve_yaml_python(install_prefix: Path) -> Path:
    candidates = [
        install_prefix / "hf-venv" / "bin" / "python",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.exists():
            res = subprocess.run([str(cand), "-c", "import ruamel.yaml"], capture_output=True)
            if res.returncode == 0:
                return cand
    for cand in candidates:
        if cand.exists():
            res = subprocess.run([str(cand), "-c", "import yaml"], capture_output=True)
            if res.returncode == 0:
                return cand
    return Path(sys.executable)


def inspect_existing_dotenv(env_p: Path) -> None:
    try:
        lines = env_p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'\"")
        if not val:
            continue
        if key == "CUSTOM_BASE_URL":
            host = (urllib.parse.urlparse(val).hostname or "").lower()
            if host and host not in LOOPBACK_HOSTS:
                print(
                    f"    [note] {env_p} defines CUSTOM_BASE_URL ({host}); "
                    "in hermes, CUSTOM_BASE_URL overrides bare provider: custom until unset or switched via 'hermes model'."
                )


def profile_targets_local_custom(py_yaml_bin: Path, pcfg: Path) -> bool:
    probe_code = """
import sys, urllib.parse
from pathlib import Path

p = Path(sys.argv[1])
try:
    from ruamel.yaml import YAML
    yml = YAML(typ="safe")
    data = yml.load(p.read_text(encoding="utf-8")) or {}
except Exception:
    import yaml
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

if not isinstance(data, dict):
    raise SystemExit(1)
m = data.get("model")
if not isinstance(m, dict):
    raise SystemExit(1)
prov = str(m.get("provider") or "").strip().lower()
burl = str(m.get("base_url") or "").strip()
host = (urllib.parse.urlparse(burl).hostname or "").lower()
loopback = host in {"127.0.0.1", "localhost", "::1"}
allowed_prov = prov in {"", "auto", "custom"} or prov.startswith("custom:aether")
raise SystemExit(0 if (loopback and allowed_prov) else 1)
"""
    res = subprocess.run([str(py_yaml_bin), "-c", probe_code, str(pcfg)], capture_output=True)
    return res.returncode == 0


def update_hermes_yaml(
    py_yaml_bin: Path,
    cfg_path: Path,
    model_id: str,
    base_url: str,
    ctx_len: int,
    has_vision: bool,
    uid: int,
    gid: int,
    touch_dotenv: bool = True,
) -> None:
    parent_existed = cfg_path.parent.exists()
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    if not parent_existed:
        _chown_if_exists(cfg_path.parent, uid, gid)

    orig_mode = 0o600
    if cfg_path.exists():
        try:
            orig_mode = (cfg_path.stat().st_mode & 0o777) & ~0o007
            if not orig_mode:
                orig_mode = 0o600
        except OSError:
            orig_mode = 0o600

        backups_root = cfg_path.parent / "backups"
        bdir = backups_root / "config"
        bdir.mkdir(parents=True, exist_ok=True)
        _chown_if_exists(backups_root, uid, gid)
        _chown_if_exists(bdir, uid, gid)

        ts = time.strftime("%Y%m%d-%H%M%S")
        bak = bdir / f"config.yaml.bak_aether.{ts}"
        seq = 1
        while bak.exists():
            bak = bdir / f"config.yaml.bak_aether.{ts}.{seq}"
            seq += 1
        shutil.copy2(cfg_path, bak)
        _chown_if_exists(bak, uid, gid)
        try:
            bak.chmod(orig_mode)
        except OSError:
            pass
        print(f"    saved backup of previous config -> {bak}")

    patch_script = """
import os, sys, tempfile
from pathlib import Path

p = Path(sys.argv[1])
model_id = sys.argv[2]
base_url = sys.argv[3]
ctx_len = int(sys.argv[4])
has_vision = sys.argv[5] == "1"
provider_label = sys.argv[6]
min_timeout = int(sys.argv[7])

use_ruamel = False
try:
    from ruamel.yaml import YAML
    ryaml = YAML()
    ryaml.preserve_quotes = True
    ryaml.width = 4096
    use_ruamel = True
except Exception:
    import yaml

if p.exists():
    raw_txt = p.read_text(encoding="utf-8")
    if use_ruamel:
        loaded = ryaml.load(raw_txt)
        data = loaded if isinstance(loaded, dict) else {}
    else:
        loaded = yaml.safe_load(raw_txt)
        data = loaded if isinstance(loaded, dict) else {}
else:
    data = {}

norm_url = base_url.strip().rstrip("/").lower()

m = data.get("model")
if not isinstance(m, dict):
    m = {}
old_prov = str(m.get("provider") or "").strip().lower()
old_url = str(m.get("base_url") or "").strip().rstrip("/").lower()
if (old_prov and old_prov != "custom") or (old_url and old_url != norm_url):
    for stale_key in ("api_mode", "api_key", "api", "key_env", "api_key_env", "auth_mode", "entra", "openai_runtime"):
        m.pop(stale_key, None)

m["default"] = model_id
m["provider"] = "custom"
m["base_url"] = base_url
m["context_length"] = ctx_len
data["model"] = m

cp_list = data.get("custom_providers")
if not isinstance(cp_list, list):
    cp_list = []

matched_idx = None
merged_models = {}
deduped_cp = []
for entry in cp_list:
    if not isinstance(entry, dict):
        deduped_cp.append(entry)
        continue
    e_url = str(entry.get("base_url") or "").strip().rstrip("/").lower()
    e_name = str(entry.get("name") or "").strip().lower()
    if e_url == norm_url or e_name == provider_label.lower():
        em = entry.get("models")
        if isinstance(em, dict):
            for k, v in em.items():
                merged_models[k] = v
        if matched_idx is None:
            matched_idx = len(deduped_cp)
            deduped_cp.append(entry)
    else:
        deduped_cp.append(entry)

m_meta = merged_models.get(model_id)
if not isinstance(m_meta, dict):
    m_meta = {}
m_meta["context_length"] = ctx_len
if has_vision:
    m_meta["vision"] = True
merged_models[model_id] = m_meta

if matched_idx is not None:
    target_entry = deduped_cp[matched_idx]
    target_entry["name"] = provider_label
    target_entry["base_url"] = base_url
    target_entry["model"] = model_id
    target_entry["context_length"] = ctx_len
    target_entry["models"] = merged_models
else:
    deduped_cp.append({
        "name": provider_label,
        "base_url": base_url,
        "model": model_id,
        "context_length": ctx_len,
        "models": merged_models,
    })
data["custom_providers"] = deduped_cp

# Ensure 1-hour request and stream-stale timeout for 500k-1m local prefill on this model
# without touching agent/gateway/auxiliary/mcp/compression or other providers.
provs = data.get("providers")
if not isinstance(provs, dict):
    provs = {}
custom_prov = provs.get("custom")
if not isinstance(custom_prov, dict):
    custom_prov = {}
p_models = custom_prov.get("models")
if not isinstance(p_models, dict):
    p_models = {}
pm_cfg = p_models.get(model_id)
if not isinstance(pm_cfg, dict):
    pm_cfg = {}
for tkey in ("timeout_seconds", "stale_timeout_seconds"):
    cur_val = pm_cfg.get(tkey)
    if not isinstance(cur_val, (int, float)) or isinstance(cur_val, bool) or cur_val < min_timeout:
        pm_cfg[tkey] = min_timeout
p_models[model_id] = pm_cfg
custom_prov["models"] = p_models
provs["custom"] = custom_prov
data["providers"] = provs

fd, tmp_name = tempfile.mkstemp(prefix=".config.yaml.aether.", dir=str(p.parent))
try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="\\n") as fh:
        if use_ruamel:
            ryaml.dump(data, fh)
        else:
            fh.write(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    os.replace(tmp_name, str(p))
except Exception:
    try:
        os.unlink(tmp_name)
    except OSError:
        pass
    raise
"""
    subprocess.run(
        [
            str(py_yaml_bin),
            "-c",
            patch_script,
            str(cfg_path),
            model_id,
            base_url,
            str(ctx_len),
            "1" if has_vision else "0",
            AETHER_PROVIDER_NAME,
            str(LONG_CTX_TIMEOUT_SECONDS),
        ],
        check=True,
    )
    try:
        cfg_path.chmod(orig_mode)
    except OSError:
        pass
    _chown_if_exists(cfg_path.parent, uid, gid)
    _chown_if_exists(cfg_path, uid, gid)

    if touch_dotenv:
        env_p = cfg_path.parent / ".env"
        if env_p.exists():
            inspect_existing_dotenv(env_p)
        else:
            env_p.write_text("# hermes local environment\n", encoding="utf-8")
            _chown_if_exists(env_p, uid, gid)
            try:
                env_p.chmod(0o600)
            except OSError:
                pass


def run_smoke_test(base_url: str, model_id: str, timeout_boot: int = 240) -> None:
    health_url = base_url.replace("/v1", "") + "/health"
    print(f"\n--> [step 6.3] waiting for aether model server to finish loading ({health_url})...")
    deadline = time.time() + timeout_boot
    ready = False
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                body = resp.read().decode("utf-8", errors="ignore")
                if resp.status == 200 and '"ok"' in body:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2)

    if not ready:
        raise RuntimeError(
            f"timed out waiting for {health_url} after {timeout_boot}s. check logs with: journalctl -u aether-llm -n 50"
        )
    print("    [ok] model server is online and healthy.")

    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "you are a helpful assistant connected to hermes."},
            {"role": "user", "content": "call the get_gpu_status tool for cluster 'dual-v100'."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_gpu_status",
                    "description": "check gpu cluster status",
                    "parameters": {
                        "type": "object",
                        "properties": {"cluster": {"type": "string"}},
                        "required": ["cluster"],
                    },
                },
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer aether-local"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = res["choices"][0]["message"]
    tcalls = msg.get("tool_calls") or []
    if tcalls:
        fn = tcalls[0].get("function", {})
        print(f"    [ok] live hermes tool-call test passed in {dt:.2f}s -> {fn.get('name')}({fn.get('arguments')})")
    else:
        print(f"    [ok] live reply test passed in {dt:.2f}s -> {(msg.get('content') or '')[:120].lower()!r}")


def main() -> int:
    ap = argparse.ArgumentParser(description="aether 1.0.1 hermes connector and live check")
    ap.add_argument("--active-json", default="/var/lib/aether/active_llm.json")
    ap.add_argument("--install-prefix", default=os.environ.get("AETHER_PREFIX", "/opt/aether"))
    ap.add_argument("--user", default=os.environ.get("SUDO_USER") or "root")
    ap.add_argument("--mode", choices=["auto", "existing", "fresh", "skip"], default="auto")
    ap.add_argument("--non-interactive", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()

    active = json.loads(Path(args.active_json).read_text(encoding="utf-8"))
    home_dir, uid, gid = get_user_home(args.user)
    det = detect_existing_hermes(home_dir, args.user)

    mode = args.mode
    if not args.non_interactive and mode == "auto":
        print("\n" + "-" * 74)
        print("  connect to hermes")
        print("-" * 74)
        if det["installed"] or det["has_userdata"]:
            print(f"  found an existing hermes setup in {det['hermes_dir']}")
            print("  existing sessions, memories, skills, .env keys, and cloud profiles stay untouched.")
            ans = input("  choose [1=connect existing hermes (recommended), 2=install fresh hermes, 3=skip]: ").strip()
            mode = {"1": "existing", "2": "fresh", "3": "skip"}.get(ans, "existing")
        else:
            print(f"  no hermes install found in {home_dir}.")
            ans = input("  choose [1=install fresh hermes & connect automatically (recommended), 2=write config only, 3=skip]: ").strip()
            mode = {"1": "fresh", "2": "existing", "3": "skip"}.get(ans, "fresh")

    if mode == "skip":
        print("    [skip] skipping hermes setup; testing the local model server directly.")
        if not args.skip_smoke:
            run_smoke_test(active["base_url"], active["active_model_id"])
        return 0

    if mode == "fresh" or (mode == "auto" and not det["installed"] and not det["has_config"]):
        install_fresh_hermes(args.user)

    py_yaml = resolve_yaml_python(Path(args.install_prefix))
    has_vision = bool(active.get("has_vision", False))

    main_cfg = home_dir / ".hermes" / "config.yaml"
    print(
        f"--> [step 6.2] connecting {main_cfg} -> {active['active_model_id']} "
        f"({int(active['context_length']):,} tokens @ {active['base_url']})"
    )
    update_hermes_yaml(
        py_yaml_bin=py_yaml,
        cfg_path=main_cfg,
        model_id=active["active_model_id"],
        base_url=active["base_url"],
        ctx_len=int(active["context_length"]),
        has_vision=has_vision,
        uid=uid,
        gid=gid,
        touch_dotenv=True,
    )

    profiles_dir = home_dir / ".hermes" / "profiles"
    if profiles_dir.exists():
        for pcfg in sorted(profiles_dir.glob("*/config.yaml")):
            if profile_targets_local_custom(py_yaml, pcfg):
                update_hermes_yaml(
                    py_yaml_bin=py_yaml,
                    cfg_path=pcfg,
                    model_id=active["active_model_id"],
                    base_url=active["base_url"],
                    ctx_len=int(active["context_length"]),
                    has_vision=has_vision,
                    uid=uid,
                    gid=gid,
                    touch_dotenv=False,
                )
                print(f"    updated local hermes profile -> {pcfg}")
            else:
                print(f"    preserved non-local hermes profile untouched -> {pcfg}")

    if not args.skip_smoke:
        run_smoke_test(active["base_url"], active["active_model_id"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
