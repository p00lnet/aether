# aether 1.0.0

`aether` is a single interactive setup script built to run alongside `hermes`, configuring two nvidia v100 32gb graphics cards to serve modern open ai models fast with up to 1 million tokens of conversation memory. it works equally well on a brand-new ubuntu machine (where it installs `hermes` for you) or as a safe, non-destructive drop-in alongside a `hermes` system already running on your machine.

you run one command on ubuntu, answer a few simple prompts, and `aether` handles drivers, system tuning, compiling a custom v100 engine, downloading models from hugging face, and connecting your local v100 server directly to `hermes`.

![aether dual v100 local ai server](assets/aether_v100_exp3_vram_ascii_rot.gif)

---

## what you need before running `aether`

- **graphics cards:** two nvidia v100 32gb or v100s 32gb pcie cards (any manufacturer, including hpe, dell, or nvidia). if your machine also has a small display card for a monitor, `aether` detects it automatically and keeps ai workloads strictly on your two v100 cards.
- **system ram:** 64 gb, 128 gb, or 256 gb+ of ddr4 or ddr5 memory.
- **operating system:** ubuntu 22.04 lts or ubuntu 24.04 lts (`x86_64`) with `sudo` access and an internet connection.
- **free storage:** at least 60-200 gb of free disk space under `/opt` for the models you choose to download.
- **case airflow:** server v100 cards have passive heatsinks without built-in fans. make sure your case moves steady air across both cards (`aether` also runs an automatic temperature guard that lowers card wattage if temperatures climb).
- **hermes:** optional before setup. `aether` installs `hermes` automatically on a fresh machine, or connects cleanly to an existing `~/.hermes` setup already in place.

---

## quick start

```bash
git clone https://github.com/p00lnet/aether.git
cd aether
sudo ./aether.sh
```

if `aether` installs nvidia drivers or updates kernel boot settings for the first time, it will prompt you to reboot once. after your machine restarts, run `sudo ./aether.sh` again and the installer resumes automatically from the next step.

---

## fresh install or drop-in alongside an existing hermes setup

you run the exact same `sudo ./aether.sh` command in both cases:

- **fresh ubuntu + fresh hermes:** if `hermes` is not installed on your machine yet, `aether` installs a fresh copy of `hermes`, creates `~/.hermes/config.yaml`, registers `aether (local dual v100)` on `127.0.0.1:8080/v1`, and runs a live tool-use test so you can type `hermes` and start chatting right away.
- **existing hermes system already in place:** if you already use `hermes`, `aether` detects `~/.hermes` automatically, saves a timestamped backup of your config in `~/.hermes/backups/config/`, and adds `aether (local dual v100)` without overwriting anything you already set up. your existing sqlite sessions, memories, skills, `.env` api keys, messaging gateways, mcp tools, other custom endpoints, and cloud profiles (`nous`, `openrouter`, and others) stay completely intact.

---

## recommended model

only one local model runs in gpu memory at a time. for most people on a dual v100 32gb setup, **`qwen4-35b-a3b`** (the default choice in the installer) is the best model to run.

it gives the best overall balance of speed, general knowledge, hermes tool use, and long-context efficiency on two 32gb v100 cards: it fits 100% inside your 64 gb of gpu memory in sharp 6-bit quality, replies at **60-91 tokens/sec**, supports image input, and scales from **262k up to 1m tokens** of context without spilling into slower system ram.

if you want to download an alternate model to disk so you can swap which one is active later with `sudo aether switch`:

- **for dedicated coding sessions:** **`qwen3-coder-next`**, an 80b coding model that also fits 100% inside 64 gb gpu memory (`~67-80 tokens/sec`).
- **if you have 128 gb+ system ram and want deeper knowledge over raw speed:** **`qwen3.5-122b-a10b`** (`~21-26 tokens/sec`).

---

## the problem and how `aether` solves it

two used nvidia v100 32gb cards give you **64 gb of high-speed gpu memory** for a fraction of the cost of current workstation cards. that 64 gb capacity is large enough to hold modern 30b-80b models completely inside gpu memory, or run 109b-397b hybrid models alongside system ram.

however, if you install ubuntu today and run modern ai software with default settings, three problems hold v100 cards back:

1. **card-to-card transfers are blocked on standard motherboards.** ubuntu turns on motherboard dma address translation (iommu) by default. without a physical nvlink bridge, direct data transfers between your two v100 cards over pcie either stall or route slowly through the cpu, hurting multi-gpu speed.
2. **modern ai releases drop or skip v100 optimizations.** nvidia removed v100 support starting in cuda 13 and driver 590+, so routine ubuntu package updates can break your gpu software. at the same time, standard inference engines restrict their fastest long-context attention paths to newer gpu generations, causing 500k to 1m token chats on v100 cards to slow down sharply.
3. **default conversation memory fills 64 gb too early.** during long sessions, the engine stores past tokens in gpu memory alongside the model weights. default memory settings use uniform precision that consumes tens of gigabytes on long prompts, causing 500k-1m context windows or 80b models to run out of gpu memory and fail to start.

**how `aether` makes dual v100 32gb cards fast and practical today:**

- **unlocks direct card-to-card pcie transfers:** updates linux boot flags so both v100 cards communicate directly across pcie slots at ~10.25 gb/s (`up to 3x` faster replies on dense models).
- **locks in working v100 drivers and compiles custom v100 math:** pins nvidia driver `570`/`580` and cuda `12.8` so system updates never break v100 support, then compiles custom v100 long-context kernels (`up to 4x` faster prompt reading at 500k-1m tokens).
- **cuts conversation memory use by ~35% without losing quality:** uses split-precision context storage that keeps full answer accuracy while freeing gigabytes of gpu memory, allowing an 80b coding model to run at 1 million tokens in gpu memory where a default setup crashes.
- **automates model downloads and hermes setup:** detects your cpu and system ram (`64gb`, `128gb`, or `256gb`), downloads 1 to 3 matching models straight from hugging face, lets you switch between `default`, `500k`, and `1m` context presets anytime, and connects directly to hermes.

---

## models included in the interactive installer

`aether` scans your system ram (`64gb`, `128gb`, or `256gb`) and lists the models that fit your machine. during setup, you pick 1 to 3 models to download directly from hugging face:

- **64 gb system ram (or higher):**
  - `qwen4-35b-a3b`: best everyday all-rounder. fast (`60-91 tok/s`), supports images, and stays responsive up to 1m tokens.
  - `gemma-4-31b-it`: dense 31b reasoning and vision model (`~65 tok/s` at default context).
  - `qwen3-coder-next`: 80b coding and tool-use model that fits 100% in gpu memory even at 1m context.
- **128 gb system ram (or higher):**
  - `qwen3.5-122b-a10b`: 122b vision-and-text model (`~21-26 tok/s`).
  - `llama-4-scout-109b`: 109b 16-expert multimodal model.
  - `gpt-oss-120b`: 117b total / 5.1b active reasoning and tool-use model.
- **256 gb system ram:**
  - `deepseek-v4-flash`: 145 gib sparse-attention coding and reasoning model.
  - `glm-5.3-flash`: 320b total / 18b active multimodal model.
  - `qwen3.5-397b-a17b`: 397b total / 17b active vision-language model.

---

## using `hermes model` and pairing local chat with nous portal cloud

when `sudo ./aether.sh` finishes, it registers your local v100 server in `hermes` as `aether (local dual v100)` and sets it as your active default while keeping any existing cloud providers, `.env` keys, and `nous` or `openrouter` profiles intact.

### what `hermes model` looks like

when you run `hermes model` in your terminal (or type `/model` inside an active `hermes` chat), hermes shows your current model, your active provider, and the list of providers you can switch between:

```text
$ hermes model

  current model:    qwen4-35b-a3b
  active provider:  aether (local dual v100)

select provider:
  1. nous portal (everything your agent needs, 300+ models with bundled tool use)
  2. fireworks ai (openai-compatible direct model api)
  3. openrouter (pay-per-use api aggregator)
  ...
* 39. aether (local dual v100) (127.0.0.1:8080/v1) - qwen4-35b-a3b  <- currently active
  40. local models (run open models on this machine, no account or api key)
  41. custom endpoint (enter url manually)
```

picking `aether (local dual v100)` queries your running local server (`127.0.0.1:8080/v1/models`) and confirms the active model and context window (`262,144`, `524,288`, or `1,048,576` tokens).

### use your local v100s for daily chat, and switch to nous portal for harder tasks

a practical way to run hermes is to handle 90% of your daily work locally on your v100 cards (everyday chat, private documents, code edits, and long sessions at zero token cost) and switch to **nous portal** whenever a task needs a larger frontier cloud model.

**1. create your nous portal account**

sign up here: https://portal.nousresearch.com/r/p00l

**2. connect nous portal to hermes**

run `hermes portal` in your terminal. it opens a browser sign-in link (or shows a short device code on headless servers), links your account, and unlocks 300+ cloud models and managed tools:

```text
$ hermes portal
opening nous portal sign-in in your browser...
authenticated with nous portal.
select a model (or press enter to keep your current default):
```

*(if you want your local v100 model to remain your everyday default after linking nous portal, simply select `aether (local dual v100)` once in `hermes model`.)*

**3. switch between local and cloud whenever you need**

- **switch mid-chat for a hard question:** inside an active `hermes` chat, type `/model` to pick a cloud model from `nous portal` for the hard step, then type `/model` again and pick `aether (local dual v100)` to continue locally in the same conversation:
  ```text
  you> /model
  model switched to anthropic/claude-sonnet-4.5
    provider: nous portal

  you> /model
  model switched to qwen4-35b-a3b
    provider: aether (local dual v100)
    context: 262,144 tokens
  ```
- **run a one-off cloud session from the terminal:** keep your local v100 model as your default, and pass `--provider nous` whenever you want a specific terminal session to run on nous portal:
  ```bash
  hermes --provider nous
  ```
- **change your default provider anytime:** run `hermes model` and pick either `nous portal` or `aether (local dual v100)`. both stay saved in your menu.

---

## everyday commands after install

```bash
# start chatting in hermes (uses your local v100 model by default)
hermes

# open the interactive provider & model picker in hermes
hermes model

# connect your nous portal cloud account (https://portal.nousresearch.com/r/p00l)
hermes portal

# check which local model and context window are running right now
aether status

# change your local context window anytime (updates hermes automatically)
sudo aether switch default
sudo aether switch 500k
sudo aether switch 1m

# switch to another local model you downloaded
sudo aether switch default qwen3-coder-next

# test direct pcie transfer speed between your two v100 cards
aether p2p

# check installed aether version
aether version
```

---

## benchmarks: default setup vs `aether 1.0.0`

all measurements below compare a **default setup** (stock ubuntu + unmodified `llama.cpp` default flags) against **`aether 1.0.0`** on the same dual hpe nvidia v100 32gb pcie hardware (`64 gib` total gpu memory).

- **read speed (prefill):** how fast the model processes your input files, code, or chat history (`tokens/sec`).
- **reply speed (generation):** how fast the model writes its response (`tokens/sec`).
- raw test logs are included in [`benchmarks/dual_v100_32gb_default_vs_aether.jsonl`](benchmarks/dual_v100_32gb_default_vs_aether.jsonl).

### 64 gb system ram models (running 100% in gpu memory)

| model | context window | tested depth | default read -> aether read | default reply -> aether reply | measured improvement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **qwen4-35b-a3b** *(6-bit + vision)* | default (262k) | 131k tokens | 1,121.8 -> **1,957.8 tok/s** | 79.0 -> **90.5 tok/s** | **1.75x faster** reading, **+15%** faster replies |
| **qwen4-35b-a3b** *(6-bit + vision)* | 500k tokens | 500k tokens | 378.7 -> **1,504.4 tok/s** | 32.3 -> **59.7 tok/s** | **3.97x faster** reading (4.3 min vs 13.9 min), **1.85x** faster replies |
| **qwen4-35b-a3b** *(6-bit + vision)* | 1m tokens | 500k tokens | 443.0 -> **1,419.8 tok/s** | 34.5 -> **55.3 tok/s** | **3.21x faster** reading, **13.0 gib** free vram left (vs 0.38 gib on default) |
| **gemma-4-31b-it** *(dense 6-bit + vision)* | default (262k) | 4k tokens | 916.4 -> **1,002.1 tok/s** | 21.1 -> **64.9 tok/s** | **3.08x faster** replies via p2p tensor split + multi-token drafting |
| **gemma-4-31b-it** *(dense 6-bit + vision)* | default (262k) | 131k tokens | 438.4 -> 340.6 tok/s | 12.3 -> **28.3 tok/s** | **2.30x faster** replies deep into long conversations |
| **gemma-4-31b-it** *(dense 6-bit + vision)* | 500k tokens | 262k tokens | 282.1 -> 208.1 tok/s | 8.6 -> **12.7 tok/s** | **1.47x faster** replies + **8.0 gib** extra free gpu memory |
| **qwen3-coder-next** *(80b-a3b 4-bit)* | default (262k) | 32k tokens | 2,435.0 -> **2,642.9 tok/s** | 66.6 -> **66.9 tok/s** | **+9% faster** prompt reading (~80 tok/s replies at 4k) |
| **qwen3-coder-next** *(80b-a3b 4-bit)* | 1m tokens | 131k tokens | **crashes (out of vram)** -> **1,405.1 tok/s** | **crashes** -> **37.3 tok/s** | **unlocked:** 80b coder runs 100% in gpu memory at 1m context (77.5 tok/s at 4k) |

### 128 gb system ram models (64 gb gpu memory + ddr4/ddr5 ram)

| model | context window | tested depth | default read -> aether read | default reply -> aether reply | measured improvement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **llama-4-scout-109b** *(4-bit + vision)* | default (262k) | 4k tokens | 249.4 -> **485.6 tok/s** | 18.2 -> **19.4 tok/s** | **1.95x faster** prompt reading |
| **llama-4-scout-109b** *(4-bit + vision)* | 500k tokens | 4k tokens | 171.3 -> **244.3 tok/s** | 11.5 -> **14.3 tok/s** | **1.43x faster** reading, **1.24x** faster replies |
| **llama-4-scout-109b** *(4-bit + vision)* | 1m tokens | 4k tokens | 96.7 -> **188.7 tok/s** | 7.1 -> **11.7 tok/s** | **1.95x faster** reading, **1.64x** faster replies |
| **qwen3.5-122b-a10b** *(4-bit + vision)* | default (262k) | 4k tokens | 231.4 -> **465.5 tok/s** | 22.7 -> **26.1 tok/s** | **2.01x faster** reading, **+15%** faster replies |
| **qwen3.5-122b-a10b** *(4-bit + vision)* | 500k tokens | 4k tokens | 172.2 -> **272.3 tok/s** | 20.4 -> **24.2 tok/s** | **1.58x faster** reading, **+19%** faster replies |
| **qwen3.5-122b-a10b** *(4-bit + vision)* | 1m tokens | 4k tokens | 126.8 -> **229.2 tok/s** | 16.9 -> **21.3 tok/s** | **1.81x faster** reading, **1.26x** faster replies |

### 256 gb system ram models (145+ gib models)

| model | context window | tested depth | default read -> aether read | default reply -> aether reply | measured improvement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **deepseek-v4-flash** *(145 gib 4-bit)* | default (163k) | 4k tokens | 49.0 -> **82.9 tok/s** | 8.8 -> **9.0 tok/s** | **1.69x faster** prompt reading (reply speed is bound by system ram bandwidth) |
| **deepseek-v4-flash** *(145 gib 4-bit)* | 500k tokens | 32k tokens | 48.3 -> **49.0 tok/s** | 8.5 -> **8.6 tok/s** | stable 500k latent context across gpu + system ram |
| **deepseek-v4-flash** *(145 gib 4-bit)* | 1m tokens | 32k tokens | 47.9 -> **46.3 tok/s** | 8.2 -> **8.5 tok/s** | full 1m token window verified end-to-end |

---

## technical breakdown: how `aether` works under the hood

`aether` applies five targeted system and compiler changes for dual 32gb volta (`gv100` / `sm_70`) setups across 64 gb, 128 gb, and 256 gb ddr4 or ddr5 hosts.

### 1. direct pcie bar1 peer-to-peer (`intel_iommu=off amd_iommu=off`)

on standard motherboards without an nvlink bridge, linux enables iommu dma translation by default. when cuda attempts direct pcie bar1 peer memory access between two v100 cards, iommu translation either denies peer mapping or triggers kernel `dmar` faults that hang the gpu bus.

- `aether` appends `intel_iommu=off amd_iommu=off` to grub and tests the pcie link with `patches/p2p_probe.cu`.
- with peer access enabled, two pcie gen3 x16 v100 cards transfer data directly at **~10.25 gb/s** with **~8.2 microseconds** of 32 kb hop latency.
- dense models can then execute with `--split-mode tensor`, combining the memory bandwidth of both cards (~1.8 tb/s total on dual v100, or ~2.2 tb/s on dual v100s) during token generation.

### 2. volta-compatible driver and cuda 12.8 apt pin

nvidia removed `sm_70` compilation targets in cuda 13.0 and dropped volta support in driver branch 590+. an unattended `apt upgrade` on ubuntu can overwrite working v100 packages with incompatible versions.

- `aether` installs nvidia driver `570` or `580` together with **cuda toolkit 12.8**, the final cuda release with full `wmma` fp16 tensor-core support for `sm_70`.
- it writes `/etc/apt/preferences.d/99-aether-volta-pin` to block `cuda-13*` and `nvidia-driver-59*` / `6*` packages from replacing the working stack.

### 3. custom `sm_70` cuda kernel patches (`patches/aether_volta_sm70.patch`)

upstream `llama.cpp` builds on v100, but several fast flashattention and speculative-decoding dispatch paths check for turing (`sm_75+`) and exclude `sm_70`:

- **indexed `kv_rows` flashattention on volta (`fattn.cu`, `fattn-mma-f16.cuh`):** upstream disables the `kv_rows` unified-cache flashattention path below `sm_75`, forcing v100 onto a slow fallback kernel at 256k-1m context lengths. `aether` enables `kv_indirection` when `volta_mma_available` is set, raising 500k prompt processing speed by **3.97x** and token generation speed by **1.85x**.
- **speculative multi-token (`draft-mtp`) tile dispatch (`fattn-tile.cuh`):** multi-token drafting (`--spec-type draft-mtp`) verifies candidate tokens in small non-causal tiles (`ncols <= 16`). upstream's tile launcher did not pass `use_kv_rows` when `dst->src[5]` was present, causing illegal memory accesses on volta at long context. `aether` updates `launch_fattn_tile_no_bias` to dispatch `use_kv_rows` cleanly.
- **in-place quantized gqa vector decode (`fattn.cu`):** during single-token generation on grouped-query attention models (`gqa > 2`) with quantized kv caches, `aether` routes `sm_70` to the vector decode kernel so quantized blocks dequantize directly in registers instead of converting the cache to fp16 in vram.
- **small-batch `iq4_xs` matrix-vector decode (`mmvq.cu`):** enables the fast `mmvq` decode threshold on `sm_70` for 4-bit dynamic quantized weights.

### 4. split-precision kv cache (`k = q8_0`, `v = q4_0`)

attention score calculation (`q * k^t`) is sensitive to quantization noise in key vectors (`k`) over hundreds of thousands of tokens, while value vectors (`v`) aggregate across weighted sums and tolerate 4-bit storage well.

- `aether` compiles asymmetric flashattention kernel pairs (`q8_0-q4_0`, `q8_0-q5_0`, `q4_0-q4_0`, `q8_0-q8_0`) directly into the binary.
- pairing 8-bit keys (`q8_0`) with 4-bit values (`q4_0`) reduces kv cache memory by **~35%** relative to `q8_0/q8_0`.
- measured wikitext perplexity on `q8_0/q8_0` vs `q8_0/q4_0`: **`1.0005` vs `1.0005` (`0.00%` difference)**.
- *(for multi-head latent attention models such as `deepseek-v4-flash` that share a single tensor view for `k` and `v`, `aether` automatically selects symmetric `q8_0/q8_0` at default/500k and `q4_0/q4_0` at 1m.)*

### 5. 2 mb hugepages, 99% vram auto-fit, and passive thermal protection

- **2 mb hugepages and `--fit on` packing:** for 109b-397b models on 128 gb and 256 gb hosts, `--fit on` fills **~99% (~63 gib)** of both v100 cards before spilling remaining expert weights to system ram (`1.95x-2.01x` faster prompt reading). `aether` also patches `llama-mmap.cpp` with `madvise(madv_hugepage)` and enables kernel transparent hugepages to cut cpu page-table overhead when streaming spilled layers.
- **locked application clocks and hbm2 power-brake service:** `aether-tune.service` locks both v100 cards to their maximum application clocks (`877,1380 mhz` on v100; `1107,1597 mhz` on v100s). `aether-thermal.service` polls gpu die and hbm2 memory temperatures every 2 seconds; if die temperature reaches `77 c` (or hbm2 reaches `80 c`), it steps the card power cap down (`250w -> 190w -> 150w`) until temperatures drop below `71 c` / `74 c`, then restores the full `250w` limit automatically.

---

## reporting issues

found a bug, ran into a driver or pcie error, or want a new hugging face model added to the installer? open an issue on github: https://github.com/p00lnet/aether/issues/new/choose

when reporting a hardware or model issue, please include:

1. your ubuntu version, cpu or motherboard model, and total system ram (`64 gb`, `128 gb`, or `256 gb`).
2. the output of `nvidia-smi` and `aether status`.
3. if a model failed to start, the last 40 log lines from `journalctl -u aether-llm -n 40`.

---

## support this project

if you want to use nous portal with hermes and want to support my work, sign up through my link to get money off your first month: https://portal.nousresearch.com/r/p00l

this directly supports continued development on `aether`, testing new open local models on older gpu hardware, and keeping local setups practical and fast.

follow project updates or reach out on x: https://x.com/p00lnet

---

## license and attribution

`aether` is released under the mit license. see [`license`](license) for the full text.

you are free to use, edit, fork, and share this project for personal or commercial use. if you redistribute `aether`, publish a modified version, or reuse its v100 patches and scripts in another project, you must keep the copyright notice and attribute credit back to this repository: https://github.com/p00lnet/aether
