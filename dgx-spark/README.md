# MiniCPM5-15B-A2.5B EXL3 on one DGX Spark

Serves [`vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw`](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw) (or the [2.86 bpw pack](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw)) through TabbyAPI on the [ExLlamaV3 fork](https://github.com/vcruz305/exllamav3), with speculative decode from the companion [DSpark drafter](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3).

Status: measured on one DGX Spark (GB10, 121 GiB unified memory) through TabbyAPI: single stream, long prompts, two and four streams, and memory at `MAX_SEQ_LEN=262144`. The tables below are the measured figures for this host. Draft-off TabbyAPI figures are not published in this revision.

## Quick start

Needs one DGX Spark (GB10, 121 GiB unified memory), Ubuntu 24.04 on aarch64, Python 3.10+ (3.12 measured), `git`, `g++`, and the CUDA 13.0 toolkit at `/usr/local/cuda-13.0` (with `bin/nvcc`). About 12 GB free under `RECIPE_HOME`, and about 13 GiB free under `MODELS_DIR` for the 5.03 bpw pack and drafter. Run from this folder:

```bash
bash scripts/run.sh     # setup, download + verify, serve, wait for the endpoint, smoke test
```

Pick the pack and the drafter with variables:

```bash
QUANT=2.86bpw DRAFT=3.17bpw bash scripts/run.sh
DRAFT=off bash scripts/run.sh          # target only
RUN_BENCH=1 bash scripts/run.sh        # also runs bench.py and bench_concurrency.py
```

Or stage by stage:

```bash
bash scripts/setup.sh                  # venv, fork and TabbyAPI at pinned commits, CUDA extension build
bash scripts/download_and_verify.sh    # pinned pack and drafter, then sha256sum -c for every payload file
bash scripts/serve.sh                  # starts detached
bash scripts/guard.sh watch            # returns MILESTONE=SERVE_UP when this server serves the pack
bash scripts/smoke.sh                  # one chat request, must print SMOKE PASS
python3 scripts/bench.py               # single stream
python3 scripts/bench_concurrency.py --n 4   # needs MAX_BATCH_SIZE=4 or more
```

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. Clients that append `/chat/completions` themselves need the base URL **including** `/v1`.

Everything installs under `RECIPE_HOME` (default `~/minicpm5-exl3`). Packs go to `MODELS_DIR` (default `~/models`).

## Settings

| Setting | Default | Note |
|---|---|---|
| `QUANT` | `5.03bpw` | target pack; `2.86bpw` is also supported |
| `DRAFT` | `auto` | `4.12bpw` with 5.03 bpw, `3.17bpw` with 2.86 bpw, or `off` |
| `MAX_SEQ_LEN` / `CACHE_SIZE` | `262144` / `262144` | measured on this host at this depth (see Memory); FP16 KV is 28,672 bytes per token |
| `CACHE_MODE` | `FP16` | the only cache type measured |
| `MAX_BATCH_SIZE` | `1` | single-stream figures are taken at 1; use 4 for the concurrency runs |
| `CHUNK_SIZE` | `2048` | prefill chunk |
| `TEMPERATURE` | `0.7` | fallback for requests that send no temperature; the measured runs pass theirs |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | use `HOST=127.0.0.2` if `127.0.0.1:PORT` is already taken |

`scripts/env.sh` holds the pins and these defaults. It also sets the speed settings below, and `serve.sh` prints each one when it starts the server. `DRY_RUN=1 bash scripts/serve.sh` prints the config without starting anything.

| Variable | Value | What it does |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `12.1a` | extension build target for sm_121. Changing it after the first build forces a full rebuild |
| `CUDA_HOME` | `/usr/local/cuda-13.0` | pinned toolkit; setup refuses if `nvcc` resolves elsewhere |
| `MINICPM5_GRAPH` | `1` | whole-forward CUDA graph for the trunk |
| `EXL3_GRAPHS` | `0` | must be `0` with `MINICPM5_GRAPH=1`; the C++ side reads it once, at process start |
| `EXL3_MOE_COOP_MIXEDK` | `1` | MoE kernel path (CoopMK) |
| `EXL3_MOE_COOP_SHARED` | `0` | shared-expert fold; not greedy-identical, so it stays off (see Known limits) |
| `EXL3_MOE_MIXEDK_NOSYNC` | `0` | measured setting |
| `EXL3_MOE_ROW_SILU` | `0` | measured setting |
| `EXL3_DS3_ROUTER_FP32` | `0` | measured setting |
| `EXL3_DSPARK_GRAPH` | `1` | CUDA graph for the drafter round |
| `EXL3_DSPARK_SOLO_STREAM` | `1` | the drafter stands down while two or more streams are active |
| `EXL3_DSPARK_TOPK` | `64` | drafter top-k |
| `EXL3_DSPARK_MAX_VERIFY_ROWS` | `8` | verify width |
| `EXL3_DSPARK_CONF` | `0.5` | drafter confidence threshold; the measured runs use this value |

## Measured speed

tok/s, TabbyAPI, FP16 cache, `MAX_SEQ_LEN=262144`, 300 new tokens, DSpark drafter on. The "all" columns are medians of 12 requests (three short prompts, four repeats each); code and prose are medians of 4. Method, long prompts, concurrency and memory follow.

| Setup | Pack | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|
| `dgx-spark/` | 5.03 bpw | DSpark 4.12 | 127.5 | 190.0 | 105.1 | 112.0 | 138.7 | 96.0 |
| `dgx-spark/` | 2.86 bpw | DSpark 3.17 | 145.7 | 228.3 | 132.4 | 129.0 | 137.9 | 104.0 |

### Method

Single stream, one request at a time, streamed, FP16 cache, `MAX_SEQ_LEN=262144`, 300 new tokens. Short prompts are the three fixed prompts in `bench.py` (code, prose, devops), four repeats each, so each temperature has 12 requests. The headline is the median of the 12 client rates, where the client rate is `completion_tokens / (time of last token - time of first token)`. The server's `usage.completion_tokens_per_sec` is shown as a cross-check. The per-prompt columns are medians of 4.

Long prompts: `bench.py --prompt-tokens 9159 22839 94235`, one request per length and per temperature. Their actual lengths are 12,756, 25,676 and 96,712 tokens. Prefill is prompt tokens over client time to first token. Decode is the client rate.

Order inside each launch: smoke, short prompts at temperature 0, short prompts at temperature 1, then long prompts at temperature 0 and 1. Each long-prompt pass also sends three short requests; they are not in the headline.

The figures come from `scripts/bench.py` and `scripts/bench_concurrency.py` as published in this folder, run unchanged, with a wrapper that started each server with the settings above and sampled the host once per second.

### Short prompts, TabbyAPI, single stream (tok/s)

| Pack | Draft | Temp | All (median of 12) | Code | Prose | Devops | Server counter, all |
|---|---|---|---|---|---|---|---|
| 5.03 bpw | DSpark 4.12, CONF 0.5 | 0 | **127.5** | 190.0 | 105.1 | 127.5 | 124.4 |
| 5.03 bpw | DSpark 4.12, CONF 0.5 | 1 | **112.0** | 138.7 | 96.0 | 113.9 | 109.6 |
| 2.86 bpw | DSpark 3.17, CONF 0.5 | 0 | **145.7** | 228.3 | 132.4 | 145.7 | 142.2 |
| 2.86 bpw | DSpark 3.17, CONF 0.5 | 1 | **129.0** | 137.9 | 104.0 | 131.8 | 126.3 |

### Long prompts, TabbyAPI, one request each (prefill tok/s / decode tok/s)

| Pack | Draft | Temp | 12,756 tokens | 25,676 tokens | 96,712 tokens |
|---|---|---|---|---|---|
| 5.03 bpw | DSpark 4.12, CONF 0.5 | 0 | 3,018 / 80.9 | 2,763 / 69.1 | 1,694 / 42.9 |
| 5.03 bpw | DSpark 4.12, CONF 0.5 | 1 | 3,066 / 93.8 | 2,766 / 76.5 | 1,692 / 44.2 |
| 2.86 bpw | DSpark 3.17, CONF 0.5 | 0 | 3,128 / 125.3 | 2,816 / 105.4 | 1,712 / 48.5 |
| 2.86 bpw | DSpark 3.17, CONF 0.5 | 1 | 3,130 / 118.6 | 2,820 / 104.3 | 1,714 / 52.2 |

### Concurrency, TabbyAPI, `MAX_BATCH_SIZE=4`, temp 0, 300 tokens

Short prompts, median of 3 rounds. Total is all streams together. Per stream is the median per-stream rate. The drafter stands down with two or more streams, so these are non-speculative numbers.

| Pack | Drafter setting | Streams | Total (tok/s) | Per stream (tok/s) |
|---|---|---|---|---|
| 5.03 bpw | 4.12, solo-stream standdown | 2 | 124.9 | 62.9 |
| 5.03 bpw | 4.12, solo-stream standdown | 4 | 175.9 | 44.3 |
| 2.86 bpw | 3.17, solo-stream standdown | 2 | 149.3 | 75.5 |
| 2.86 bpw | 3.17, solo-stream standdown | 4 | 213.6 | 53.9 |

### Memory, TabbyAPI, `MAX_SEQ_LEN=262144`

The GPU shares the 121 GiB pool, so `nvidia-smi` reports no framebuffer. Figures are `MemAvailable` from `/proc/meminfo`, sampled at 1 Hz. Footprint is the pre-launch value minus the lowest value during the run (smoke, short and long prompts). After each stop, `MemAvailable` returned to within 0.1 GiB of its pre-launch value.

| Run | Pack | Draft | Pre-launch (GiB) | Lowest during run (GiB) | Footprint (GiB) |
|---|---|---|---|---|---|
| Single stream | 5.03 bpw | DSpark 4.12 | 119.04 | 96.92 | 22.12 |
| Single stream | 2.86 bpw | DSpark 3.17 | 119.01 | 100.63 | 18.39 |
| 2 and 4 streams, `MAX_BATCH_SIZE=4` | 5.03 bpw | DSpark 4.12 (stands down) | 119.02 | 98.08 | 20.93 |
| 2 and 4 streams, `MAX_BATCH_SIZE=4` | 2.86 bpw | DSpark 3.17 (stands down) | 119.04 | 101.78 | 17.26 |

### Thermal and power, TabbyAPI, 1 Hz telemetry

The graphics clock was locked at 300–2000 MHz for these runs (see System). The 96,712-token prefill took about 57 s. Its window is located from the bench output: completion time minus the client time to first token, to within about 1 s. The guard limits (zone 93 °C, GPU die 86 °C) were never reached.

| Run | Peak z0 / z5 (°C), whole run | Peak GPU die (°C) | Peak power (W) | Peak SM clock (MHz) | 96,712-token prefill: z0 / z5 (°C) | Prefill: die (°C) / power (W) |
|---|---|---|---|---|---|---|
| 5.03 bpw, DSpark 4.12, single stream | 76.5 / 76.5 | 68 | 50.4 | 1976 | 73.4 / 73.4 | 65 / 49.9 |
| 2.86 bpw, DSpark 3.17, single stream | 75.8 / 75.8 | 67 | 50.6 | 1976 | 74.8 / 74.8 | 67 / 50.6 |
| 5.03 bpw, DSpark 4.12, 2 and 4 streams | 67.7 / 63.3 | 58 | 29.2 | 1976 | not run (short prompts) | not run |
| 2.86 bpw, DSpark 3.17, 2 and 4 streams | 65.8 / 62.1 | 57 | 30.9 | 1976 | not run (short prompts) | not run |

`z0` and `z5` are the `thermal_zone0` and `thermal_zone5` sysfs readings. The sensor behind each zone is not verified. The only throttle bit seen was `0x4` (software power cap). It appeared on samples during model load and on idle samples after the stop, never during a bench request.

## Correctness

| Check | Result |
|---|---|
| Checkpoint keys against the fork's expected keys (static check) | PASS on both packs: 52,740 of 52,740 tensors |
| Load and greedy smoke, with the chat answer and no control markers | PASS on both packs |
| `MINICPM5_GRAPH=1` against the eager trunk, greedy 256 tokens | 6 of 6 identical, both packs |
| DSpark on against the trunk-only greedy output | 0 of 6 identical (5.03 bpw); 1 of 6 (2.86 bpw). Near-tie token flips; not diagnosed |
| TabbyAPI smoke: `Paris`, `finish_reason: stop`, no control markers | PASS on the four published DSpark launches |
| Tool-call parsing, JSON or grammar output, quantized KV cache | not measured |

## Known limits

- **Draft-off TabbyAPI figures are not published in this revision.**
- **Two or more streams stand the drafter down.** The 2-stream total for 5.03 bpw (124.9 tok/s) is about the single-stream DSpark rate (127.5 tok/s), not above it.
- **Draft on is not guaranteed to be token-identical to draft off.** Verification batches several positions in one pass. Not measured through TabbyAPI, and the trunk-only comparison above shows near-tie flips.
- **Run-to-run spread is real.** Within one short prompt at temperature 0, the four repeats varied by about 5%: code, 5.03 bpw, 180.6–190.1 tok/s; code, 2.86 bpw, 219.6–228.9 tok/s. Rankings closer than that are not established.
- **Long prompts are one request per length and temperature.** Their rates have no spread.
- **Concurrency rows use short prompts only, 3 rounds.**
- **`EXL3_MOE_COOP_SHARED=1` changes greedy output.** It stays off.
- **Clock lock.** All published runs were under the persistent `-lgc 300,2000` lock. It lowers the load-clock ceiling. No unlocked baseline was measured.
- **`top_p` from `generation_config.json` is not applied** by this recipe. The fallback temperature (0.7) differs from the card's `generation_config.json` (1.0).
- **Not measured:** image input, tool-call parsing, JSON-schema or grammar-constrained output, quantized KV cache.

## Do not

- `pip install exllamav3` or use a stock wheel. The MiniCPM5 code exists only in the pinned fork commit. `bash scripts/setup.sh --check` prints the `exllamav3` path it imported.
- Install TabbyAPI's GPU extras. They replace torch and the fork.
- Set `draft_mode: mtp`. The MiniCPM5 packs have no MTP head. `serve.sh` writes `draft_mode: model`.
- Hand-edit `draft_model_name`. `DRAFT` selects the subfolder, and `serve.sh` links it.
- Raise `MAX_SEQ_LEN` above 262144 on this host without recording a new memory measurement here.
- Stop the server with `fuser -k` or `pkill`. Use `bash scripts/guard.sh stop`, which signals only the PID this recipe wrote.

## Runtime identity

| Component | Pin |
|---|---|
| Target pack | `vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw` @ `433e548162e7f529950a42e30833eec90fec205f`; 2.86 bpw: `vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw` @ `22ae02fe2ebcfc1bef5269c0e53ba1c93dad2449` |
| DSpark drafter | [`vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3`](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3) @ `746b739625c93b9cbd0d5e00ea42eb5e12b0655f`, subfolder `4.12bpw` or `3.17bpw` |
| ExLlamaV3 fork | [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3) @ `105936553aaa3d108fe144a3d4eea1e3286bb775` |
| TabbyAPI | [`vcruz305/tabbyAPI`](https://github.com/vcruz305/tabbyAPI) @ `a2898191eed710b55066d699ce829a976b4b3272` |
| PyTorch and CUDA | torch 2.13.0 (`cu130` wheels), CUDA 13.0 toolkit, `TORCH_CUDA_ARCH_LIST=12.1a` |
| Host | Ubuntu 24.04.5 LTS on aarch64, Python 3.12.3, NVIDIA GB10, 121 GiB unified memory |

### System

Measured on kernel `7.0.0-1019-nvidia`, NVIDIA driver `580.178.04`, GB10 VBIOS `9A.0B.34.00.00`, Secure Boot enabled. Firmware: SoC/GPU `0x02009e0f`, BIOS `5.36_0ACUM028`, embedded controller `0x03000d07`, USB-C PD `0x00000519`.

The graphics clock was locked for the whole measurement with `nvidia-smi -lgc 300,2000`, applied at boot by a systemd unit. The lock lowers the load-clock ceiling. The peak SM clock seen under load was 1976 MHz.

Bring-up: the Python-side import of `torch` took 0.55 s and of the compiled `exllamav3` extension 0.28 s in the measured runs, with no CUDA recompile at the pin. A full `setup.sh` from an empty directory, including the extension build, is not measured on this host.

`SHA256SUMS.*` decide what the pack and drafter must contain. The `.cache/huggingface` lines in those files are download bookkeeping. They are excluded from the check because they record local download times.

## Cards tested on

| Card | Memory | Status |
|---|---|---|
| NVIDIA DGX Spark (GB10) | 121 GiB unified | TabbyAPI measured |

Nothing else has been verified with these scripts.

## Layout

| Path | What |
|---|---|
| `scripts/env.sh` | pins, paths, settings, speed variables, `verify_runtime()` |
| `scripts/setup.sh` | venv, torch pin, fork and TabbyAPI at pinned commits, extension build; `--check` verifies an install |
| `scripts/download_and_verify.sh` | pinned downloads from Hugging Face, `sha256sum -c` against the `SHA256SUMS.*` files; `--all`, `--drafter`, `DRY_RUN=1` |
| `scripts/serve.sh` | writes the TabbyAPI config and starts it detached; `DRY_RUN=1` prints it |
| `scripts/guard.sh` | `status`, `watch` (serving this pack, by PID and model name), `stop` (its own PID only) |
| `scripts/smoke.sh` | one chat request that must answer cleanly |
| `scripts/run.sh` | all stages in order, optional benchmarks |
| `scripts/bench.py` | single-stream speed: client and server rates |
| `scripts/bench_concurrency.py` | N concurrent streams |
| `SHA256SUMS.5.03bpw`, `SHA256SUMS.2.86bpw`, `SHA256SUMS.dspark` | checksums of every payload file, relative to the models directory |
