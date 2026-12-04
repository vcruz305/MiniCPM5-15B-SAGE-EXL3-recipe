# MiniCPM5-15B-A2.5B EXL3 on one DGX Spark

Serves [`vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw`](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw) (or the [2.86 bpw pack](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw)) through TabbyAPI on the [ExLlamaV3 fork](https://github.com/vcruz305/exllamav3), with speculative decode from the companion [DSpark drafter](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3).

Status: **direct engine measured; TabbyAPI full-context pending.** Every TabbyAPI row below (temperature 0 and 1, prefill, multi-stream, memory at full context) is marked **Pending TabbyAPI validation**. No TabbyAPI figure is quoted for this host.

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
| `MAX_SEQ_LEN` / `CACHE_SIZE` | `262144` / `262144` | FP16 KV is 28,672 bytes per token. Memory at this depth is pending TabbyAPI validation on this host |
| `CACHE_MODE` | `FP16` | the only cache type measured |
| `MAX_BATCH_SIZE` | `1` | single-stream figures are taken at 1 |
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
| `EXL3_MOE_COOP_SHARED` | `0` | shared-expert fold; not greedy-identical, and no consistent gain on this host (see Known limits) |
| `EXL3_MOE_MIXEDK_NOSYNC` | `0` | measured setting |
| `EXL3_MOE_ROW_SILU` | `0` | measured setting |
| `EXL3_DS3_ROUTER_FP32` | `0` | measured setting |
| `EXL3_DSPARK_GRAPH` | `1` | CUDA graph for the drafter round |
| `EXL3_DSPARK_SOLO_STREAM` | `1` | the drafter stands down while two or more streams are active |
| `EXL3_DSPARK_TOPK` | `64` | drafter top-k |
| `EXL3_DSPARK_MAX_VERIFY_ROWS` | `8` | verify width |
| `EXL3_DSPARK_CONF` | `0.5` | drafter confidence threshold; the measured runs use this value |

## Measured speed

Direct engine, not TabbyAPI. tok/s, decode only, this folder's default settings. Draft-off rows are two runs; DSpark rows are one run each.

### Method

Direct engine: no HTTP server. Greedy decoding, 256 new tokens, three fixed prompts (code, prose, devops), two repeats each after a warm-up, phase timers off. Decode rate is completion tokens divided by (generate time minus prefill time). Each per-prompt number is the median of its two repeats, and the table's figure is the mean of the three per-prompt medians. The benchmark harness is not part of this repository.

### Draft off (tok/s)

| Pack | Setting | Run 1 | Run 2 | Completions identical to the eager trunk |
|---|---|---|---|---|
| 5.03 bpw | `MINICPM5_GRAPH=1` (this folder's default) | **91.1** | **91.6** | 6 of 6 |
| 2.86 bpw | `MINICPM5_GRAPH=1` (this folder's default) | **111.5** | **111.1** | 6 of 6 |

Run-to-run noise is about ±5%. Rates closer than that are not established.

### DSpark, confidence 0.5, top-k 64, verify width 8, solo stream (tok/s, mean of prompt medians)

| Pack / drafter | Decode | Code | Devops | Prose |
|---|---|---|---|---|
| 5.03 bpw / 4.12 (this folder's default) | **145.6** | 184.2 | 141.3 | 111.3 |
| 2.86 bpw / 3.17 (this folder's default) | **173.5** | 218.2 | 163.7 | 138.6 |

### TabbyAPI (Pending TabbyAPI validation)

| Row | Status |
|---|---|
| Short prompts, temperature 0, median of 12, draft on and off | Pending TabbyAPI validation |
| Short prompts, temperature 1, median of 12, draft on and off | Pending TabbyAPI validation |
| Long prompts, prefill and decode, 12,759 / 25,679 / 96,715 tokens | Pending TabbyAPI validation |
| Concurrency, 2 and 4 streams (drafter stands down) | Pending TabbyAPI validation |
| Memory at `MAX_SEQ_LEN=262144` (`MemAvailable`, swap) | Pending TabbyAPI validation |

## Correctness

| Check | Result |
|---|---|
| Checkpoint keys against the fork's expected keys (static check) | PASS on both packs: 52,740 of 52,740 tensors |
| Load and greedy smoke, with the chat answer and no control markers | PASS on both packs |
| `ROUTER_FP32`, `ROW_SILU`, `MIXEDK` variants against the baseline, 16 greedy steps | Tokens identical in every variant |
| DSpark off, on with top-k 64, on with top-k 0; 3 prompts × 128 tokens | No leaked markers in any mode |
| `MINICPM5_GRAPH=1` against the eager trunk, greedy 256 tokens | 6 of 6 identical, both packs |
| `EXL3_MOE_COOP_SHARED=1` against the eager trunk | 0 of 6 identical, both packs |
| Default DSpark (`EXL3_DSPARK_GRAPH=1`) against built-in-graph DSpark | 6 of 6 identical, both packs |
| DSpark on against the trunk-only greedy output | 0 of 6 identical (5.03 bpw); 1 of 6 (2.86 bpw). Near-tie token flips; not diagnosed |
| Tool-call parsing, JSON or grammar output, quantized KV cache | not measured |

## Known limits

- **TabbyAPI validation is pending.** Temperature 0 and 1, prefill, multi-stream and full-context memory are not measured through the server on this host (see the table above).
- **Full-context memory is not measured on this host.** `MAX_SEQ_LEN=262144` is this folder's default, but memory at that depth has not been recorded here. If the host carries other work, lower `MAX_SEQ_LEN` before starting.
- **Draft on is not greedy-identical to draft off** (see Correctness). The cause is not diagnosed.
- **`EXL3_MOE_COOP_SHARED=1` is not greedy-identical** and gives no consistent gain on this host. It stays off.
- **Direct-engine figures are decode-only.** Prefill and time to first token are not in the table, and the harness is not in this repository.
- **The speed runs were made prior to the final comment-only squash and Embedding.load device-normalization commit in the pinned fork commit.** The speed tables were not re-measured at the pin.
- **The TabbyAPI commit used for the Spark runs was not recorded separately.** The install pin is the commit above.
- **Host thermal and clock state were not logged.**
- **Not measured:** image input, tool-call parsing, JSON-schema or grammar output, quantized KV cache. `top_p` from `generation_config.json` is not applied by this recipe.

## Do not

- `pip install exllamav3` or use a stock wheel. The MiniCPM5 code exists only in the pinned fork commit. `bash scripts/setup.sh --check` prints the `exllamav3` path it imported.
- Install TabbyAPI's GPU extras. They replace torch and the fork.
- Set `draft_mode: mtp`. The MiniCPM5 packs have no MTP head. `serve.sh` writes `draft_mode: model`.
- Hand-edit `draft_model_name`. `DRAFT` selects the subfolder, and `serve.sh` links it.
- Raise `MAX_SEQ_LEN` above 262144 on this host before a memory measurement is recorded here.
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

Bring-up: the Python-side import of `exllamav3` took 0.75 s in the measured runs. A full `setup.sh` from an empty directory, including the extension build, is not measured on this host.

`SHA256SUMS.*` decide what the pack and drafter must contain. The `.cache/huggingface` lines in those files are download bookkeeping. They are excluded from the check because they record local download times.

## Cards tested on

| Card | Memory | Status |
|---|---|---|
| NVIDIA DGX Spark (GB10) | 121 GiB unified | Direct engine measured; TabbyAPI pending |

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
