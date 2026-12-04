# MiniCPM5-15B-A2.5B EXL3 on one 24 GB card

Serves [`vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw`](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw) (or the [2.86 bpw pack](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw)) through TabbyAPI on the [ExLlamaV3 fork](https://github.com/vcruz305/exllamav3), with speculative decode from the companion [DSpark drafter](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3).

Status: measured on one RTX 4090 (24,564 MiB). The tables below are the measured figures for this card. The engine pin is listed under Runtime identity, with one caveat about where the speed runs were made.

## Quick start

Needs a 24 GB NVIDIA card with nothing else heavy on it, Python 3.10+, `git`, `g++`, and the CUDA 12.8 toolkit at `/usr/local/cuda-12.8` (with `bin/nvcc`). About 12 GB free under `RECIPE_HOME`, and about 13 GiB free under `MODELS_DIR` for the 5.03 bpw pack and drafter. Run from this folder:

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
| `MAX_SEQ_LEN` / `CACHE_SIZE` | `262144` / `262144` | measured on this card at this depth; FP16 KV is 28,672 bytes per token |
| `CACHE_MODE` | `FP16` | the only cache type measured |
| `MAX_BATCH_SIZE` | `1` | single-stream figures are taken at 1; use 4 for the concurrency runs |
| `CHUNK_SIZE` | `2048` | prefill chunk |
| `TEMPERATURE` | `0.7` | fallback for requests that send no temperature; the measured runs pass theirs |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | use `HOST=127.0.0.2` when a relay holds `127.0.0.1:PORT` (WSL) |

`scripts/env.sh` holds the pins and these defaults. It also sets the speed settings below, and `serve.sh` prints each one when it starts the server. `DRY_RUN=1 bash scripts/serve.sh` prints the config without starting anything.

| Variable | Value | What it does |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `8.9+PTX` | extension build target for sm_89. Changing it after the first build forces a full rebuild (the first build took 4 min 10 s here) |
| `CUDA_HOME` | `/usr/local/cuda-12.8` | pinned toolkit; setup refuses if `nvcc` resolves elsewhere |
| `MINICPM5_GRAPH` | `1` | whole-forward CUDA graph for the trunk |
| `EXL3_GRAPHS` | `0` | must be `0` with `MINICPM5_GRAPH=1`; the C++ side reads it once, at process start |
| `EXL3_MOE_COOP_MIXEDK` | `1` | MoE kernel path (CoopMK) |
| `EXL3_MOE_COOP_SHARED` | `1` | folds the shared expert into the CoopMK path; changes greedy output (see Known limits) |
| `EXL3_MOE_MIXEDK_NOSYNC` | `0` | measured setting |
| `EXL3_MOE_ROW_SILU` | `0` | measured setting |
| `EXL3_DS3_ROUTER_FP32` | `0` | measured setting |
| `EXL3_DSPARK_GRAPH` | `1` | CUDA graph for the drafter round |
| `EXL3_DSPARK_SOLO_STREAM` | `1` | the drafter stands down while two or more streams are active |
| `EXL3_DSPARK_TOPK` | `64` | drafter top-k |
| `EXL3_DSPARK_MAX_VERIFY_ROWS` | `8` | verify width |
| `EXL3_DSPARK_CONF` | `0.0` | drafter confidence threshold; the measured runs use this value |

## Measured speed

tok/s, TabbyAPI, single stream, FP16 cache, `MAX_SEQ_LEN=262144`, 300 new tokens. The "all" columns are medians of 12 requests (three short prompts, four repeats each); code and prose are medians of 4. Method, long prompts, concurrency and memory follow.

| Setup | Pack | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|
| `rtx-4090/` | 5.03 bpw | DSpark 4.12 | 326.1 | 389.0 | 197.9 | 215.7 | 287.4 | 168.9 |
| `rtx-4090/` | 5.03 bpw | off | 184.1 | 183.8 | 184.6 | 184.3 | 184.8 | 184.1 |
| `rtx-4090/` | 2.86 bpw | DSpark 3.17 | 310.5 | 430.4 | 246.3 | 233.9 | 276.9 | 190.2 |
| `rtx-4090/` | 2.86 bpw | off | 209.7 | 208.7 | 209.9 | 209.9 | 209.9 | 210.3 |

### Method

Single stream, one request at a time, streamed, FP16 cache, `MAX_SEQ_LEN=262144`, 300 new tokens. Short prompts are the three fixed prompts in `bench.py` (code, prose, devops), four repeats each, so each temperature has 12 requests. The headline is the median of the 12 client rates, where the client rate is `completion_tokens / (time of last token - time of first token)`. The server's `usage.completion_tokens_per_sec` is shown as a cross-check. The per-prompt columns are medians of 4.

Long prompts: one request per length and per temperature. Their actual lengths are 12,759, 25,679 and 96,715 tokens (targets were 9,159, 22,839 and 94,235; the prompt builder steps by 200 lines).

These tables were produced by a measurement harness that is not part of this repository. `bench.py` sends the same requests and computes the same client rate, but these exact runs were not produced by it.

### Short prompts, TabbyAPI, single stream (tok/s)

| Pack | Draft | Temp | All (median of 12) | Code | Prose | Devops | Server counter, all |
|---|---|---|---|---|---|---|---|
| 5.03 bpw | DSpark 4.12, CONF 0.0 | 0 | **326.1** | 389.0 | 197.9 | 326.1 | 317.4 |
| 5.03 bpw | DSpark 4.12, CONF 0.0 | 1 | **215.7** | 287.4 | 168.9 | 215.7 | 212.5 |
| 5.03 bpw | draft off | 0 | **184.1** | 183.8 | 184.6 | 183.3 | 183.0 |
| 5.03 bpw | draft off | 1 | **184.3** | 184.8 | 184.1 | 184.2 | 183.6 |
| 2.86 bpw | DSpark 3.17, CONF 0.0 | 0 | **310.5** | 430.4 | 246.3 | 310.5 | 303.6 |
| 2.86 bpw | DSpark 3.17, CONF 0.0 | 1 | **233.9** | 276.9 | 190.2 | 240.8 | 230.3 |
| 2.86 bpw | draft off | 0 | **209.7** | 208.7 | 209.9 | 209.7 | 208.5 |
| 2.86 bpw | draft off | 1 | **209.9** | 209.9 | 210.3 | 209.4 | 209.2 |

### Long prompts, TabbyAPI, one request each (prefill tok/s / decode tok/s)

Prefill is prompt tokens over client time to first token. Decode is the client rate above.

| Pack | Draft | Temp | 12,759 tokens | 25,679 tokens | 96,715 tokens |
|---|---|---|---|---|---|
| 5.03 bpw | DSpark 4.12, CONF 0.0 | 0 | 2,800 / 154.2 | 2,183 / 142.0 | 2,356 / 91.1 |
| 5.03 bpw | DSpark 4.12, CONF 0.0 | 1 | 2,583 / 228.1 | 2,854 / 146.2 | 2,341 / 99.2 |
| 5.03 bpw | draft off | 0 | 2,738 / 171.7 | 3,169 / 159.4 | 2,200 / 112.8 |
| 5.03 bpw | draft off | 1 | 2,593 / 170.1 | 2,991 / 160.7 | 2,331 / 116.2 |
| 2.86 bpw | DSpark 3.17, CONF 0.0 | 0 | 3,023 / 342.1 | 3,045 / 212.4 | 2,254 / 106.1 |
| 2.86 bpw | DSpark 3.17, CONF 0.0 | 1 | 2,858 / 355.5 | 3,051 / 284.2 | 2,335 / 109.9 |
| 2.86 bpw | draft off | 0 | 2,995 / 193.1 | 2,920 / 178.7 | 2,317 / 121.9 |
| 2.86 bpw | draft off | 1 | 3,242 / 195.6 | 2,741 / 179.9 | 2,318 / 123.7 |

### Concurrency, TabbyAPI, `MAX_BATCH_SIZE=4`, temp 0, 300 tokens

Median of 3 rounds. Total is all streams together. Per stream is the median per-stream rate. The drafter stands down with two or more streams, so these are non-speculative numbers.

| Pack | Drafter setting | Streams | Total (tok/s) | Per stream (tok/s) |
|---|---|---|---|---|
| 5.03 bpw | 4.12, solo-stream standdown | 2 | 286.4 | 143.7 |
| 5.03 bpw | 4.12, solo-stream standdown | 4 | 449.7 | 112.8 |
| 2.86 bpw | 3.17, solo-stream standdown | 2 | 334.1 | 167.6 |
| 2.86 bpw | 3.17, solo-stream standdown | 4 | 514.7 | 132.7 |

### Memory, TabbyAPI, `MAX_SEQ_LEN=262144`

Peak whole-device GPU memory from `nvidia-smi` at 1 Hz, including the CUDA context. Memory returned to 86 MiB after each stop.

| Run | Peak (MiB) |
|---|---|
| 5.03 bpw, DSpark on | 19,916 |
| 5.03 bpw, draft off | 18,032 |
| 5.03 bpw, multi-stream run | 19,402 |
| 2.86 bpw, DSpark on | 16,138 |
| 2.86 bpw, draft off | 14,272 |
| 2.86 bpw, multi-stream run | 15,622 |

## Correctness

| Check | Result |
|---|---|
| Checkpoint keys against the fork's expected keys (static check) | PASS on both packs: 52,740 tensors, 0 missing, 0 unused, 0 mismatched |
| Load check: greedy, two prompts, finite logits, a `<think>` block then an answer | PASS on both packs |
| `MINICPM5_GRAPH=1` against the CoopMK path, greedy, 256 tokens, 3 prompts times 2 | 6 of 6 completions identical, both packs |
| `EXL3_MOE_COOP_SHARED=1` with the graph, against the CoopMK path | 2 of 6 identical (5.03 bpw); 1 of 6 identical (2.86 bpw) |
| TabbyAPI smoke: `Paris`, `finish_reason: stop`, no control markers | PASS on all six launches |
| DSpark on against draft off, token by token | not measured on this card |
| Tool-call parsing, JSON or grammar output, quantized KV cache | not measured |

## Known limits

- **`EXL3_MOE_COOP_SHARED=1` changes greedy output.** Only 1 or 2 of 6 completions match the CoopMK path (see Correctness). Set it to `0` for strict CoopMK parity.
- **Draft on is not guaranteed to be token-identical to draft off.** Verification batches several positions in one pass. This was not measured on this card.
- **Long prompts are one request per length and temperature.** Their rates have no spread.
- **Multi-stream numbers are non-speculative.** The drafter stands down while two or more streams run. Concurrent speculative decode was not measured.
- **262,144-token context is close to the card's limit.** Peak is 19,916 MiB with the drafter on, of 24,564 MiB. Anything else on the card reduces the headroom.
- **No run-to-run estimate for the TabbyAPI rows.** The direct-engine runs on this card showed about ±5% between repeats; that is not measured for TabbyAPI.
- **The speed runs were made prior to the final comment-only squash and Embedding.load device-normalization commit in the pinned fork commit.** The speed tables were not re-measured at the pin.
- **The TabbyAPI commit used for the speed runs was not recorded separately.** The install pin is the commit above.
- **Thermal and clock state were not logged** during the runs.
- **`top_p` from `generation_config.json` is not applied** by this recipe. The fallback temperature (0.7) differs from the card's `generation_config.json` (1.0).
- **Not measured:** image input, tool-call parsing, JSON-schema or grammar-constrained output, quantized KV cache.

## Do not

- `pip install exllamav3` or use a stock wheel. The MiniCPM5 code exists only in the pinned fork commit. `bash scripts/setup.sh --check` prints the `exllamav3` path it imported.
- Install TabbyAPI's GPU extras. They replace torch and the fork.
- Set `draft_mode: mtp`. The MiniCPM5 packs have no MTP head. `serve.sh` writes `draft_mode: model`.
- Hand-edit `draft_model_name`. `DRAFT` selects the subfolder, and `serve.sh` links it.
- Raise `MAX_SEQ_LEN` above 262144 on this card without recording a new memory measurement here.
- Stop the server with `fuser -k` or `pkill`. Use `bash scripts/guard.sh stop`, which signals only the PID this recipe wrote.

## Runtime identity

| Component | Pin |
|---|---|
| Target pack | `vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw` @ `433e548162e7f529950a42e30833eec90fec205f`; 2.86 bpw: `vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw` @ `22ae02fe2ebcfc1bef5269c0e53ba1c93dad2449` |
| DSpark drafter | [`vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3`](https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3) @ `746b739625c93b9cbd0d5e00ea42eb5e12b0655f`, subfolder `4.12bpw` or `3.17bpw` |
| ExLlamaV3 fork | [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3) @ `105936553aaa3d108fe144a3d4eea1e3286bb775` |
| TabbyAPI | [`vcruz305/tabbyAPI`](https://github.com/vcruz305/tabbyAPI) @ `a2898191eed710b55066d699ce829a976b4b3272` |
| PyTorch and CUDA | torch 2.10.0 (`cu128` wheels), CUDA 12.8 toolkit |
| Host | Ubuntu 22.04.5 LTS under WSL2, Python 3.10.12, GPU 24,564 MiB |

Bring-up: the first CUDA extension build with `TORCH_CUDA_ARCH_LIST=8.9+PTX` took 4 min 10 s. Later imports of `exllamav3` took 3.4 s. A full `setup.sh` from an empty directory was not timed.

`SHA256SUMS.*` decide what the pack and drafter must contain. The `.cache/huggingface` lines in those files are download bookkeeping. They are excluded from the check because they record local download times.

## Cards tested on

| Card | Memory | Status |
|---|---|---|
| NVIDIA RTX 4090 | 24 GB (24,564 MiB reported) | TabbyAPI measured |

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
