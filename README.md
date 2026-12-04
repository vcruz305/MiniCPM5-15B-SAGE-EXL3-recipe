# MiniCPM5-15B-A2.5B EXL3 serving recipe

Serving recipes for **MiniCPM5-15B-A2.5B** quantized to EXL3 at **5.03 bpw** and **2.86 bpw**, run through TabbyAPI on the ExLlamaV3 fork, with speculative decoding from the companion **DSpark** drafter (**4.12 bpw** or **3.17 bpw**). One folder per setup. Each folder's README holds the numbers measured on that setup.

## Status

| Setup | Folder | Engine | Status |
|---|---|---|---|
| One 24 GB card (RTX 4090) | [`rtx-4090/`](rtx-4090/README.md) | ExLlamaV3 fork + TabbyAPI, DSpark draft | Measured: TabbyAPI single stream, concurrency, long context, memory |
| One DGX Spark (GB10) | [`dgx-spark/`](dgx-spark/README.md) | ExLlamaV3 fork + TabbyAPI, DSpark draft | Measured: TabbyAPI single stream, concurrency, long context, memory |

## Required repositories and model links

| Item | Link | Pin |
|---|---|---|
| Target pack, 5.03 bpw | <https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw> | revision `433e548162e7f529950a42e30833eec90fec205f` |
| Target pack, 2.86 bpw | <https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw> | revision `22ae02fe2ebcfc1bef5269c0e53ba1c93dad2449` |
| DSpark drafter (subfolders `4.12bpw/`, `3.17bpw/`) | <https://huggingface.co/vcruz305/MiniCPM5-15B-A2.5B-DSpark-SAGE-REXL3> | revision `746b739625c93b9cbd0d5e00ea42eb5e12b0655f` |
| ExLlamaV3 fork (MiniCPM5 MoE and DSpark path) | <https://github.com/vcruz305/exllamav3> | commit `105936553aaa3d108fe144a3d4eea1e3286bb775` |
| TabbyAPI fork | <https://github.com/vcruz305/tabbyAPI> | commit `a2898191eed710b55066d699ce829a976b4b3272` |

## Quick start

Pick the folder for your hardware and run from inside it:

```bash
cd rtx-4090        # or dgx-spark
bash scripts/run.sh
```

`run.sh` runs setup, download and verify, serve, wait for the endpoint, and a smoke test. Options are environment variables:

```bash
QUANT=2.86bpw bash scripts/run.sh          # 2.86 bpw pack (default 5.03bpw)
DRAFT=off bash scripts/run.sh              # target only, no drafter
DRAFT=3.17bpw bash scripts/run.sh          # explicit drafter (default auto: 4.12 with 5.03, 3.17 with 2.86)
RUN_BENCH=1 bash scripts/run.sh            # also runs bench.py (and bench_concurrency.py with MAX_BATCH_SIZE>=4)
```

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. On WSL, when a service on the Windows side already holds `127.0.0.1:8000`, run with `HOST=127.0.0.2`.

## Packs and drafter

| Artifact | Bits | Size | Quality against the source checkpoint (model card) |
|---|---|---|---|
| `MiniCPM5-15B-A2.5B-SAGE-REXL3-5.03bpw` | 5.03 | 9.30 GiB (9.99 GB) device-resident; 9,994,547,924 bytes on disk in 2 shards | top-1 agreement 97.07%, mean KLD 0.0053 |
| `MiniCPM5-15B-A2.5B-SAGE-REXL3-2.86bpw` | 2.86 | 5.58 GiB (5.99 GB) device-resident; 5,994,631,956 bytes on disk in 1 shard | top-1 agreement 92.87%, mean KLD 0.0341 |
| DSpark drafter `4.12bpw/` | 4.12 | 320,389,778 bytes (305.5 MiB) | not reported on the card |
| DSpark drafter `3.17bpw/` | 3.17 | 277,791,314 bytes (264.9 MiB) | not reported on the card |

The quality columns are copied from the Hugging Face model cards (greedy top-1 agreement and mean forward KL against `openbmb/MiniCPM5-15B-A2.5B`). This recipe did not measure them.

## Measured speed

tok/s. Short prompts, single stream, TabbyAPI, FP16 cache, 300 new tokens. The "all" columns are medians of 12 requests (three prompts, four repeats each); code and prose are medians of 4. Long prompts, memory and per-prompt detail are in each folder. `dgx-spark/` rows are DSpark on; its draft-off figures are not published in this revision.

| Setup | Pack | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|
| `rtx-4090/` | 5.03 bpw | DSpark 4.12 | 326.1 | 389.0 | 197.9 | 215.7 | 287.4 | 168.9 |
| `rtx-4090/` | 5.03 bpw | off | 184.1 | 183.8 | 184.6 | 184.3 | 184.8 | 184.1 |
| `rtx-4090/` | 2.86 bpw | DSpark 3.17 | 310.5 | 430.4 | 246.3 | 233.9 | 276.9 | 190.2 |
| `rtx-4090/` | 2.86 bpw | off | 209.7 | 208.7 | 209.9 | 209.9 | 209.9 | 210.3 |
| `dgx-spark/` | 5.03 bpw | DSpark 4.12 | 127.5 | 190.0 | 105.1 | 112.0 | 138.7 | 96.0 |
| `dgx-spark/` | 2.86 bpw | DSpark 3.17 | 145.7 | 228.3 | 132.4 | 129.0 | 137.9 | 104.0 |

### Multi-stream concurrency

`MAX_BATCH_SIZE=4`, temp 0, 300 tokens, median of 3 rounds. The drafter stands down with two or more streams, so these rows are non-speculative.

| Setup | Pack | Streams | Total (tok/s) | Per stream (tok/s) |
|---|---|---|---|---|
| `rtx-4090/` | 5.03 bpw | 2 | 286.4 | 143.7 |
| `rtx-4090/` | 5.03 bpw | 4 | 449.7 | 112.8 |
| `rtx-4090/` | 2.86 bpw | 2 | 334.1 | 167.6 |
| `rtx-4090/` | 2.86 bpw | 4 | 514.7 | 132.7 |
| `dgx-spark/` | 5.03 bpw | 2 | 124.9 | 62.9 |
| `dgx-spark/` | 5.03 bpw | 4 | 175.9 | 44.3 |
| `dgx-spark/` | 2.86 bpw | 2 | 149.3 | 75.5 |
| `dgx-spark/` | 2.86 bpw | 4 | 213.6 | 53.9 |

Full tables, methods and caveats are in each folder's README.

## Cards tested on

| Card | Memory | Folder | Status |
|---|---|---|---|
| NVIDIA RTX 4090 | 24 GB (24,564 MiB reported) | `rtx-4090/` | TabbyAPI measured |
| NVIDIA DGX Spark (GB10) | 121 GiB unified | `dgx-spark/` | TabbyAPI measured |

Nothing else has been verified.

## Credits and license

- Pack, ExLlamaV3 fork changes and TabbyAPI fork: Victor Cruz.
- ExLlamaV3 and TabbyAPI: their upstream authors.
- Recipe scripts and documentation: MIT.

## Layout

| Path | What |
|---|---|
| `rtx-4090/` | scripts, `SHA256SUMS.5.03bpw`, `SHA256SUMS.2.86bpw`, `SHA256SUMS.dspark`, and the README for a single 24 GB card |
| `dgx-spark/` | the same for one DGX Spark |
| `LICENSE` | MIT |
