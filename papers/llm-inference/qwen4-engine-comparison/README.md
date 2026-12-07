# Single-GPU inference of a 35B-A3B hybrid mixture-of-experts model: Strata, Basalt and llama.cpp compared on identical weights

*Measured 7 December 2026.*

> **Abstract.** We measure single-stream decode and prefill throughput of three inference engines serving the same 4-bit
> (Q4_K_M) GGUF of an uncensored Qwen4-35B-A3B fine-tune on one 16 GB consumer GPU at a 262,144-token context. The
> engines are Strata, its fork Basalt, and llama.cpp; in Strata and Basalt, experts that do not fit in VRAM are held in
> host RAM. With multi-token-prediction (MTP) drafting from the same in-file draft layer, Basalt decodes at 159.6 tok/s
> versus 121.2 tok/s for Strata (+32%) on a short-prompt prose task, and prefills a 5.6K-token prompt at 4,206 versus
> 2,970 tok/s (+42%). Without MTP drafting Basalt still leads, 109.2 versus 101.8 tok/s, so the engine is faster
> independent of the drafter. Basalt gains more from drafting (×1.30–1.51) than Strata (×1.09–1.25), despite a lower
> median draft acceptance (64% vs 71%). llama.cpp, which runs off-GPU experts on the CPU, reaches 36–39 tok/s decode and
> at most 1,115 tok/s prefill.

## 1. Setup

### 1.1 Model

All runs use one file: `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` from
[OpenUncensored](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF), an uncensored fine-tune of
Qwen4-35B-A3B. The architecture is `qwen4exp`: 40 blocks, hidden size 2048, 256 routed experts per MoE layer
(512-wide feed-forward) plus a shared expert. It mixes linear-attention and full-attention blocks and has
hyper-connections (4 streams) and a per-layer n-gram embedding table. A 41st block is a next-token MTP draft layer.
The file is 36 GB. Of that, the routed experts are 20.0 GB (Q4_K gate/up, Q6_K down) and the n-gram table 14.1 GB (Q5_0).
Each engine got the same weights, repacked only where its format requires it (§1.3).

### 1.2 Hardware and software

**Table 1.** Test system.

| | |
| --- | --- |
| GPU | 1 × NVIDIA GeForce RTX 5060 Ti 16 GB (Blackwell, sm_120), 180 W limit, PCIe 5.0 ×8, measured 25.5 GB/s host→device |
| CPU | Intel Core i5-12600K, 6P + 4E cores / 16 threads, AVX-2 (no AVX-512) |
| RAM | 64 GB (62 GiB usable) |
| Storage | RAID-0 of 2 × Samsung 990 EVO Plus 4 TB NVMe |
| OS / driver | AlmaLinux 10.2, kernel 6.12.0; NVIDIA driver 620.70.06; CUDA 13.2 |

Only one GPU ran the model. A second identical GPU in the system held unrelated workloads throughout and was not used.

### 1.3 Engines and configurations

**Table 2.** Engine builds and settings. Shared by all runs: one GPU, 262,144-token context, 8-bit KV cache, one request slot.

| Engine | Build | Model input | Settings |
| --- | --- | --- | --- |
| [Strata](https://github.com/Niko1221/Strata) | 0.1.73 (PR #7790, CUDA 13) | Native pack built from the GGUF; experts streamed from host RAM | `--kv int8 --expert-cache auto --prefill auto`; MTP: `--spec 2 --spec-min-p 0.5` + MTP layer; no-MTP: `--spec 2` without MTP layer |
| [Basalt](https://github.com/jesdga95/basalt) | `94498041`, built with `-DBASALT_MODELS=qwen4exp`, CUDA 13.2 | `.basalt` pack converted from the GGUF (`--compat-bf16`); MTP layer converted separately (§1.4) | `--kv int8 --ple-io ram`; MTP: `--drafter mtp` (default window 8); no-MTP: `--spec 0` |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) | v1.1.1 (`1579b025`), `GGML_CUDA=ON`, sm_120 | The GGUF directly | `-fa on -ctk q8_0 -ctv q8_0 --fit on -t 6`; run with default mmap loading and with `--load-mode none` |

Strata does not start this model with drafting disabled (`--spec` must be ≥ 2), so its no-MTP run omits the MTP layer
and keeps only prompt-lookup (suffix) drafting. On this workload that drafting accepted 161 of 347 drafts over 20
requests, each draft covering at most two tokens. We treat it as approximately undrafted. llama.cpp v1.1.1 has no MTP
path for `qwen4exp`, so it was run without drafting only.

### 1.4 Supplying Basalt's draft layer

Basalt's GGUF converter drops the GGUF's draft block. Basalt's other source for a draft layer is a set of BF16 tensors
in the upstream checkpoint's layout, read at the Flash-Next widths that are hard-coded in Basalt (2560 / 640 / 512
experts). To keep the comparison on identical weights, we made those tensors from block 40 of the same GGUF
([`scripts/gguf-mtp-to-basalt.py`](scripts/gguf-mtp-to-basalt.py)). The 30 GGUF tensors were dequantized and turned
back into the 31 checkpoint tensors by reversing llama.cpp's converter:

- split the merged `eh_proj` into `fc_embedding | fc_hidden`;
- split the hyper-connection `down_inject` tensors back into the low-rank and inject parts (256 + 4 rows);
- join the indexer's query and key projections back into one;
- fuse the expert gate and up projections, gate first;
- subtract the +1 that the converter adds to zero-centred RMSNorm gains.

The pack was then built with the converter's widths set to the model's (2048 / 512 / 256;
[`scripts/basalt-convert-qwen4-mtp.py`](scripts/basalt-convert-qwen4-mtp.py)) and with Basalt's shipped Qwen4 draft
vocabulary of 106,056 tokens. As usual for Basalt, the draft layer's experts were rounded to Q2_0.

### 1.5 Workload and metrics

Requests go to each engine's OpenAI-compatible chat endpoint, streamed, one at a time, at temperature 0.7
([`scripts/bench.py`](scripts/bench.py)). Every prompt starts with a random nonce, so prompt caches cannot hit.
llama.cpp reused a 13-token chat-template prefix, which is negligible. There are four tests, each run 5 times:

- (a) ~750-token prompt, 128 tokens out, prose task;
- (b) the same with a code task;
- (c) ~750 tokens, 512 out, prose;
- (d) ~5,640 tokens, 128 out, prose.

Decode throughput is (generated − 1) / (time of last token − time of first token). Prefill throughput is
prompt tokens / time to first token (TTFT). Generated tokens include the model's reasoning tokens. We report medians and
the min–max range over the 5 runs. Draft acceptance is read from each engine's log for the same 20 requests.

## 2. Results

![Figure 1: decode throughput](figures/fig1-decode.svg)

**Figure 1.** Decode throughput, test (a). Bars are the median of 5 runs; whiskers span min–max. The two llama.cpp
rows differ only in how weights are loaded.

![Figure 2: prefill throughput](figures/fig2-prefill.svg)

**Figure 2.** Prefill throughput, test (d). Median of 5 runs; whiskers span min–max. Prefill does not depend on the
drafter: within each engine the two drafting modes agree to within 1.2%.

**Table 3.** All measurements. Decode in tok/s, median (min–max) of 5 runs. Prefill and TTFT are from test (d).

| Engine · drafting | (a) prose, 128 | (b) code, 128 | (c) prose, 512 | (d) 5.6K prompt, 128 | Prefill (d), tok/s | TTFT (d), s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Basalt · MTP | 159.6 (140.1–167.5) | 159.1 (132.8–164.3) | 142.4 (132.8–146.5) | 154.9 (143.3–160.6) | 4,206 | 1.34 |
| Strata · MTP | 121.2 (116.2–127.2) | 122.6 (110.1–129.9) | 109.4 (106.3–110.4) | 116.0 (101.6–122.8) | 2,970 | 1.90 |
| Basalt · none | 109.2 (105.0–109.9) | 105.4 (95.7–106.4) | 109.2 (105.9–109.6) | 107.5 (105.0–108.7) | 4,215 | 1.34 |
| Strata · lookup only | 101.8 (87.3–105.2) | 98.2 (96.3–104.8) | 100.5 (96.8–103.2) | 100.2 (99.0–103.6) | 3,007 | 1.88 |
| llama.cpp · none | 38.2 (37.3–38.5) | 38.7 (38.5–39.2) | 37.4 (36.3–37.7) | 35.9 (34.5–37.7) | 1,115 | 5.06 |
| llama.cpp · none, mmap | 37.6 (36.6–38.2) | 37.7 (37.3–38.6) | 37.5 (35.2–37.8) | 36.6 (35.9–37.1) | 557 | 10.13 |

**Table 4.** Effect of MTP drafting: decode with MTP ÷ decode without, per test, and draft statistics over the 20 requests.

| Engine | (a) | (b) | (c) | (d) | Draft acceptance, median (range) | Draft window |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Strata | ×1.19 | ×1.25 | ×1.09 | ×1.16 | 71% (65–85%) | ≤ 2 tokens |
| Basalt | ×1.46 | ×1.51 | ×1.30 | ×1.44 | 64% (58–77%) | ≤ 8 tokens; median 1.8 tokens kept per window |

**Table 5.** Where the weights sat at steady state (from engine logs and `nvidia-smi`).

| Engine | VRAM | Host RAM |
| --- | ---: | --- |
| Strata | 15.1 GB | ~26 GB (experts not cached on the GPU, n-gram table) |
| Basalt | 14.0 GB | 6.4 GB experts + 13.1 GB n-gram table; GPU expert-cache hit rate 95–99.6%, 0.3–5% of routed experts over PCIe |
| llama.cpp | 14.8 GB | The rest of the experts, computed on the CPU (`--fit` placement) |

Per-run data: [`data/`](data/). Figures are regenerated with [`scripts/make-figures.py`](scripts/make-figures.py).

## 3. Discussion

**Engine vs. drafter.** Without MTP drafting, Basalt leads Strata by 7–9% on decode (Table 3). At 5,640 tokens it
prefills 40% faster, and on ~750-token prompts about 70% faster. So the prefill gap is a property of the engine, not of
drafting. With MTP the decode gap widens to 30–34%. Basalt's drafter is accepted less often than Strata's, but each
verification window is longer (up to 8 tokens against 2). So each verification step can commit more tokens, and Basalt
gains more from drafting (×1.30–1.51 against ×1.09–1.25).

**Draft acceptance.** Basalt's 64% median acceptance is a lower bound on what its drafter can do here. Its draft layer
went through two rounds of quantization (Q4_K/Q6_K in the GGUF, then Q2_0 experts in the pack) and was rebuilt by
reversing a converter, not loaded from source weights. Basalt's published packs use a self-distilled draft layer and an
optional block drafter (DFlash 2); neither was used here.

**CPU-resident experts.** llama.cpp's 36–39 tok/s is bound by computing the experts that do not fit on the GPU on a
6-performance-core AVX-2 CPU. Strata and Basalt keep most active experts in a GPU cache and move them over PCIe on a
miss. Loading without mmap doubled llama.cpp's prefill and left decode unchanged.

## 4. Limitations

- One model, one quantization, one GPU, single-stream requests. Multi-GPU and concurrent-request throughput were not measured.
- Prompts were at most 5.6K tokens, although every engine was configured for 262K. Long-context behaviour is untested.
- Output quality was not compared: no perplexity, KL divergence or refusal-rate measurements. One Basalt response was
  checked by hand for coherence.
- Strata's no-MTP condition keeps prompt-lookup drafting (§1.3), so it slightly overstates Strata's undrafted speed.
- llama.cpp was not tuned beyond `--fit` and the load mode: no sweep of threads or of how many layers keep experts on the CPU.
- Basalt logged that its device-planned MoE tail was disabled for Q4_K experts, and its n-gram table could not be
  memory-locked (default 8 MiB `ulimit -l`). Both may cost it speed relative to its supported configurations.
- Five runs per cell; whiskers show min–max, not a confidence interval.

## Contents

| Path | What |
| --- | --- |
| `data/*.json` | Per-run results for each engine configuration (prompt tokens, TTFT, prefill and decode tok/s) |
| `figures/` | Figures 1–2 (SVG) |
| `scripts/bench.py` | The benchmark client (OpenAI-compatible streaming endpoint) |
| `scripts/gguf-mtp-to-basalt.py` | Rebuilds a Basalt `--mtp-source` directory from a qwen4exp GGUF's next-n block |
| `scripts/basalt-convert-qwen4-mtp.py` | Runs Basalt's converter with the draft-layer widths set to Qwen4-35B-A3B's |
| `scripts/make-figures.py` | Draws the figures from `data/` |

## References

1. OpenUncensored, [Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF).
2. Strata, [github.com/Niko1221/Strata](https://github.com/Niko1221/Strata).
3. Basalt, [github.com/jesdga95/basalt](https://github.com/jesdga95/basalt); [Qwen4-35B-A3B notes](https://github.com/jesdga95/basalt/blob/main/docs/models/qwen4-35b-a3b.md).
4. llama.cpp, [release v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1).
