# qwen4-tensor-g6

Pure-C native **Google Pixel 11 Tensor G6 NPU** runtime and OpenAI-compatible server for **Qwen4-35B-A3B** (35B total / 3B active MoE, 2-bit FreeTPU experts + 4-bit dense/KV + two speculative drafters: DFlash2, up to 8 words per pass, and Qwen4's own MTP drafter).

Zero Python at runtime. All neural-network compute runs on the **Tensor G6 NPU** (30 DeltaNet layers + FreeTPU 2-bit experts chained via `dnex`, 11 sparse-pool Attention layers + pool selection + KV gather chained via single-submit `atchain` + `skip-WK1`, N-gram block `ple`, head mixer, 2-bit output head, word pick, L40 MTP drafter and the DFlash2 block drafter).

## New on December 31, 2026

- **Block drafter (DFlash2):** guesses 7 words at once, Qwen4 checks them in one pass of up to 8 words, on the NPU. Passes get shorter (4 or 2 words) when guesses miss, and the engine goes back to Qwen4's own drafter when too few land. Off: `QWEN_DFLASH=0`. The way of before for one request: `"exact": true`.
- **Needs two new folders of the model download:** `npu_ops/` and `w8/` (375 MB). Run the `hf download` line below again, it only fetches what is new.
- **Saved reads:** the read beginning of a long system text (OpenCode and similar) is kept in `state/` (the last 4, up to about 200 MB each, none if less than 3 GB are free), so a restart goes on in seconds. Off: `QWEN_KEEP=0`. Deleting the folder is harmless.
- **Faster storage:** Android's own read boost while writing, if the phone has that switch. Off: `QWEN_BOOST=0`.
- **Context:** 128k is the default on 16 GB phones now.

## Model Weights (Hugging Face)

Download the pre-packed Stage 3 self-distilled Tensor G6 model bundle here:
- **Hugging Face:** [`xThr45hx/Qwen4-35B-A3B-Tensor_G6`](https://huggingface.co/xThr45hx/Qwen4-35B-A3B-Tensor_G6)

## Credits

- **Author:** `xThr45hx`
- **FreeTPU (Apache-2.0):** Credit to **FreeTPU** ([freesilicon/freetpu](https://github.com/freesilicon/freetpu)) for the clean-room bare-metal Tensor G6 ISA, MXU/RV64 compiler workflow, and the FreeTPU 2-bit expert tile layout (`order=2`, `794,624 B/slot`, `q4_ft_pack.h`, `q4x_to_ft.c`, `sp_ft_exm2_loop`, `sp_ft_exp16`, `sp_dn_ftex_live`, `sp_at_chain_*`).
- **Block drafter (Apache-2.0):** [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) by Inco AI, trained further from [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) by RadixArk; method and reference code [z-lab/dflash](https://github.com/z-lab/dflash) (MIT). License, changes and citations are in `w8/flash/` of the model download. The makers of the drafter have nothing to do with this version.
- **Base Runtime:** Links `libnpu_g6` from [`xThr45hx-npu/pixel-tensor-npu`](https://github.com/xThr45hx-npu/pixel-tensor-npu).
- **Base Model:** Qwen4-35B-A3B (Alibaba Qwen team).

## Performance (Pixel 11 Pro XL, 16 GB, Tensor G6 NPU)

200 words each, average of four rounds, 128 experts per layer, 128k context, temperature 1.0:

| Test | Before (only Qwen4's own drafter) | **Now** | Words per pass | Guesses kept |
|---|---|---|---|---|
| Maths | 22.9 tok/s | **40.4 tok/s** (34.2 to 44.9) | 4.9 | 82 to 89 % |
| Program | 20.5 tok/s | **30.8 tok/s** (23.7 to 39.1) | 3.9 | 68 to 86 % |
| Bug fix, explained | 21.1 tok/s | **23.0 tok/s** (19.8 to 27.4) | 2.3 | 69 to 76 % |
| Story | 18.6 tok/s | **18.2 tok/s** (17.2 to 18.8) | 1.6 | 50 to 57 % |

On a warm phone, in real work with long chats: **14.7 tok/s**.

How it was measured, a warm phone and smaller settings: see the [model page](https://huggingface.co/xThr45hx/Qwen4-35B-A3B-Tensor_G6#performance).

**21.5-minute continuous battery endurance (version of December 27, before the block drafter):**
- `21,022 tokens` nonstop in `21m 28.9s` → **`16.3 tok/s`** sustained average (`86.2%` drafter accept, `0` crashes)
- Battery plateaued at **`42.2 °C`** (`+0.5 °C` over final 9 min); NPU clock settled at **`467 MHz`** equilibrium
- Whole-phone power (including display + browser + Android + NPU + UFS): **`5.06 W`** (`~0.31–0.34 J/token`)

## Build & Run (Termux on rooted Pixel 11)

```sh
# 1. Build libnpu_g6 (Tensor G6 runtime core)
git clone https://github.com/xThr45hx-npu/pixel-tensor-npu.git
make -C pixel-tensor-npu/core

# 2. Clone and build qwen4-tensor-g6
git clone https://github.com/xThr45hx-npu/qwen4-tensor-g6.git
cd qwen4-tensor-g6
./build.sh

# 3. Download the Tensor G6 model files (~21.8 GB)
hf download xThr45hx/Qwen4-35B-A3B-Tensor_G6 --local-dir ./model

# 4. Launch browser chat UI + OpenAI API (http://127.0.0.1:8106/)
./web/qwen-web
```

### OpenAI API & Tool Calling
`q4serve` exposes `/v1/chat/completions`, `/v1/models`, and `/health` with SSE streaming, `reasoning_effort` (`off`, `low`, `high`, `xhigh`), native OpenAI `tools` / `tool_calls`, and automatic KV/DeltaNet snapshot caching for system prompts & tool schemas.

### Optional Overrides
```sh
QWEN_CTX=32768 QWEN_SLOTS=64 ./web/qwen-web  # Less memory
QWEN_DFLASH=0 ./web/qwen-web                 # Without the block drafter
QWEN_LOG=use.csv ./web/qwen-web              # One line of numbers per answer (speed, words per pass, temperature), no text
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
