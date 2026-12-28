# qwen4-tensor-g6

Pure-C native **Google Pixel 11 Tensor G6 NPU** runtime and OpenAI-compatible server for **Qwen4-35B-A3B** (35B total / 3B active MoE, 2-bit FreeTPU experts + 4-bit dense/KV + speculative MTP drafter).

Zero Python at runtime. All neural-network compute runs on the **Tensor G6 NPU** (30 DeltaNet layers + FreeTPU 2-bit experts chained via `dnex`, 11 sparse-pool Attention layers + pool selection + KV gather chained via single-submit `atchain` + `skip-WK1`, N-gram block `ple`, head mixer, 2-bit output head, and L40 MTP drafter).

## Model Weights (Hugging Face)

Download the pre-packed Stage 3 self-distilled Tensor G6 model bundle here:
- **Hugging Face:** [`xThr45hx/Qwen4-35B-A3B-Tensor_G6`](https://huggingface.co/xThr45hx/Qwen4-35B-A3B-Tensor_G6)

## Credits

- **Author:** `xThr45hx`
- **FreeTPU (Apache-2.0):** Credit to **FreeTPU** ([freesilicon/freetpu](https://github.com/freesilicon/freetpu)) for the clean-room bare-metal Tensor G6 ISA, MXU/RV64 compiler workflow, and the FreeTPU 2-bit expert tile layout (`order=2`, `794,624 B/slot`, `q4_ft_pack.h`, `q4x_to_ft.c`, `sp_ft_exm2_loop`, `sp_ft_exp16`, `sp_dn_ftex_live`, `sp_at_chain_*`).
- **Base Runtime:** Links `libnpu_g6` from [`xThr45hx-npu/pixel-tensor-npu`](https://github.com/xThr45hx-npu/pixel-tensor-npu).
- **Base Model:** Qwen4-35B-A3B (Alibaba Qwen team).

## Performance (Pixel 11 Pro XL, 16 GB, Tensor G6 NPU)

All numbers are from one phone, a Pixel 11 Pro XL with 16 GB. The rows with 64 and 48 slots are the same phone with smaller settings, one short run each (142 and 160 tokens).

On a phone with less than 14 GB of RAM the engine picks a smaller context and fewer slots by itself (`MemTotal` / `MemAvailable`). **That is not tested on such a phone yet.** Same model files either way.

| Settings | Slots and context | RAM Held | Load Time | Decode Speed | Drafter Accept |
|---|---|---|---|---|---|
| **Default** | `128–152` slots, `73,720` ctx (`131k` opt.) | `~6.2 GB` | `1.5–4.2 s` | **`20.2 – 24.1 tok/s`** | **`70 – 86%`** |
| Smaller | `64` slots, `16,384` ctx, `3` snaps | **`~4.25 GB`** | `0.9 s` | **`14.8 tok/s`** | `67.1%` |
| Smallest | `48` slots, `16,384` ctx, `3` snaps | **`~3.67 GB`** | `1.6 s` | **`11.1 tok/s`** | `57.4%` |

**21.5-minute continuous battery endurance (Pixel 11 Pro XL, unplugged):**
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

# 3. Download Stage 3 Tensor G6 weights (~21.4 GB)
hf download xThr45hx/Qwen4-35B-A3B-Tensor_G6 --local-dir ./model

# 4. Launch browser chat UI + OpenAI API (http://127.0.0.1:8106/)
./web/qwen-web
```

### OpenAI API & Tool Calling
`q4serve` exposes `/v1/chat/completions`, `/v1/models`, and `/health` with SSE streaming, `reasoning_effort` (`off`, `low`, `high`, `xhigh`), native OpenAI `tools` / `tool_calls`, and automatic KV/DeltaNet snapshot caching for system prompts & tool schemas.

### Optional Overrides
```sh
QWEN_CTX=131072 ./web/qwen-web          # Full 128k context (16 GB phone)
QWEN_CTX=32768 QWEN_SLOTS=64 ./web/qwen-web  # Less memory
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
