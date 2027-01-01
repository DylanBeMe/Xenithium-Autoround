# xenithium-autoround

**GitHub:** [DylanBeMe/Xenithium-Autoround](https://github.com/DylanBeMe/Xenithium-Autoround) · **Hugging Face:** [DylpickleResearch/xenithium-autoround](https://huggingface.co/DylpickleResearch/xenithium-autoround) · **Example Quant:** [Agent-Venus-35BA3B-W4A16-AutoRound](https://huggingface.co/DylpickleResearch/Agent-Venus-35BA3B-W4A16-AutoRound)

Streaming, resumable GPU **AutoRound W4A16 / W4A8** quantizer for **Qwen4-MoE** and **Agnes-MoE** models (`Qwen4-35B-A3B`, `Agent-Venus-35BA3B`, `Agnes-3.1-Flash`, and fine-tunes) targeting native **[Niluthon/Xenithium](https://github.com/Niluthon/Xenithium)** and **[nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line)** on Intel Arc GPUs (`Arc Pro B60 / B65 / B70`).

Designed to run cleanly on a **single Colab T4 / L4 / A100** (or any local CUDA GPU with ≥ 12 GB VRAM) without needing 150+ GB of local disk: source shards are downloaded layer-by-layer, quantized on GPU, uploaded straight to Hugging Face (or saved locally), and immediately cleaned up.

---

> **Scope & Compatibility Note:** This pipeline is built and validated specifically for **Qwen4-MoE** and **Qwen4-based / Agnes-MoE** models and their fine-tunes (`Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`, `Agent-Venus-35BA3B`, `Agnes-3.1-Flash`). Experimental best-effort auto-detection for other SwiGLU MoE layouts (`model.layers.*`, per-expert 2D `gate_proj`/`up_proj`/`down_proj` and `w1`/`w3`/`w2`) is included, **but success and downstream engine loader compatibility are not guaranteed for non-Qwen4 architectures.**

## Features

- **Data-Free Router-Aligned AutoRound (256-Expert Safe):** Standard text calibration datasets starve cold experts in 256-expert MoEs. Anchoring half of each expert's synthetic unit-RMS calibration batch to its own router direction (`mlp.gate.weight[e]`) plus isotropic Gaussian noise guarantees every expert across all 40–48 layers gets well-conditioned signal (~`-75%` to `-85%` output MSE vs RTN).
- **Exact Xenithium v0.5.0 Native Layout:**
  - **Routed experts (`experts-L00..NN.safetensors` + `mtp-experts.safetensors`):** `int4 g128` symmetric (`auto_round:auto_gptq` packing), tuned with Xenithium's W4A8 SwiGLU SignSGD objective (`autoround.hpp`).
  - **PLE n-gram table (`--ple int4` or `--ple int8`):**
    - `ple-int4` (`g32` + `f16` scales): shrinks the 20B host-RAM table from `19.7 GiB` → **`10.7 GiB`** (Xenithium v0.5.0+).
    - `ple-int8` (per-row `int8` + `f32` scale): `19.7 GiB` (compatible with both Xenithium and B-Line).
  - **Optional GDN INT4 (`--gdn4`):** Emits `gdn-w4.safetensors` (`in_proj_qkv`, `in_proj_z`, `out_proj` for all linear-attention layers, AutoRound W4 g128 sym) while keeping the original BF16 trunk intact — enabling `--gdn-w4 int4` in Xenithium v0.5.0+ to save ~`0.5 GiB` VRAM and fit 48-layer models like `Agnes-3.1-Flash` 100% inside a single 24 GiB Arc Pro B60.
- **Automatic `agnes_moe` → `qwen4_moe` Config Mapping & Experimental MoE Auto-Detection:** Automatically adapts `Agnes-3.1-Flash` (`48` layers) to Xenithium's `qwen4_moe` schema, and detects both fused 3D (`gate_up_proj`/`down_proj`) and per-expert 2D (`gate_proj`/`up_proj`/`down_proj` or `w1`/`w3`/`w2`) SwiGLU MoE layouts under `model.language_model.` or `model.`.
- **Resumable:** Automatically skips any output `.safetensors` already present in the destination HF repo or output directory.

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Stream-quantize directly to Hugging Face (e.g. on Google Colab)
```bash
export HF_TOKEN="hf_..."

# Example A: Agnes-3.1-Flash for 1x Arc Pro B60 (24 GiB) — ple-int4 + gdn4
python3 bake_xenithium.py \
  --src-repo Agnes-AI/Agnes-3.1-Flash \
  --dst-repo YOUR_USER/Agnes-3.1-Flash-W4A16-AutoRound-GDN4 \
  --create-repo --ple int4 --gdn4 --iters 200

# Example B: Agent-Venus-35BA3B (Xenithium v0.5.0+ ple-int4)
python3 bake_xenithium.py \
  --src-repo inclusionAI/Agent-Venus-35BA3B \
  --dst-repo YOUR_USER/Agent-Venus-35BA3B-W4A16-AutoRound \
  --create-repo --ple int4 --iters 200

# Example C: B-Line compatible checkpoint (ple-int8)
python3 bake_xenithium.py \
  --src-repo inclusionAI/Agent-Venus-35BA3B \
  --dst-repo YOUR_USER/Agent-Venus-35BA3B-W4A16-AutoRound-PLE8 \
  --create-repo --ple int8 --iters 200
```

### 3. Local-only mode (no Hugging Face upload)
```bash
python3 bake_xenithium.py \
  --src-repo inclusionAI/Agent-Venus-35BA3B \
  --local-only --work-dir ./bake_work --ple int4 --iters 200
```

---

## CLI Options

| Flag | Default | Description |
|---|---|---|
| `--src-repo` | *(required)* | Source Hugging Face BF16 model repo |
| `--dst-repo` | `None` | Destination HF repo for streaming uploads |
| `--local-only` | `False` | Keep output files in `--work-dir/out` instead of uploading |
| `--create-repo` | `False` | Create `--dst-repo` on HF if it does not exist |
| `--ple` | `int4` | PLE n-gram table format: `int4` (10.7 GiB, Xenithium v0.5.0+), `int8` (19.7 GiB, Xenithium & B-Line), or `skip` |
| `--gdn4` | `False` | Bake `gdn-w4.safetensors` for `--gdn-w4 int4` in Xenithium v0.5.0+ |
| `--iters` | `200` | AutoRound SignSGD iterations per routed expert |
| `--gdn-iters` | `200` | AutoRound SignSGD iterations per GDN projection matrix |
| `--batch-experts` | `16` | Experts tuned in parallel on GPU (increase to `32` on L4/A100 if desired) |
| `--layer-prefix` | `auto` | Override tensor layer prefix (`model.language_model.`, `model.`, etc.) |
| `--stage` | `all` | Run a single stage: `check`, `ple`, `trunk`, `gdn4`, `experts`, `readme`, or `all` |
| `--work-dir` | `/tmp/xenithium_bake` | Scratch directory for streamed shards & temporary outputs |

---

## Credits & License

- **Format & AutoRound specification:** [Niluthon/Xenithium](https://github.com/Niluthon/Xenithium) (`autoround.hpp`, `export.cpp`, `ple_table.cpp`, `head.cpp`) and [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line).
- **Author:** [DylpickleResearch](https://huggingface.co/DylpickleResearch)
- **License:** Apache-2.0
