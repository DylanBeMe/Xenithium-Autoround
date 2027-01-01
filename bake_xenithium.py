#!/usr/bin/env python3
"""
xenithium-autoround — Streaming GPU AutoRound W4A16/W4A8 quantizer for Xenithium & B-Line.

Built and validated for Qwen4-MoE / Agnes-MoE checkpoints (e.g. Qwen4-35B-A3B,
Agent-Venus-35BA3B, Agnes-3.1-Flash, and their fine-tunes), with experimental best-effort
auto-detection for other SwiGLU MoE layouts (model.layers.*, per-expert 2D gate/up/down
or w1/w3/w2). Non-Qwen4 models are experimental and success is not guaranteed.

Runs on a single consumer or Colab GPU (T4 / L4 / A100) with minimal disk footprint:

  1. PLE n-gram table -> ple-int4-00..07.safetensors (10.7 GiB, Xenithium v0.5.0+)
                      or ple-int8-00..07.safetensors (19.7 GiB, Xenithium & B-Line)
  2. Trunk BF16       -> trunk-00/01.safetensors + patched config.json + tokenizer files
  3. GDN INT4 (opt)   -> gdn-w4.safetensors (AutoRound W4 g128 sym for --gdn-w4 int4)
  4. Routed experts   -> experts-L00..NN.safetensors + mtp-experts.safetensors
                         (router-aligned GPU AutoRound SignSGD, W4 g128 sym, auto_gptq packing)

Matches Niluthon/Xenithium's exact tensor names, packing (export.cpp), PLE layouts
(ple_table.cpp), GDN W4 layout (head.cpp), and AutoRound objective (autoround.hpp).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

DEFAULT_PREFIX = "model.language_model."


def detect_moe_layout(wm: dict[str, str], forced_prefix: str | None = None) -> tuple[str, str, str]:
    """
    Auto-detect (layer_prefix, moe_infix, layout_kind) from weight_map.
    Returns:
      layer_prefix: e.g. 'model.language_model.' or 'model.'
      moe_infix:    e.g. 'mlp.' or 'block_sparse_moe.' or 'feed_forward.'
      layout_kind:  'fused_3d' | 'split_gu_2d' | 'split_w123_2d'
    """
    prefixes = [forced_prefix] if forced_prefix else ["model.language_model.", "model.", ""]
    infixes = ["mlp.", "block_sparse_moe.", "feed_forward."]
    for pref in prefixes:
        for inf in infixes:
            base = f"{pref}layers.0.{inf}experts."
            if f"{base}gate_up_proj" in wm and f"{base}down_proj" in wm:
                return pref, inf, "fused_3d"
            if f"{base}0.gate_proj.weight" in wm and f"{base}0.up_proj.weight" in wm and f"{base}0.down_proj.weight" in wm:
                return pref, inf, "split_gu_2d"
            if f"{base}0.w1.weight" in wm and f"{base}0.w3.weight" in wm and f"{base}0.w2.weight" in wm:
                return pref, inf, "split_w123_2d"
    # Fallback scan for any layer index (in case layer 0 is dense)
    for k in wm:
        for pref in prefixes:
            if not k.startswith(f"{pref}layers."):
                continue
            rest = k[len(f"{pref}layers."):]
            parts = rest.split(".", 1)
            if len(parts) < 2 or not parts[0].isdigit():
                continue
            tail = parts[1]
            for inf in infixes:
                if tail == f"{inf}experts.gate_up_proj":
                    return pref, inf, "fused_3d"
                if tail == f"{inf}experts.0.gate_proj.weight":
                    return pref, inf, "split_gu_2d"
                if tail == f"{inf}experts.0.w1.weight":
                    return pref, inf, "split_w123_2d"
    raise RuntimeError(
        "Could not detect routed SwiGLU MoE expert tensors in weight_map. "
        "This tool is built for Qwen4-MoE / Agnes-MoE (and experimental SwiGLU MoEs)."
    )


def find_moe_layers(wm: dict[str, str], layer_prefix: str, moe_infix: str, layout_kind: str) -> list[int]:
    suffix = {
        "fused_3d": f"{moe_infix}experts.gate_up_proj",
        "split_gu_2d": f"{moe_infix}experts.0.gate_proj.weight",
        "split_w123_2d": f"{moe_infix}experts.0.w1.weight",
    }[layout_kind]
    layers = []
    head = f"{layer_prefix}layers."
    for k in wm:
        if k.startswith(head) and k.endswith("." + suffix):
            mid = k[len(head) : -(len(suffix) + 1)]
            if mid.isdigit():
                layers.append(int(mid))
    return sorted(set(layers))


def is_routed_expert_key(name: str) -> bool:
    return (
        ".mlp.experts." in name
        or ".block_sparse_moe.experts." in name
        or ".feed_forward.experts." in name
    )


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Hugging Face / Local I/O helpers
# ---------------------------------------------------------------------------
class BakeContext:
    def __init__(
        self,
        src_repo: str,
        dst_repo: str | None,
        work_dir: Path,
        api: HfApi | None,
        local_only: bool,
    ) -> None:
        self.src_repo = src_repo
        self.dst_repo = dst_repo
        self.work_dir = work_dir
        self.cache_dir = work_dir / "src"
        self.out_dir = work_dir / "out"
        self.api = api
        self.local_only = local_only or (dst_repo is None)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.done_files: set[str] = self._discover_done_files()

    def _discover_done_files(self) -> set[str]:
        done: set[str] = set()
        if not self.local_only and self.api is not None and self.dst_repo:
            try:
                done.update(self.api.list_repo_files(repo_id=self.dst_repo, repo_type="model"))
            except Exception:
                pass
        else:
            for p in self.out_dir.rglob("*"):
                if p.is_file():
                    done.add(str(p.relative_to(self.out_dir)))
        return done

    def fetch_src_file(self, filename: str) -> Path:
        p = hf_hub_download(
            repo_id=self.src_repo,
            filename=filename,
            local_dir=str(self.cache_dir),
        )
        return Path(p)

    def cleanup_shards(self, filenames: set[str]) -> None:
        for fn in filenames:
            p = self.cache_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    def emit_file(self, local_path: Path, repo_path: str) -> None:
        if not self.local_only and self.api is not None and self.dst_repo:
            self.api.upload_file(
                path_or_fileobj=str(local_path),
                path_in_repo=repo_path,
                repo_id=self.dst_repo,
                repo_type="model",
            )
            local_path.unlink(missing_ok=True)
        else:
            dst = self.out_dir / repo_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            if local_path.resolve() != dst.resolve():
                shutil.move(str(local_path), str(dst))
        self.done_files.add(repo_path)

    def load_index(self) -> dict[str, str]:
        idx_path = self.fetch_src_file("model.safetensors.index.json")
        with open(idx_path, "r") as f:
            return json.load(f)["weight_map"]


# ---------------------------------------------------------------------------
# Stage 1: PLE n-gram table (int4 g32 or int8 row-wise)
# ---------------------------------------------------------------------------
@torch.no_grad()
def quantize_ple_int4_gpu(t_bf16: torch.Tensor, chunk_rows: int = 131072) -> tuple[torch.Tensor, float, float]:
    """
    BF16 [rows, dim] -> U8 [rows, dim//2 + (dim//32)*2]
    Exact match to xenithium::quant::ple_int4_rows:
      - groups of 32, clip search over (1.0, 0.95, 0.9, 0.85, 0.8)
      - d = fp16(extreme * clip / -8.0), code = clamp(rint(x / d) + 8, 0, 15)
      - layout: dim/2 nibble-packed bytes | dim/32 fp16 LE scales
    """
    rows, dim = t_bf16.shape
    assert dim % 32 == 0
    ng = dim // 32
    row_bytes = dim // 2 + ng * 2
    out = torch.empty((rows, row_bytes), dtype=torch.uint8, device="cpu")
    clips = [1.0, 0.95, 0.9, 0.85, 0.8]
    err2_total = 0.0
    ref2_total = 0.0

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        x = t_bf16[r0:r1].to(device="cuda", dtype=torch.float32)
        ref2_total += float((x * x).sum().item())
        xg = x.view(-1, ng, 32)
        idx = xg.abs().argmax(dim=-1, keepdim=True)
        extreme = xg.gather(-1, idx).squeeze(-1)

        best_err = torch.full_like(extreme, float("inf"))
        best_codes = torch.full(xg.shape, 8, dtype=torch.uint8, device="cuda")
        best_d_f16 = torch.zeros_like(extreme, dtype=torch.float16)

        for clip in clips:
            d_f16 = (extreme * (clip / -8.0)).to(torch.float16)
            d = d_f16.to(torch.float32).unsqueeze(-1)
            nz = d != 0.0
            scaled = torch.where(nz, xg / torch.where(nz, d, torch.ones_like(d)), torch.zeros_like(xg))
            code = torch.where(nz, torch.clamp(torch.round(scaled) + 8.0, 0.0, 15.0), torch.full_like(xg, 8.0))
            recon = (code - 8.0) * d
            err = ((recon - xg) ** 2).sum(dim=-1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_d_f16 = torch.where(better, d_f16, best_d_f16)
            best_codes = torch.where(better.unsqueeze(-1), code.to(torch.uint8), best_codes)

        err2_total += float(best_err.sum().item())
        flat_codes = best_codes.view(-1, dim // 2, 2)
        packed = flat_codes[:, :, 0] | (flat_codes[:, :, 1] << 4)
        scales_u8 = best_d_f16.contiguous().view(torch.uint8).view(-1, ng * 2)
        out[r0:r1, : dim // 2] = packed.cpu()
        out[r0:r1, dim // 2 :] = scales_u8.cpu()

    return out, err2_total, ref2_total


@torch.no_grad()
def quantize_ple_int8_gpu(t_bf16: torch.Tensor, chunk_rows: int = 131072) -> tuple[torch.Tensor, float, float]:
    """
    BF16 [rows, dim] -> U8 [rows, dim + 4]
    Exact match to xenithium::PleTable::Format::int8_rows:
      - per-row symmetric int8 codes (signed int8 stored as raw u8 bytes) | fp32 LE scale
    """
    rows, dim = t_bf16.shape
    out = torch.empty((rows, dim + 4), dtype=torch.uint8, device="cpu")
    err2_total = 0.0
    ref2_total = 0.0

    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        x = t_bf16[r0:r1].to(device="cuda", dtype=torch.float32)
        ref2_total += float((x * x).sum().item())
        amax = x.abs().amax(dim=-1, keepdim=True)
        s = amax / 127.0
        nz = s != 0.0
        q = torch.where(nz, torch.clamp(torch.round(x / torch.where(nz, s, torch.ones_like(s))), -127.0, 127.0), torch.zeros_like(x))
        recon = q * s
        err2_total += float(((recon - x) ** 2).sum().item())
        q_u8 = q.to(torch.int8).view(torch.uint8)
        s_u8 = s.squeeze(-1).contiguous().view(torch.uint8).view(-1, 4)
        out[r0:r1, :dim] = q_u8.cpu()
        out[r0:r1, dim:] = s_u8.cpu()

    return out, err2_total, ref2_total


def stage_ple(ctx: BakeContext, wm: dict[str, str], ple_mode: str, per_file: int = 16) -> None:
    if ple_mode == "skip":
        log("=== STAGE 1: PLE skipped (--ple skip) ===")
        return
    log(f"=== STAGE 1: PLE n-gram table -> {ple_mode} ===")
    base = None
    for k in wm:
        p = k.find("ple.ple_embedding.ngram_embedding.shard_")
        if p != -1:
            base = k[:p] + "ple.ple_embedding."
            break
    if base is None:
        log("  No PLE table found in weight_map; skipping PLE stage.")
        return
    n_shards = 0
    while f"{base}ngram_embedding.shard_{n_shards}.weight" in wm:
        n_shards += 1
    log(f"Found {n_shards} PLE shards under {base}")

    if ple_mode == "int4":
        prefix = "ple-int4"
        quant_fn = quantize_ple_int4_gpu
        meta = {
            "format": "pt",
            "xenithium_scheme": "ple-int4-g32-f16scale",
            "row_layout": "dim / 2 bytes of 4-bit codes c (elem 2j low nibble of byte j) | dim / 32 f16 LE d; x = (c - 8) * d",
        }
    else:
        prefix = "ple-int8"
        quant_fn = quantize_ple_int8_gpu
        meta = {
            "format": "pt",
            "xenithium_scheme": "ple-int8-row-f32scale",
            "row_layout": "dim bytes of signed int8 codes q | fp32 LE s; x = q * s",
        }

    for f0 in range(0, n_shards, per_file):
        f1 = min(n_shards, f0 + per_file)
        out_name = f"{prefix}-{f0 // per_file:02d}.safetensors"
        if out_name in ctx.done_files:
            log(f"  [skip] {out_name} already exists")
            continue

        t0 = time.time()
        tensor_names = [f"{base}ngram_embedding.shard_{s}.weight" for s in range(f0, f1)]
        idx_names = (
            [f"{base}layer_multipliers", f"{base}ngram_heads_offsets", f"{base}ngram_heads_vocab_sizes"]
            if f0 == 0
            else []
        )
        needed_files = {wm[k] for k in tensor_names + idx_names}
        for fn in sorted(needed_files):
            ctx.fetch_src_file(fn)

        out_tensors = {}
        for k in idx_names:
            with safe_open(str(ctx.cache_dir / wm[k]), framework="pt", device="cpu") as sf:
                out_tensors[k] = sf.get_tensor(k)

        e2_sum, r2_sum = 0.0, 0.0
        for k in tensor_names:
            with safe_open(str(ctx.cache_dir / wm[k]), framework="pt", device="cpu") as sf:
                t = sf.get_tensor(k)
            q_u8, e2, r2 = quant_fn(t)
            out_tensors[k] = q_u8
            e2_sum += e2
            r2_sum += r2

        out_path = ctx.out_dir / out_name
        save_file(out_tensors, str(out_path), metadata=meta)
        rel_err = math.sqrt(e2_sum / max(r2_sum, 1e-12))
        sz_gb = out_path.stat().st_size / (1024**3)
        log(f"  wrote {out_name} ({sz_gb:.2f} GiB, rel_err={rel_err:.5f}, {time.time() - t0:.1f}s)")
        ctx.emit_file(out_path, out_name)
        ctx.cleanup_shards(needed_files)


# ---------------------------------------------------------------------------
# Stage 2: Trunk BF16 + patched config.json + tokenizer/metadata files
# ---------------------------------------------------------------------------
def is_ple_tab(name: str) -> bool:
    return (
        "ple.ple_embedding.ngram_embedding." in name
        or "ple.ple_embedding.layer_multipliers" in name
        or "ple.ple_embedding.ngram_heads_" in name
    )


def patch_config_for_xenithium(
    cfg: dict,
    ple_mode: str,
    gdn4: bool,
    keep_auto_map: bool,
    layer_prefix: str = DEFAULT_PREFIX,
) -> dict:
    """Adapt Agnes-MoE / Qwen4-MoE (and experimental MoE) config.json to Xenithium schema."""
    if cfg.get("model_type") == "agnes_moe":
        cfg["model_type"] = "qwen4_moe"
        cfg["architectures"] = ["Qwen4MoeForConditionalGeneration"]
        if not keep_auto_map:
            cfg.pop("auto_map", None)

    tc = cfg.get("text_config", cfg)
    if tc.get("model_type") == "agnes_moe_text":
        tc["model_type"] = "qwen4_moe_text"
    if isinstance(tc.get("layer_types"), list):
        tc["layer_types"] = [
            "linear_attention" if x == "agnes_delta_attention" else
            "full_attention" if x == "agnes_global_attention" else x
            for x in tc["layer_types"]
        ]
    if isinstance(tc.get("mtp"), dict) and isinstance(tc["mtp"].get("layer_types"), list):
        tc["mtp"]["layer_types"] = [
            "linear_attention" if x == "agnes_delta_attention" else
            "full_attention" if x == "agnes_global_attention" else x
            for x in tc["mtp"]["layer_types"]
        ]
    if ple_mode in ("int4", "int8"):
        tc["ple_embedding_dtype"] = ple_mode

    vc = cfg.get("vision_config")
    if isinstance(vc, dict) and vc.get("model_type") == "agnes_moe_vision":
        vc["model_type"] = "qwen4_moe_vision"

    note = f"routed experts W4 g128 sym (AutoRound A8-aware); trunk BF16 (int8 at load); PLE {ple_mode}"
    if gdn4:
        note += "; optional GDN W4 g128 sym in gdn-w4.safetensors (--gdn-w4 int4)"

    cfg["quantization_config"] = {
        "quant_method": "auto-round",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "data_type": "int",
        "packing_format": "auto_round:auto_gptq",
        "act_bits": 8,
        "act_group_size": 128,
        "act_dynamic": True,
        "block_name_to_quantize": f"{layer_prefix}layers",
        "xenithium_bake": "round-64",
        "xenithium_note": note,
    }
    return cfg


def stage_trunk(
    ctx: BakeContext,
    wm: dict[str, str],
    ple_mode: str,
    gdn4: bool,
    keep_auto_map: bool,
    layer_prefix: str,
) -> None:
    log("=== STAGE 2: Trunk BF16 + config.json + tokenizer files ===")
    trunk_keys = [k for k in wm if not is_routed_expert_key(k) and not is_ple_tab(k)]
    log(f"Trunk tensors: {len(trunk_keys)}")

    if "trunk-00.safetensors" not in ctx.done_files:
        needed_files = {wm[k] for k in trunk_keys}
        log(f"Downloading {len(needed_files)} source shards for trunk...")
        for fn in sorted(needed_files):
            ctx.fetch_src_file(fn)

        cap_bytes = 4 * (1024**3)
        file_idx = 0
        cur_tensors: dict[str, torch.Tensor] = {}
        cur_bytes = 0
        by_file: dict[str, list[str]] = {}
        for k in trunk_keys:
            by_file.setdefault(wm[k], []).append(k)

        def flush_trunk() -> None:
            nonlocal file_idx, cur_tensors, cur_bytes
            if not cur_tensors:
                return
            out_name = f"trunk-{file_idx:02d}.safetensors"
            out_path = ctx.out_dir / out_name
            save_file(cur_tensors, str(out_path), metadata={"format": "pt", "xenithium_scheme": "trunk-bf16"})
            log(f"  wrote {out_name} ({out_path.stat().st_size / (1024**3):.2f} GiB, {len(cur_tensors)} tensors)")
            ctx.emit_file(out_path, out_name)
            file_idx += 1
            cur_tensors = {}
            cur_bytes = 0

        for fn in sorted(by_file.keys()):
            with safe_open(str(ctx.cache_dir / fn), framework="pt", device="cpu") as sf:
                for k in by_file[fn]:
                    t = sf.get_tensor(k)
                    tb = t.numel() * t.element_size()
                    if cur_tensors and cur_bytes + tb > cap_bytes:
                        flush_trunk()
                    cur_tensors[k] = t
                    cur_bytes += tb
        flush_trunk()
        ctx.cleanup_shards(needed_files)
    else:
        log("  [skip] trunk-*.safetensors already exist")

    # Config + tokenizer/metadata files
    api = ctx.api or HfApi()
    src_files = api.list_repo_files(repo_id=ctx.src_repo, repo_type="model")
    meta_files = [
        f for f in src_files
        if not f.endswith(".safetensors")
        and f != "model.safetensors.index.json"
        and f not in ("README.md", "README_CN.md")
        and not f.startswith("assets/")
        and not f.startswith(".")
        and not f.endswith(".py")  # skip HF auto_map Python files unless needed
    ]
    for fn in meta_files:
        if fn in ctx.done_files:
            continue
        p = ctx.fetch_src_file(fn)
        if fn == "config.json":
            with open(p, "r") as f:
                cfg = json.load(f)
            cfg = patch_config_for_xenithium(
                cfg, ple_mode=ple_mode, gdn4=gdn4, keep_auto_map=keep_auto_map, layer_prefix=layer_prefix
            )
            out_cfg = ctx.out_dir / "config.json"
            with open(out_cfg, "w") as f:
                json.dump(cfg, f, indent=2)
                f.write("\n")
            ctx.emit_file(out_cfg, "config.json")
            log("  emitted patched config.json")
        else:
            tmp_copy = ctx.out_dir / fn
            tmp_copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, tmp_copy)
            ctx.emit_file(tmp_copy, fn)
            log(f"  emitted {fn}")


# ---------------------------------------------------------------------------
# AutoRound Math + GPTQ Packing (exact Xenithium autoround.hpp & export.cpp)
# ---------------------------------------------------------------------------
def fake_quant_a8_group(x: torch.Tensor, gsize: int) -> torch.Tensor:
    """Per-(row, gsize-group) symmetric int8 activation fake-quant with STE."""
    orig = x.shape
    xg = x.view(*orig[:-1], -1, gsize)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    s = (amax / 127.0).clamp(min=1e-12)
    q = torch.clamp((xg / s).round(), -127.0, 127.0)
    xq = (q * s).view(orig)
    return x + (xq - x).detach()


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_bf16(x: torch.Tensor) -> torch.Tensor:
    return x + (x.to(torch.bfloat16).to(torch.float32) - x).detach()


def ar_quant_weight(
    w: torch.Tensor,
    wmin: torch.Tensor,
    wmax: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gsize: int = 128,
):
    """
    w: [B, N, K] float32
    wmin, wmax: [B, N, K//gsize, 1]
    v: [B, N, K] in [-0.5, 0.5]
    alpha, beta: [B, N, K//gsize, 1] in [0.5, 1.0]
    Matches xenithium::quant::ar_scale & ar_code exactly.
    """
    B, N, K = w.shape
    G = K // gsize
    wg = w.view(B, N, G, gsize)
    vg = v.view(B, N, G, gsize)

    a = -wmin * alpha
    b = wmax * beta
    s_raw = torch.where(a >= b, a / 8.0, -b / 8.0)
    s_f16 = s_raw.to(torch.float16).to(torch.float32)
    s_f16 = torch.where(s_f16 != 0.0, s_f16, torch.full_like(s_f16, 5.9604645e-8))
    s = s_raw + (s_f16 - s_raw).detach()

    t = wg / s + vg
    q_unclamped = ste_round(t)
    q = torch.clamp(q_unclamped, -8.0, 7.0)
    wq = (q * s).view(B, N, K)
    return wq, q.view(B, N, K), s_f16.squeeze(-1).to(torch.float16)


@torch.no_grad()
def gptq_pack_gpu(codes_i8: torch.Tensor, scales_f16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    codes_i8: [N, K] int8 in [-8, 7]
    scales_f16: [N, K//128] float16
    Returns:
      qweight: I32 [K//8, N]
      qzeros:  I32 [K//128, N//8] filled with 0x77777777
      scales:  F16 [K//128, N]
    """
    N, K = codes_i8.shape
    c = (codes_i8.to(torch.int32) + 8).view(N, K // 8, 8)
    shifts = torch.arange(0, 32, 4, device=codes_i8.device, dtype=torch.int32)
    qw = (c << shifts).sum(dim=-1, dtype=torch.int32).transpose(0, 1).contiguous()
    qz = torch.full((K // 128, N // 8), 0x77777777, dtype=torch.int32, device=codes_i8.device)
    sc = scales_f16.transpose(0, 1).contiguous()
    return qw.cpu(), qz.cpu(), sc.cpu()


# ---------------------------------------------------------------------------
# Stage 3 (Optional): GDN INT4 AutoRound -> gdn-w4.safetensors
# ---------------------------------------------------------------------------
def tune_linear_matrix(
    w_bf16: torch.Tensor,
    iters: int = 200,
    n_calib: int = 256,
    batch_rows: int = 64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    """
    AutoRound SignSGD (W4 g128 sym, A8-aware) for a single linear weight [N, K].
    Returns (codes_i8 [N, K], scales_f16 [N, K//128], rtn_loss, best_loss).
    """
    device = torch.device("cuda")
    N, K = w_bf16.shape
    G = 128
    assert K % G == 0 and N % 8 == 0

    w = w_bf16.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, N, K]
    gen = torch.Generator(device=device).manual_seed(seed)
    x_all = torch.randn((1, n_calib, K), generator=gen, device=device, dtype=torch.float32)
    x_all = x_all / x_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    x_all = x_all.to(torch.bfloat16).to(torch.float32)

    with torch.no_grad():
        y_fp = torch.bmm(x_all.to(torch.bfloat16), w.to(torch.bfloat16).transpose(1, 2)).float()

    wg = w.view(1, N, K // G, G)
    wmin = wg.amin(dim=-1, keepdim=True).clamp(max=0.0)
    wmax = wg.amax(dim=-1, keepdim=True).clamp(min=0.0)

    v = torch.zeros_like(w, requires_grad=True)
    alpha = torch.ones_like(wmin, requires_grad=True)
    beta = torch.ones_like(wmax, requires_grad=True)

    def eval_mse():
        with torch.no_grad():
            wq, q, s = ar_quant_weight(w, wmin, wmax, v, alpha, beta, G)
            xq = fake_quant_a8_group(x_all, 128)
            yq = torch.bmm(xq, wq.transpose(1, 2))
            mse = float((yq - y_fp).pow(2).mean().item())
            return mse, q[0].to(torch.int8), s[0]

    rtn_loss, best_q, best_s = eval_mse()
    best_loss = rtn_loss

    base_lr = 1.0 / iters
    for step in range(iters):
        lr = base_lr * (1.0 - step / iters)
        r0 = (step * batch_rows) % n_calib
        r1 = r0 + batch_rows
        if r1 <= n_calib:
            xb, yb = x_all[:, r0:r1, :], y_fp[:, r0:r1, :]
        else:
            idx_r = torch.arange(r0, r1, device=device) % n_calib
            xb, yb = x_all[:, idx_r, :], y_fp[:, idx_r, :]

        wq, _, _ = ar_quant_weight(w, wmin, wmax, v, alpha, beta, G)
        xq = fake_quant_a8_group(xb, 128)
        yq = torch.bmm(xq, wq.transpose(1, 2))
        loss = (yq - yb).pow(2).sum()
        loss.backward()

        with torch.no_grad():
            for p, lo, hi in [(v, -0.5, 0.5), (alpha, 0.5, 1.0), (beta, 0.5, 1.0)]:
                if p.grad is not None:
                    p.sub_(lr * p.grad.sign())
                    p.clamp_(lo, hi)
                    p.grad = None

        if (step + 1) % 25 == 0 or step == iters - 1:
            cur_loss, cur_q, cur_s = eval_mse()
            if cur_loss < best_loss:
                best_loss, best_q, best_s = cur_loss, cur_q, cur_s

    return best_q, best_s, rtn_loss, best_loss


def stage_gdn4(ctx: BakeContext, wm: dict[str, str], layer_prefix: str, iters: int = 200) -> None:
    out_name = "gdn-w4.safetensors"
    log(f"=== STAGE 3: GDN Projections -> {out_name} (AutoRound W4 g128 sym, iters={iters}) ===")
    if out_name in ctx.done_files:
        log(f"  [skip] {out_name} already exists")
        return

    gdn_layers = sorted(
        {
            int(k.split(".layers.")[1].split(".")[0])
            for k in wm
            if k.startswith(layer_prefix) and ".linear_attn.in_proj_qkv.weight" in k
        }
    )
    if not gdn_layers:
        log("  No GDN linear_attn layers found; skipping gdn4.")
        return

    log(f"Found {len(gdn_layers)} GDN layers ({len(gdn_layers) * 3} matrices)")
    out_tensors: dict[str, torch.Tensor] = {}
    rtn_sum, best_sum, count = 0.0, 0.0, 0
    t_all = time.time()

    for l in gdn_layers:
        t0 = time.time()
        mods = ["in_proj_qkv", "in_proj_z", "out_proj"]
        keys = [f"{layer_prefix}layers.{l}.linear_attn.{m}.weight" for m in mods]
        needed_files = {wm[k] for k in keys}
        for fn in sorted(needed_files):
            ctx.fetch_src_file(fn)

        l_rtn, l_best = 0.0, 0.0
        for m, k in zip(mods, keys):
            with safe_open(str(ctx.cache_dir / wm[k]), framework="pt", device="cpu") as sf:
                w = sf.get_tensor(k)
            q_i8, s_f16, r_loss, b_loss = tune_linear_matrix(w, iters=iters, seed=1337 + l * 10 + mods.index(m))
            qw, qz, sc = gptq_pack_gpu(q_i8, s_f16)
            base = f"{layer_prefix}layers.{l}.linear_attn.{m}"
            out_tensors[base + ".qweight"] = qw
            out_tensors[base + ".qzeros"] = qz
            out_tensors[base + ".scales"] = sc
            l_rtn += r_loss
            l_best += b_loss
            rtn_sum += r_loss
            best_sum += b_loss
            count += 1

        ctx.cleanup_shards(needed_files)
        gain = (l_best - l_rtn) / max(l_rtn, 1e-12) * 100.0
        log(f"  GDN L{l:02d}: rtn={l_rtn/3:.4e} -> tuned={l_best/3:.4e} ({gain:+.1f}% MSE, {time.time()-t0:.1f}s)")

    out_path = ctx.out_dir / out_name
    save_file(
        out_tensors,
        str(out_path),
        metadata={"format": "pt", "xenithium_scheme": "gdn-int4-g128-sym-autoround"},
    )
    sz_gb = out_path.stat().st_size / (1024**3)
    mean_gain = (best_sum - rtn_sum) / max(rtn_sum, 1e-12) * 100.0
    log(f"  wrote {out_name} ({sz_gb:.2f} GiB, {count} matrices, mean {mean_gain:+.1f}% MSE, {time.time()-t_all:.1f}s)")
    ctx.emit_file(out_path, out_name)


# ---------------------------------------------------------------------------
# Stage 4: Routed Experts (Router-Aligned GPU AutoRound W4A8/W4A16)
# ---------------------------------------------------------------------------
def tune_expert_batch(
    gu_bf16: torch.Tensor,
    dn_bf16: torch.Tensor,
    router_vec: torch.Tensor | None,
    iters: int = 200,
    n_calib: int = 256,
    batch_rows: int = 64,
    seed: int = 42,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, float]:
    """Batched GPU AutoRound (exact Xenithium W4A8 SwiGLU objective) for B experts."""
    device = torch.device("cuda")
    B, twoI, H = gu_bf16.shape
    I = twoI // 2
    G = 128

    w_gu = gu_bf16.to(device=device, dtype=torch.float32)
    w_dn = dn_bf16.to(device=device, dtype=torch.float32)

    gen = torch.Generator(device=device).manual_seed(seed)
    x_all = torch.randn((B, n_calib, H), generator=gen, device=device, dtype=torch.float32)
    if router_vec is not None:
        rv = router_vec.to(device=device, dtype=torch.float32)
        rv = rv / rv.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        half = n_calib // 2
        bias = (0.35 + 0.45 * torch.rand((B, half, 1), generator=gen, device=device)) * rv.unsqueeze(1)
        x_all[:, :half, :] = x_all[:, :half, :] * 0.85 + bias * math.sqrt(H)
    x_all = x_all / x_all.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
    x_all = x_all.to(torch.bfloat16).to(torch.float32)

    with torch.no_grad():
        x_b = x_all.to(torch.bfloat16)
        gu_b = w_gu.to(torch.bfloat16)
        dn_b = w_dn.to(torch.bfloat16)
        g_up = torch.bmm(x_b, gu_b.transpose(1, 2))
        g_fp, u_fp = g_up[:, :, :I], g_up[:, :, I:]
        h_fp = F.silu(g_fp.float()).to(torch.bfloat16) * u_fp
        y_fp = torch.bmm(h_fp, dn_b.transpose(1, 2)).float()

    gu_g = w_gu.view(B, twoI, H // G, G)
    gu_min = gu_g.amin(dim=-1, keepdim=True).clamp(max=0.0)
    gu_max = gu_g.amax(dim=-1, keepdim=True).clamp(min=0.0)

    dn_g = w_dn.view(B, H, I // G, G)
    dn_min = dn_g.amin(dim=-1, keepdim=True).clamp(max=0.0)
    dn_max = dn_g.amax(dim=-1, keepdim=True).clamp(min=0.0)

    v_gu = torch.zeros_like(w_gu, requires_grad=True)
    v_dn = torch.zeros_like(w_dn, requires_grad=True)
    a_gu = torch.ones_like(gu_min, requires_grad=True)
    b_gu = torch.ones_like(gu_max, requires_grad=True)
    a_dn = torch.ones_like(dn_min, requires_grad=True)
    b_dn = torch.ones_like(dn_max, requires_grad=True)

    def eval_full_mse():
        with torch.no_grad():
            wq_gu, q_gu, s_gu = ar_quant_weight(w_gu, gu_min, gu_max, v_gu, a_gu, b_gu, G)
            wq_dn, q_dn, s_dn = ar_quant_weight(w_dn, dn_min, dn_max, v_dn, a_dn, b_dn, G)
            xq = fake_quant_a8_group(x_all, 128)
            gu_out = torch.bmm(xq, wq_gu.transpose(1, 2))
            g_q = ste_bf16(gu_out[:, :, :I])
            u_q = ste_bf16(gu_out[:, :, I:])
            h_q = ste_bf16(F.silu(g_q) * u_q)
            h_q = fake_quant_a8_group(h_q, 64)
            y_q = torch.bmm(h_q, wq_dn.transpose(1, 2))
            per_exp = (y_q - y_fp).pow(2).mean(dim=(1, 2))
            return per_exp, q_gu.to(torch.int8), s_gu, q_dn.to(torch.int8), s_dn

    rtn_per_exp, best_gu_q, best_gu_s, best_dn_q, best_dn_s = eval_full_mse()
    best_per_exp = rtn_per_exp.clone()
    rtn_loss = float(rtn_per_exp.mean().item())

    base_lr = 1.0 / iters
    for step in range(iters):
        lr = base_lr * (1.0 - step / iters)
        r0 = (step * batch_rows) % n_calib
        r1 = r0 + batch_rows
        if r1 <= n_calib:
            xb, yb = x_all[:, r0:r1, :], y_fp[:, r0:r1, :]
        else:
            idx_r = torch.arange(r0, r1, device=device) % n_calib
            xb, yb = x_all[:, idx_r, :], y_fp[:, idx_r, :]

        wq_gu, _, _ = ar_quant_weight(w_gu, gu_min, gu_max, v_gu, a_gu, b_gu, G)
        wq_dn, _, _ = ar_quant_weight(w_dn, dn_min, dn_max, v_dn, a_dn, b_dn, G)

        xq = fake_quant_a8_group(xb, 128)
        gu_out = torch.bmm(xq, wq_gu.transpose(1, 2))
        g_q = ste_bf16(gu_out[:, :, :I])
        u_q = ste_bf16(gu_out[:, :, I:])
        h_q = ste_bf16(F.silu(g_q) * u_q)
        h_q = fake_quant_a8_group(h_q, 64)
        y_q = torch.bmm(h_q, wq_dn.transpose(1, 2))

        loss = (y_q - yb).pow(2).sum()
        loss.backward()

        with torch.no_grad():
            for p, lo, hi in [
                (v_gu, -0.5, 0.5),
                (v_dn, -0.5, 0.5),
                (a_gu, 0.5, 1.0),
                (b_gu, 0.5, 1.0),
                (a_dn, 0.5, 1.0),
                (b_dn, 0.5, 1.0),
            ]:
                if p.grad is not None:
                    p.sub_(lr * p.grad.sign())
                    p.clamp_(lo, hi)
                    p.grad = None

        if (step + 1) % 25 == 0 or step == iters - 1:
            cur_per_exp, q_gu, s_gu, q_dn, s_dn = eval_full_mse()
            better = cur_per_exp < best_per_exp
            if better.any():
                best_per_exp = torch.where(better, cur_per_exp, best_per_exp)
                best_gu_q = torch.where(better.view(B, 1, 1), q_gu, best_gu_q)
                best_gu_s = torch.where(better.view(B, 1, 1), s_gu, best_gu_s)
                best_dn_q = torch.where(better.view(B, 1, 1), q_dn, best_dn_q)
                best_dn_s = torch.where(better.view(B, 1, 1), s_dn, best_dn_s)

    best_loss = float(best_per_exp.mean().item())
    return best_gu_q, best_gu_s, best_dn_q, best_dn_s, rtn_loss, best_loss


def load_layer_experts(
    ctx: BakeContext,
    wm: dict[str, str],
    prefix: str,
    moe_infix: str,
    layout_kind: str,
    layer_idx: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, set[str], tuple[str, str, str]]:
    """
    Load one layer's routed experts into unified [E, 2I, H], [E, H, I] tensors plus optional router [E, H].
    Returns (gu_all, dn_all, rt_all, needed_files, (gate_name, up_name, down_name)).
    """
    lbase = f"{prefix}layers.{layer_idx}.{moe_infix}"
    rt_candidates = [f"{lbase}gate.weight", f"{lbase}router.weight"]
    rt_key = next((k for k in rt_candidates if k in wm), None)

    if layout_kind == "fused_3d":
        gu_key = f"{lbase}experts.gate_up_proj"
        dn_key = f"{lbase}experts.down_proj"
        keys = [gu_key, dn_key] + ([rt_key] if rt_key else [])
        needed_files = {wm[k] for k in keys}
        for fn in sorted(needed_files):
            ctx.fetch_src_file(fn)
        with safe_open(str(ctx.cache_dir / wm[gu_key]), framework="pt", device="cpu") as sf:
            gu_all = sf.get_tensor(gu_key)
        with safe_open(str(ctx.cache_dir / wm[dn_key]), framework="pt", device="cpu") as sf:
            dn_all = sf.get_tensor(dn_key)
        out_names = ("gate_proj", "up_proj", "down_proj")
    else:
        g_nm, u_nm, d_nm = ("gate_proj", "up_proj", "down_proj") if layout_kind == "split_gu_2d" else ("w1", "w3", "w2")
        n_exp = 0
        while f"{lbase}experts.{n_exp}.{g_nm}.weight" in wm:
            n_exp += 1
        keys = []
        for e in range(n_exp):
            keys.extend([
                f"{lbase}experts.{e}.{g_nm}.weight",
                f"{lbase}experts.{e}.{u_nm}.weight",
                f"{lbase}experts.{e}.{d_nm}.weight",
            ])
        if rt_key:
            keys.append(rt_key)
        needed_files = {wm[k] for k in keys}
        for fn in sorted(needed_files):
            ctx.fetch_src_file(fn)

        # Open each shard once for speed
        handles = {fn: safe_open(str(ctx.cache_dir / fn), framework="pt", device="cpu") for fn in needed_files}
        try:
            gu_list, dn_list = [], []
            for e in range(n_exp):
                gk = f"{lbase}experts.{e}.{g_nm}.weight"
                uk = f"{lbase}experts.{e}.{u_nm}.weight"
                dk = f"{lbase}experts.{e}.{d_nm}.weight"
                g_t = handles[wm[gk]].get_tensor(gk)
                u_t = handles[wm[uk]].get_tensor(uk)
                d_t = handles[wm[dk]].get_tensor(dk)
                gu_list.append(torch.cat([g_t, u_t], dim=0))
                dn_list.append(d_t)
            gu_all = torch.stack(gu_list, dim=0)
            dn_all = torch.stack(dn_list, dim=0)
        finally:
            handles.clear()
        out_names = (g_nm, u_nm, d_nm)

    rt_all = None
    if rt_key:
        with safe_open(str(ctx.cache_dir / wm[rt_key]), framework="pt", device="cpu") as sf:
            rt_all = sf.get_tensor(rt_key)
    return gu_all, dn_all, rt_all, needed_files, out_names


def bake_one_expert_layer(
    ctx: BakeContext,
    wm: dict[str, str],
    prefix: str,
    moe_infix: str,
    layout_kind: str,
    layer_idx: int,
    out_name: str,
    iters: int = 200,
    batch_experts: int = 16,
) -> None:
    if out_name in ctx.done_files:
        log(f"  [skip] {out_name} already exists")
        return

    t0 = time.time()
    gu_all, dn_all, rt_all, needed_files, (g_nm, u_nm, d_nm) = load_layer_experts(
        ctx, wm, prefix, moe_infix, layout_kind, layer_idx
    )

    E, twoI, H = gu_all.shape
    I = twoI // 2
    out_tensors = {}
    rtn_sum, best_sum, n_batches = 0.0, 0.0, 0

    for e0 in range(0, E, batch_experts):
        e1 = min(E, e0 + batch_experts)
        rt_b = rt_all[e0:e1] if rt_all is not None else None
        gu_q, gu_s, dn_q, dn_s, r_loss, b_loss = tune_expert_batch(
            gu_all[e0:e1], dn_all[e0:e1], rt_b, iters=iters, seed=42 + layer_idx * 1000 + e0
        )
        rtn_sum += r_loss
        best_sum += b_loss
        n_batches += 1
        if (e1 % 64 == 0) or e1 == E:
            log(f"    {out_name}: experts {e1}/{E} ({time.time() - t0:.1f}s)")

        for j in range(e1 - e0):
            e = e0 + j
            base = f"{prefix}layers.{layer_idx}.{moe_infix}experts.{e}."
            qw, qz, sc = gptq_pack_gpu(gu_q[j, :I, :], gu_s[j, :I, :])
            out_tensors[base + f"{g_nm}.qweight"] = qw
            out_tensors[base + f"{g_nm}.qzeros"] = qz
            out_tensors[base + f"{g_nm}.scales"] = sc

            qw, qz, sc = gptq_pack_gpu(gu_q[j, I:, :], gu_s[j, I:, :])
            out_tensors[base + f"{u_nm}.qweight"] = qw
            out_tensors[base + f"{u_nm}.qzeros"] = qz
            out_tensors[base + f"{u_nm}.scales"] = sc

            qw, qz, sc = gptq_pack_gpu(dn_q[j], dn_s[j])
            out_tensors[base + f"{d_nm}.qweight"] = qw
            out_tensors[base + f"{d_nm}.qzeros"] = qz
            out_tensors[base + f"{d_nm}.scales"] = sc

    out_path = ctx.out_dir / out_name
    save_file(out_tensors, str(out_path), metadata={"format": "pt", "xenithium_scheme": "auto_round_w4_g128_sym"})
    rtn_avg = rtn_sum / n_batches
    best_avg = best_sum / n_batches
    gain = (best_avg - rtn_avg) / max(rtn_avg, 1e-12) * 100.0
    log(f"  {out_name}: rtn={rtn_avg:.4e} -> tuned={best_avg:.4e} ({gain:+.1f}% MSE, {time.time() - t0:.1f}s)")
    ctx.emit_file(out_path, out_name)
    ctx.cleanup_shards(needed_files)


def stage_experts(
    ctx: BakeContext,
    wm: dict[str, str],
    layer_prefix: str,
    moe_infix: str,
    layout_kind: str,
    moe_layers: list[int],
    iters: int = 200,
    batch_experts: int = 16,
) -> int:
    log(
        f"=== STAGE 4: Routed Experts ({len(moe_layers)} layers, layout={layout_kind}, prefix={layer_prefix!r}) "
        f"AutoRound W4A16 (iters={iters}) ==="
    )
    for l in moe_layers:
        bake_one_expert_layer(
            ctx, wm, layer_prefix, moe_infix, layout_kind, l, f"experts-L{l:02d}.safetensors",
            iters=iters, batch_experts=batch_experts,
        )
    if "mtp.layers.0.mlp.experts.gate_up_proj" in wm:
        bake_one_expert_layer(
            ctx, wm, "mtp.", "mlp.", "fused_3d", 0, "mtp-experts.safetensors",
            iters=iters, batch_experts=batch_experts,
        )
    return len(moe_layers)


# ---------------------------------------------------------------------------
# Stage 5: Minimal Model Card
# ---------------------------------------------------------------------------
def stage_readme(ctx: BakeContext, n_layers: int, ple_mode: str, gdn4: bool, iters: int) -> None:
    model_short = ctx.src_repo.split("/")[-1]
    engine_note = (
        "**Niluthon/Xenithium v0.5.0+** (required for `ple-int4`" + (" and `--gdn-w4 int4`" if gdn4 else "") + ")"
        if (ple_mode == "int4" or gdn4)
        else "**Niluthon/Xenithium** and **nxtlvlyt/b-line**"
    )
    gdn_line = (
        "\n- **GDN linear-attention trunk (`gdn-w4.safetensors`):** `int4 g128` symmetric AutoRound (enable with `--gdn-w4 int4` to save ~0.5 GiB VRAM; BF16 weights remain in `trunk-*.safetensors` for `--gdn-w4 int8`)."
        if gdn4
        else ""
    )
    gdn_flag = " --gdn-w4 int4" if gdn4 else ""
    ple_line = (
        f"- **PLE n-gram table (`ple-{ple_mode}-00..07.safetensors`):** `{ple_mode}` rows (load in host RAM with `--ple-ram 1`)."
        if ple_mode != "skip"
        else ""
    )
    readme = f"""---
license: apache-2.0
base_model: {ctx.src_repo}
base_model_relation: quantized
pipeline_tag: image-text-to-text
tags:
- qwen4
- qwen4_moe
- auto-round
- int4
- w4a16
- xenithium
- intel-arc
---

# {model_short} — W4A16 AutoRound (Xenithium Native)

> **Loader compatibility:** Native Xenithium checkpoint — does **not** load in `transformers`, `vLLM`, `SGLang`, or `llama.cpp`. Requires {engine_note}.

GPU-calibrated **W4A16 / W4A8 AutoRound (`int4 g128 sym`, `auto_round:auto_gptq` packing)** quantization of [{ctx.src_repo}](https://huggingface.co/{ctx.src_repo}) produced with `xenithium-autoround`.

## Checkpoint Layout
- **Routed experts (`experts-L00..{n_layers - 1:02d}.safetensors` + `mtp-experts.safetensors`):** `int4 g128` symmetric, router-aligned GPU AutoRound SignSGD ({iters} iters, W4A8 SwiGLU objective).
{ple_line}{gdn_line}
- **Trunk (`trunk-00/01.safetensors`):** BF16 (embeddings, `lm_head`, GDN, QSA, HC mixers, shared experts, routers, vision tower, MTP trunk; dense matrices convert to INT8 at load time).

## Quickstart (1x Intel Arc Pro B60 24 GiB)
```bash
./xenithium-server \\
  --model /path/to/{model_short}-W4A16-AutoRound \\
  --kv int8-v4 --ple-ram 1{gdn_flag} --mtp self \\
  --context 131072 --temperature 1.0 --top-p 0.95 --top-k 20
```
"""
    p = ctx.out_dir / "README.md"
    p.write_text(readme)
    ctx.emit_file(p, "README.md")
    log("Emitted README.md")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Streaming GPU AutoRound W4A16/W4A8 quantizer for Xenithium & B-Line.")
    ap.add_argument("--src-repo", required=True, help="Source Hugging Face BF16 model repo (e.g. Agnes-AI/Agnes-3.1-Flash)")
    ap.add_argument("--dst-repo", default=None, help="Destination Hugging Face repo for streaming upload (omit with --local-only)")
    ap.add_argument("--local-only", action="store_true", help="Write quantized files to --work-dir/out without uploading to HF")
    ap.add_argument("--create-repo", action="store_true", help="Create --dst-repo on Hugging Face if it does not exist")
    ap.add_argument("--ple", choices=["int4", "int8", "skip"], default="int4", help="PLE n-gram table format (default: int4)")
    ap.add_argument("--gdn4", action="store_true", help="Also bake gdn-w4.safetensors (INT4 GDN projections for --gdn-w4 int4)")
    ap.add_argument("--iters", type=int, default=200, help="AutoRound SignSGD iterations per expert (default: 200)")
    ap.add_argument("--gdn-iters", type=int, default=200, help="AutoRound SignSGD iterations per GDN matrix (default: 200)")
    ap.add_argument("--batch-experts", type=int, default=16, help="Experts tuned simultaneously on GPU (default: 16)")
    ap.add_argument("--layer-prefix", default=None, help="Override tensor layer prefix (default: auto-detect)")
    ap.add_argument("--keep-auto-map", action="store_true", help="Keep auto_map in config.json when remapping agnes_moe -> qwen4_moe")
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/xenithium_bake"), help="Temporary working directory")
    ap.add_argument(
        "--stage",
        choices=["check", "ple", "trunk", "gdn4", "experts", "readme", "all"],
        default="all",
        help="Pipeline stage to run (default: all)",
    )
    args = ap.parse_args()

    tok = os.environ.get("HF_TOKEN")
    if not args.local_only and args.dst_repo and not tok:
        sys.exit("HF_TOKEN environment variable is required for Hugging Face uploads (or pass --local-only).")

    api = HfApi(token=tok) if tok else HfApi()

    if args.stage == "check":
        log(f"PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            log(f"GPU: {props.name} ({props.total_memory / (1024**3):.1f} GiB)")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        du = shutil.disk_usage(str(args.work_dir))
        log(f"Disk {args.work_dir}: {du.free / (1024**3):.1f} GiB free / {du.total / (1024**3):.1f} GiB total")
        if tok:
            log(f"HF whoami: {api.whoami().get('name')}, src={args.src_repo}, dst={args.dst_repo}")
        return

    if not torch.cuda.is_available():
        sys.exit("CUDA GPU is required for quantization stages.")

    if not args.local_only and args.dst_repo and args.create_repo:
        api.create_repo(repo_id=args.dst_repo, repo_type="model", exist_ok=True)
        log(f"Ensured HF repo exists: {args.dst_repo}")

    ctx = BakeContext(
        src_repo=args.src_repo,
        dst_repo=args.dst_repo,
        work_dir=args.work_dir,
        api=api,
        local_only=args.local_only,
    )
    wm = ctx.load_index()
    layer_prefix, moe_infix, layout_kind = detect_moe_layout(wm, forced_prefix=args.layer_prefix)
    moe_layers = find_moe_layers(wm, layer_prefix, moe_infix, layout_kind)
    log(
        f"Loaded weight_map ({len(wm)} tensors); detected MoE layout={layout_kind}, "
        f"prefix={layer_prefix!r}, infix={moe_infix!r}, layers={len(moe_layers)}; "
        f"{len(ctx.done_files)} output files already present"
    )
    if layer_prefix != DEFAULT_PREFIX or layout_kind != "fused_3d":
        log("NOTE: Non-Qwen4 MoE layout detected — running in experimental best-effort mode.")

    n_layers = len(moe_layers)

    if args.stage in ("ple", "all"):
        stage_ple(ctx, wm, ple_mode=args.ple)
    if args.stage in ("trunk", "all"):
        stage_trunk(
            ctx, wm, ple_mode=args.ple, gdn4=args.gdn4, keep_auto_map=args.keep_auto_map, layer_prefix=layer_prefix
        )
    if args.stage == "gdn4" or (args.stage == "all" and args.gdn4):
        stage_gdn4(ctx, wm, layer_prefix=layer_prefix, iters=args.gdn_iters)
    if args.stage in ("experts", "all"):
        n_layers = stage_experts(
            ctx, wm, layer_prefix, moe_infix, layout_kind, moe_layers, iters=args.iters, batch_experts=args.batch_experts
        )
    if args.stage in ("readme", "all"):
        stage_readme(ctx, n_layers=n_layers, ple_mode=args.ple, gdn4=args.gdn4, iters=args.iters)

    log("ALL DONE!")


if __name__ == "__main__":
    main()
