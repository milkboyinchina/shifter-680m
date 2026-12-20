#!/usr/bin/env python3
"""Host-only verification suite for Ling-3.0-tiny (bailing_hybrid) EXL3 mul1 spike.

Runs:
  1. Exact K16 memory & state audit at 4K / 32K / 131K vs K16 8 GB VRAM + 18.4 GB GTT.
  2. Python golden reference tests:
       - KDA per-k-channel gated delta recurrence (safe_gate, lower_bound=-5):
         streaming 1-token vs multi-token sequential equivalence.
       - MLA matrix-absorbed (compressed FP16 KV 576 dims) vs naive expanded attention
         equivalence (interleaved RoPE + head-wise sigmoid gate).
       - DeepSeek-V3-style group-limited sigmoid MoE router (128 experts, top-8,
         n_group=8, topk_group=4, route_scale=2.5, expert_bias).
  3. Deterministic synthetic EXL3 mul1 safetensors fixture generation + C++ Checkpoint
     loader positive & negative validation tests (mul1 required, mcg rejected,
     uniform 3/4-bit routed experts, 3/4/5-bit lm_head).
  4. serve.py bailing_hybrid EOS/model_type detection check (Qwen4-invariant).
"""
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact K16 Memory & State Audit (inclusionAI/Ling-3.0-tiny)
# ---------------------------------------------------------------------------
def run_memory_audit():
    L = 24
    L_kda = 18
    L_mla = 6
    H = 1536
    V = 157184
    dense_ff = 4608
    moe_ff = 512
    shared_ff = 512
    E = 128
    heads = 16
    head_dim = 128
    q_lora = 256
    kv_lora = 512
    qk_nope = 128
    qk_rope = 64
    v_dim = 128
    conv_k = 4

    # Dense weights uploaded to GPU (INT8 = 1 B/param + 2 B/row scale; BF16/FP16 = 2 B/param)
    # KDA per layer: qkv(6144x1536), f(2048x1536), g(2048x1536), o(1536x2048) in INT8;
    #                b(16x1536), conv(4x6144), o_norm(128) in BF16; A_log(16), dt_bias(2048) in F32
    kda_dense_i8 = (6144 + 2048 + 2048) * H + H * 2048
    kda_dense_bf16 = (16 * H + 4 * 6144 + 128) * 2
    kda_dense_f32 = (16 + 2048) * 4
    kda_per_layer = kda_dense_i8 + kda_dense_bf16 + kda_dense_f32

    # MLA per layer: q_a(256x1536), q_b(3072x256), kv_a_pad(640x1536), dense(1536x2048) in INT8;
    #                W_UK_T(16*512*128) + W_UV(16*128*512) in FP16; g_proj(16x1536), norms in BF16
    mla_dense_i8 = (q_lora * H) + (heads * (qk_nope + qk_rope) * q_lora) + (640 * H) + (H * heads * v_dim)
    mla_kvb_fp16 = (heads * kv_lora * qk_nope + heads * v_dim * kv_lora) * 2
    mla_dense_bf16 = (heads * H + q_lora + kv_lora) * 2
    mla_per_layer = mla_dense_i8 + mla_kvb_fp16 + mla_dense_bf16

    # Layer 0 dense MLP: gate_up(9216x1536), down(1536x4608) in INT8
    l0_mlp = (2 * dense_ff * H) + (H * dense_ff)

    # Layers 1..23 MoE dense: router(128x1536 BF16), expert_bias(128 F32), shared(1024x1536 + 1536x512 INT8)
    moe_dense_per_layer = (E * H * 2) + (E * 4) + (2 * shared_ff * H + H * shared_ff)

    # Layer norms (48 * 1536 + 1536) in BF16
    norms_bytes = (2 * L + 1) * H * 2

    dense_gpu_bytes = L_kda * kda_per_layer + L_mla * mla_per_layer + l0_mlp + (L - 1) * moe_dense_per_layer + norms_bytes

    # Routed MoE experts in native EXL3 mul1 (23 layers * 128 experts * 3 * 512 * 1536 params)
    routed_params = (L - 1) * E * 3 * moe_ff * H
    # suh + svh per expert: 2 * (H + moe_ff) + (moe_ff + H) = 3 * (H + moe_ff) FP16
    routed_scales = (L - 1) * E * 3 * (H + moe_ff) * 2
    routed_exl3_3b = routed_params * 3 // 8 + routed_scales
    routed_exl3_4b = routed_params * 4 // 8 + routed_scales

    # lm_head in native EXL3 mul1 (157184 * 1536)
    head_params = V * H
    head_scales = (V + H) * 2
    head_exl3_4b = head_params * 4 // 8 + head_scales
    head_exl3_5b = head_params * 5 // 8 + head_scales

    # Embeddings (host mmap'd, NOT in GPU VRAM/GTT)
    embed_bf16 = V * H * 2
    embed_exl3_6b = V * (H // 256) * (1 + 16 * 6) * 2  # ngram_codec 6bpw

    # Recurrent & conv state (constant wrt context!)
    kda_state_bytes = L_kda * heads * head_dim * head_dim * 4  # 18.0 MiB
    conv_state_bytes = L_kda * 3 * (3 * heads * head_dim) * 4  # 1.266 MiB

    # Prefill scratch (chunk = 512 default; 1024/2048 via ENGINE_LING_CHUNK)
    mla_part_bytes = 64 * heads * (kv_lora + 2) * 4
    assert mla_part_bytes == 2105344

    def scratch_for(tmax):
        M = tmax * 8
        return (
            tmax * (2 * H * 4 + 5120 + 2 * 6144 * 4 + 2 * 2048 * 4 + 16 * 4 + 2048 * 4
                    + 2 * 256 * 4 + 3072 * 4 + 640 * 4 + 16 * 576 * 4 + 16 * 512 * 4 + 16 * 4
                    + H * 4 + 2 * dense_ff * 4 + E * 4 + 8 * 4 + 9 * 4 + 2 * shared_ff * 4 + H * 4)
            + M * (4608 + 2 * moe_ff * 4 + H * 4 + 12)
            + mla_part_bytes
            + tmax * 9472
        )

    Tmax = 512
    scratch_bytes = scratch_for(Tmax)
    # ENGINE_LING_CHUNK growth is linear in Tmax: scratch and io_embed deltas.
    assert scratch_for(1024) - scratch_for(512) == 184305664
    assert scratch_for(2048) - scratch_for(1024) == 368611328
    assert 512 * H * 4 == 3 * 1024 * 1024  # io_embed per 512-token step

    print("=== K16 MEMORY & STATE AUDIT (inclusionAI/Ling-3.0-tiny, bailing_hybrid) ===")
    mib = 1024 * 1024
    gib = 1024 * mib
    print(f"Dense GPU weights (INT8/BF16/FP16): {dense_gpu_bytes / mib:8.2f} MiB ({dense_gpu_bytes / gib:.3f} GiB)")
    print(f"  - 18x KDA dense:                  {L_kda * kda_per_layer / mib:8.2f} MiB")
    print(f"  -  6x MLA dense (incl FP16 W_UK/V):{L_mla * mla_per_layer / mib:7.2f} MiB")
    print(f"  -  1x Dense MLP + 23x MoE dense:  {(l0_mlp + (L - 1) * moe_dense_per_layer) / mib:8.2f} MiB")
    print(f"Routed EXL3 experts (3-bit mul1):   {routed_exl3_3b / gib:8.3f} GiB ({routed_params / 1e9:.3f}B params)")
    print(f"Routed EXL3 experts (4-bit mul1):   {routed_exl3_4b / gib:8.3f} GiB")
    print(f"lm_head EXL3 (4-bit / 5-bit mul1):  {head_exl3_4b / mib:8.2f} MiB / {head_exl3_5b / mib:.2f} MiB")
    print(f"Host mmap embeddings (BF16 / 6bpw): {embed_bf16 / mib:8.2f} MiB / {embed_exl3_6b / mib:.2f} MiB")
    print(f"KDA recurrent + conv state:         {(kda_state_bytes + conv_state_bytes) / mib:8.2f} MiB (18.00 + 1.27 MiB)")
    print(f"MLA split-K partial:                {mla_part_bytes / mib:8.2f} MiB")
    for tmax in (512, 1024, 2048):
        print(f"Prefill scratch (chunk={tmax:4d}):      {scratch_for(tmax) / mib:8.2f} MiB "
              f"(+ io_embed {tmax * H * 4 / mib:.2f} MiB)")
    print("")
    base_4b = dense_gpu_bytes + routed_exl3_4b + head_exl3_5b + kda_state_bytes + conv_state_bytes + scratch_bytes
    base_3b = dense_gpu_bytes + routed_exl3_3b + head_exl3_4b + kda_state_bytes + conv_state_bytes + scratch_bytes
    for ctx in (4096, 32768, 131072):
        kv_comp = L_mla * ctx * (kv_lora + qk_rope) * 2
        kv_exp = L_mla * ctx * heads * (qk_nope + qk_rope + v_dim) * 2
        tot_4b = base_4b + kv_comp
        tot_3b = base_3b + kv_comp
        print(f"ctx={ctx:6d}: MLA compressed KV={kv_comp/mib:7.2f} MiB (vs expanded {kv_exp/mib:8.2f} MiB) | "
              f"GPU total 4b={tot_4b/gib:.3f} GiB, 3b={tot_3b/gib:.3f} GiB (K16 budget: 26.4 GiB = 8 VRAM + 18.4 GTT)")
        assert tot_4b < 12.0 * gib, "Unexpectedly large footprint!"
    print("PASS [memory_audit]: fits comfortably inside K16 8 GB VRAM + 18.4 GB GTT at 4K/32K/131K!\n")


def test_ling_counter_sizing(repo_root):
    """Regression for F-04: group.comp always writes 256 counter entries."""
    ling_path = os.path.join(repo_root, "src", "ling.hpp")
    group_path = os.path.join(repo_root, "src", "shaders", "group.comp")
    with open(ling_path, "r", encoding="utf-8") as f:
        ling = f.read()
    with open(group_path, "r", encoding="utf-8") as f:
        group = f.read()

    assert "layout(local_size_x = 256) in;" in group
    assert "U32(p.cnt).v[t] = c[t];" in group
    assert "U32(p.off).v[t] = o[t];" in group
    expr = r'reg\("(cnt|off)",\s*std::max<uint32_t>\(256u,\s*c\.experts\)\s*\*\s*4u\);'
    assert len(re.findall(expr, ling)) == 2, "cnt/off must both use max(256, E) * 4"
    assert 'reg("cnt", uint64_t(c.experts) * 4u);' not in ling
    assert 'reg("off", uint64_t(c.experts) * 4u);' not in ling

    for experts in (8, 128, 256, 512):
        cnt_bytes = max(256, experts) * 4
        off_bytes = max(256, experts) * 4
        assert cnt_bytes >= 256 * 4 and off_bytes >= 256 * 4
        assert cnt_bytes == off_bytes
    e = 128
    cnt_bytes = max(256, e) * 4
    off_bytes = max(256, e) * 4
    assert cnt_bytes == 1024 and off_bytes == 1024
    assert 2 * (cnt_bytes - e * 4) == 1024
    print("PASS [ling_counter_sizing]: E=128 cnt=1024 B off=1024 B (+1024 B total); "
          "group.comp remains local_size_x=256")


def test_ling_prefill_config(repo_root):
    """P2-T1: ENGINE_LING_CHUNK / ENGINE_LING_POS_SCHEDULE gates and defaults."""
    ling_path = os.path.join(repo_root, "src", "ling.hpp")
    model_path = os.path.join(repo_root, "src", "model.hpp")
    with open(ling_path, "r", encoding="utf-8") as f:
        ling = f.read()
    with open(model_path, "r", encoding="utf-8") as f:
        model = f.read()

    # Source contract: env names, 2048 clamp, default 512, schedule parsing.
    assert 'ling_env_u32("ENGINE_LING_CHUNK", 512u)' in ling
    assert 'std::min<uint32_t>(chunkEnv, 2048u)' in ling
    assert "ENGINE_LING_POS_SCHEDULE" in ling
    assert 'std::strcmp(sched, "mid")' in ling and 'std::strcmp(sched, "flat")' in ling
    assert "uint32_t lingPosSchedule_ = 0;" in model
    # Per-MLA-layer submit boundaries must survive the chunk change.
    assert ling.count('ling_submit_wait(chunkStart, T, mlaIdx, "prefill_chunk"') == 2

    def chunk_cap(chunk_env, capacity=131072, opt_chunk=4096):
        return min(opt_chunk, min(min(int(chunk_env), 2048), max(1, capacity)))

    def max_t(chunk, schedule, pos):
        m = chunk
        if schedule != "flat":
            if pos >= 65536:
                m = min(m, 32)
            elif pos >= 16384:
                m = min(m, 64)
            elif pos >= 4096:
                m = min(m, 128)
            elif pos >= 1536 and schedule == "strict":
                m = min(m, 256)
        return m

    # Defaults keep da33d19 behavior: chunk 512 + strict chart.
    assert chunk_cap(512) == 512
    assert [max_t(512, "strict", p) for p in (0, 1535, 1536, 4095, 4096, 16384, 65536)] == \
        [512, 512, 256, 256, 128, 64, 32]
    # P2-T2 bundle: chunk 1024 + mid keeps 1024 below pos 4096, old caps above.
    assert chunk_cap(1024) == 1024
    assert [max_t(1024, "mid", p) for p in (0, 1536, 4095, 4096, 16384, 65536)] == \
        [1024, 1024, 1024, 128, 64, 32]
    # Flat keeps the full chunk everywhere (only after a measured TDR check).
    assert [max_t(2048, "flat", p) for p in (0, 4096, 16384, 65536, 131072)] == [2048] * 5
    # Clamps.
    assert chunk_cap(999999) == 2048
    assert chunk_cap(2048, capacity=1024) == 1024
    assert chunk_cap(1024, opt_chunk=256) == 256
    print("PASS [ling_prefill_config]: chunk default 512 (max 2048), strict|mid|flat schedule; "
          "per-MLA-layer submits preserved")


def test_ling_dense_exl3_contract(repo_root):
    """P3-T1: native dense EXL3 registration, dispatch, and record bounds."""
    ling_path = os.path.join(repo_root, "src", "ling.hpp")
    loader_path = os.path.join(repo_root, "src", "exl3_ling.hpp")

    def read(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    ling = read(ling_path)
    loader = read(loader_path)
    gemv = read(os.path.join(repo_root, "src", "shaders", "exl3_gemv.comp"))
    gemm = read(os.path.join(repo_root, "src", "shaders", "exl3_gemm_rdna2.comp"))
    newq = read(os.path.join(repo_root, "src", "shaders", "ling_exl3_quant_rdna2.comp"))

    # Loader: env gates, zero-copy registration, split gate/up, non-128 fallback.
    assert "ENGINE_LING_DENSE_I8" in loader
    assert "ENGINE_LING_DENSE_EXL3_MIN_N" in loader
    assert "native_exl3=%u fallback_i8=%u" in loader
    assert "(N % 128u) != 0u || (K % 128u) != 0u" in loader
    assert 'exl3_ok(hfP + "attention.kv_a_proj_with_mqa", 640u)' in loader
    assert 'reg_exl3(shP + "mlp.gate"' in loader and 'reg_exl3(shP + "mlp.up"' in loader
    assert 'reg_exl3(shP + "moe.shared.gate"' in loader
    assert 'reg_exl3(shP + "moe.shared.up"' in loader
    assert 'direct_[name + ".trellis"] = {tr.data, tr.size};' in loader

    # Runtime: wide quant path, dense cnt/off, native dispatch and fallback.
    assert 'reg("exl3_a_dense", uint64_t(Tmax) * 9472u);' in ling
    assert 'denseCnt_ = gpu_.alloc_host(8u' in ling
    assert 'pipe_["exl3_quant_4608_r1"] = mk("ling_exl3_quant_rdna2"' in ling
    assert 'pipe_["exl3_quant_2048_r1"]' in ling and 'pipe_["exl3_quant_256_r1"]' in ling
    assert "if (w.codec == sq::Codec::EXL3)" in ling
    assert 'ck_.has_weight(p + "mlp.up")' in ling
    assert 'ck_.has_weight(p + "moe.shared.up")' in ling

    # Record bounds: every K fits its activation-record stride.
    for K in (256, 512, 1536, 2048):
        assert 16 + 2 * K <= 4608, K
    assert 16 + 2 * 4608 == 9232 and 9232 <= 9472

    # Bias correction must not depend on K (gemv biasTerm / gemm tokBias).
    for src, tag in ((gemv, "biasTerm"), (gemm, "tokBias")):
        lines = [ln for ln in src.splitlines()
                 if tag in ln and "=" in ln and not ln.strip().startswith("shared")]
        assert lines, tag
        assert all("p.K" not in ln for ln in lines), (tag, lines)

    # New quantizer is additive, fixed 256 threads, and has no cooperative matrix.
    assert "layout(local_size_x = 256) in;" in newq
    assert "const uint WAVES = 8u;" in newq
    assert "GL_KHR_cooperative_matrix" not in newq
    print("PASS [ling_dense_exl3]: native dense registration + split gate/up + K<=2048/4608 "
          "quant paths, K-independent bias, 0 cooperative-matrix hits")


def test_ling_profile_contract(repo_root):
    """Host-only contract checks for the opt-in P0-T1 instrumentation."""
    with open(os.path.join(repo_root, "src", "ling.hpp"), "r", encoding="utf-8") as f:
        src = f.read()
    for env_name in ("ENGINE_LING_PROFILE", "ENGINE_LING_PROFILE_HIST"):
        assert f'ling_env_enabled("{env_name}")' in src
    assert "return lingProf_.enabled || opt_.timing;" in src
    assert "stamps_.size() > 1" in src
    assert "gpu_.read_ts(uint32_t(stamps_.size()))" in src
    assert "if (stamps_.size() >= LingMaxTimestamps)" in src
    assert "ling_submit_wait(callPos, 1u, mlaIdx, \"hidden\", 0, tokenIndex);" in src
    assert "ling_submit_wait(chunkStart, T, mlaIdx, \"prefill_chunk\", chunk, 0);" in src
    assert "event=decode_avg" in src and "lingProf_.decodeSamples == 255" in src
    assert "uint64_t(lingProf_.histLayers) * c.experts * 4u" in src

    required_stages = (
        "norm", "comb_norm", "comb", "embed_copy",
        "kda.qkv", "kda.f", "kda.g", "kda.b", "kda.conv", "kda.rec", "kda.o",
        "mla.q_a", "mla.q_a_norm", "mla.q_b", "mla.kv_a", "mla.g_proj", "mla.prep",
        "mla.abs_q", "mla.attn", "mla.proj_v", "mla.dense",
        "mlp.gate_up", "mlp.down", "mlp.comb",
        "moe.router", "moe.topk", "moe.shared", "moe.group",
        "moe.exl3_q_g", "moe.exl3_gate", "moe.exl3_q_u", "moe.exl3_up",
        "moe.exl3_q_d", "moe.exl3_down", "moe.combine",
        "head.norm", "head.quant", "head.lm_head",
    )
    missing = [s for s in required_stages if f'ling_stamp("{s}")' not in src]
    assert not missing, f"missing Ling profile stages: {missing}"
    print("PASS [ling_profile_contract]: all 38 stage labels, env gates, timestamp guards, "
          "hidden drain, histogram staging, and decode average present")


# ---------------------------------------------------------------------------
# 2. Python Golden Reference (KDA, MLA matrix-absorbed vs naive, Group-TopK)
# ---------------------------------------------------------------------------
def rmsnorm(x, w, eps=1e-6):
    v = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(v + eps)) * w


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def silu(x):
    return x * sigmoid(x)


def apply_rope_interleave(x, pos, theta=6000000.0):
    # x: [..., d] (d = 64)
    d = x.shape[-1]
    half = d // 2
    xe = x[..., 0::2]
    xo = x[..., 1::2]
    idx = np.arange(half, dtype=np.float64)
    ang = float(pos) * (theta ** (-2.0 * idx / d))
    c = np.cos(ang).astype(np.float32)
    s = np.sin(ang).astype(np.float32)
    return np.concatenate([xe * c - xo * s, xo * c + xe * s], axis=-1)


def test_kda_golden():
    rng = np.random.default_rng(42)
    T, H, D = 7, 4, 128
    C = 3 * H * D
    qkv_in = rng.standard_normal((T, C)).astype(np.float32) * 0.2
    conv_w = rng.standard_normal((4, C)).astype(np.float32) * 0.2
    f_in = rng.standard_normal((T, H, D)).astype(np.float32) * 0.5
    b_in = rng.standard_normal((T, H)).astype(np.float32) * 0.5
    g_out = rng.standard_normal((T, H, D)).astype(np.float32) * 0.5
    a_log = np.log(rng.uniform(1.0, 8.0, size=(H,))).astype(np.float32)
    dt_bias = rng.standard_normal((H, D)).astype(np.float32) * 0.1
    o_norm_w = rng.uniform(0.5, 1.5, size=(D,)).astype(np.float32)
    eps = 1e-6
    lower_bound = -5.0

    def run_seq(qkv_seq, f_seq, b_seq, g_seq, ring, S):
        outs = []
        for t in range(qkv_seq.shape[0]):
            xc = qkv_seq[t]
            u = conv_w[0] * ring[0] + conv_w[1] * ring[1] + conv_w[2] * ring[2] + conv_w[3] * xc
            ring = np.stack([ring[1], ring[2], xc], axis=0)
            y = silu(u)
            q = y[: H * D].reshape(H, D)
            k = y[H * D : 2 * H * D].reshape(H, D)
            v = y[2 * H * D :].reshape(H, D)
            q = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + eps) * (1.0 / math.sqrt(D))
            k = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + eps)
            a_exp = np.exp(a_log)[:, None]
            log_g = lower_bound * sigmoid(a_exp * (f_seq[t] + dt_bias))
            gd = np.exp(log_g)  # [H, D]
            beta = sigmoid(b_seq[t])[:, None]  # [H, 1]
            S = S * gd[:, :, None]
            kv = np.einsum("hi,hij->hj", k, S)
            delta = (v - kv) * beta
            S = S + np.einsum("hi,hj->hij", k, delta)
            o = np.einsum("hi,hij->hj", q, S)
            o = rmsnorm(o, o_norm_w, eps) * sigmoid(g_seq[t])
            outs.append(o)
        return np.stack(outs, axis=0), ring, S

    # Full chunk vs 1-token streaming
    out_batch, ring_b, S_b = run_seq(qkv_in, f_in, b_in, g_out, np.zeros((3, C), np.float32), np.zeros((H, D, D), np.float32))
    ring_s = np.zeros((3, C), np.float32)
    S_s = np.zeros((H, D, D), np.float32)
    outs_s = []
    for t in range(T):
        ot, ring_s, S_s = run_seq(qkv_in[t : t + 1], f_in[t : t + 1], b_in[t : t + 1], g_out[t : t + 1], ring_s, S_s)
        outs_s.append(ot[0])
    out_stream = np.stack(outs_s, axis=0)
    diff = float(np.max(np.abs(out_batch - out_stream)))
    sdiff = float(np.max(np.abs(S_b - S_s)))
    assert diff < 1e-6 and sdiff < 1e-6, f"KDA mismatch: {diff}, {sdiff}"
    print(f"PASS [kda_golden]: batch vs streaming max_diff={diff:.2e}, state_diff={sdiff:.2e}")


def test_mla_absorbed_vs_naive():
    rng = np.random.default_rng(123)
    T = 6
    heads = 4
    kv_lora = 512
    nope = 128
    rope = 64
    v_dim = 128
    scale = 1.0 / math.sqrt(nope + rope)

    q_nope = rng.standard_normal((T, heads, nope)).astype(np.float32) * 0.2
    q_rope_raw = rng.standard_normal((T, heads, rope)).astype(np.float32) * 0.2
    c_kv = rng.standard_normal((T, kv_lora)).astype(np.float32) * 0.2
    k_pe_raw = rng.standard_normal((T, rope)).astype(np.float32) * 0.2
    w_uk = rng.standard_normal((heads, nope, kv_lora)).astype(np.float32) * 0.1
    w_uv = rng.standard_normal((heads, v_dim, kv_lora)).astype(np.float32) * 0.1
    g_gate = rng.standard_normal((T, heads)).astype(np.float32)

    q_rope = np.stack([apply_rope_interleave(q_rope_raw[t], t) for t in range(T)], axis=0)
    k_pe = np.stack([apply_rope_interleave(k_pe_raw[t], t) for t in range(T)], axis=0)

    # Naive expanded MLA
    k_nope = np.einsum("tc,hdc->thd", c_kv, w_uk)
    v_exp = np.einsum("tc,hdc->thd", c_kv, w_uv)
    q_full = np.concatenate([q_nope, q_rope], axis=-1)
    k_full = np.concatenate([k_nope, np.broadcast_to(k_pe[:, None, :], (T, heads, rope))], axis=-1)
    out_naive = np.zeros((T, heads, v_dim), dtype=np.float32)
    for t in range(T):
        scores = np.einsum("hd,shd->hs", q_full[t], k_full[: t + 1]) * scale
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        out_naive[t] = np.einsum("hs,shd->hd", probs, v_exp[: t + 1]) * sigmoid(g_gate[t])[:, None]

    # Matrix-absorbed MLA over compressed (c_kv, k_pe)
    w_uk_t = np.transpose(w_uk, (0, 2, 1))  # [heads, kv_lora, nope]
    q_abs_lat = np.einsum("thd,hcd->thc", q_nope, w_uk_t)
    q_abs = np.concatenate([q_abs_lat, q_rope], axis=-1)
    kv_comp = np.concatenate([c_kv, k_pe], axis=-1)  # [T, 576]
    out_abs = np.zeros((T, heads, v_dim), dtype=np.float32)
    for t in range(T):
        scores = np.einsum("hc,sc->hs", q_abs[t], kv_comp[: t + 1]) * scale
        scores -= np.max(scores, axis=-1, keepdims=True)
        probs = np.exp(scores)
        probs /= np.sum(probs, axis=-1, keepdims=True)
        o_lat = np.einsum("hs,sc->hc", probs, c_kv[: t + 1])
        out_abs[t] = np.einsum("hc,hdc->hd", o_lat, w_uv) * sigmoid(g_gate[t])[:, None]

    diff = float(np.max(np.abs(out_naive - out_abs)))
    assert diff < 1e-5, f"MLA absorbed vs naive mismatch: {diff}"
    print(f"PASS [mla_golden]: matrix-absorbed vs naive expanded max_diff={diff:.2e}")


def _mla_naive(q, kv, pos0, scale, kv_lora):
    """Reference matrix-absorbed attention; q=[T,H,A], kv=[N,A]."""
    T, H, A = q.shape
    out = np.zeros((T, H, kv_lora), dtype=np.float64)
    for t in range(T):
        npos = pos0 + t + 1
        for h in range(H):
            scores = (q[t, h] @ kv[:npos].T) * scale
            scores -= np.max(scores)
            w = np.exp(scores)
            w /= np.sum(w)
            out[t, h] = w @ kv[:npos, :kv_lora]
    return out


def _mla_online_update(m, l, acc, score, row, kv_lora):
    m_new = max(m, score)
    alpha = 0.0 if m <= -1e29 else float(np.exp(m - m_new))
    w = 0.0 if score <= -1e29 else float(np.exp(score - m_new))
    l = l * alpha + w
    acc = acc * alpha + w * row[:kv_lora]
    return m_new, l, acc


def _mla_split_part(q_row, rows, scale, kv_lora):
    m = -1e30
    l = 0.0
    acc = np.zeros(kv_lora, dtype=np.float64)
    for row in rows:
        score = float(q_row @ row) * scale
        m, l, acc = _mla_online_update(m, l, acc, score, row, kv_lora)
    return m, l, acc


def _mla_merge_parts(parts, kv_lora):
    valid = [p for p in parts if p[0] > -1e29]
    if not valid:
        return np.zeros(kv_lora, dtype=np.float64)
    mmax = max(p[0] for p in valid)
    denom = sum(p[1] * np.exp(p[0] - mmax) for p in valid)
    if denom <= 0.0:
        return np.zeros(kv_lora, dtype=np.float64)
    out = np.zeros(kv_lora, dtype=np.float64)
    for m, l, acc in valid:
        out += (np.exp(m - mmax) / denom) * acc
    return out


def _mla_query_blocked(q, kv, pos0, T, scale, kv_lora, bm=2, bn=16):
    """Mirror the shared-KV prefill shader, including per-query causal tails."""
    out = np.zeros((T, q.shape[1], kv_lora), dtype=np.float64)
    for t0 in range(0, T, bm):
        queries = min(bm, T - t0)
        heads = q.shape[1]
        npos = [pos0 + t0 + qi + 1 for qi in range(queries)]
        max_n = pos0 + t0 + queries
        m = np.full((queries, heads), -1e30, dtype=np.float64)
        l = np.zeros((queries, heads), dtype=np.float64)
        acc = np.zeros((queries, heads, kv_lora), dtype=np.float64)
        for block in range(0, max_n, bn):
            cnt = min(bn, max_n - block)
            for qi in range(queries):
                for h in range(heads):
                    for j in range(cnt):
                        pos = block + j
                        if pos >= npos[qi]:
                            break
                        row = kv[pos]
                        score = float(q[t0 + qi, h] @ row) * scale
                        m[qi, h], l[qi, h], acc[qi, h] = _mla_online_update(
                            m[qi, h], l[qi, h], acc[qi, h], score, row, kv_lora)
        for qi in range(queries):
            for h in range(heads):
                if l[qi, h] > 0.0:
                    out[t0 + qi, h] = acc[qi, h] / l[qi, h]
    return out


def test_mla_p1_shared_and_causal():
    """Golden shared-KV block and query-block causal tests."""
    rng = np.random.default_rng(20261219)
    heads, kv_lora, rope = 4, 16, 2
    abs_dim = kv_lora + rope
    scale = 1.0 / math.sqrt(abs_dim)
    checked = 0
    for T in (1, 2, 3, 15, 16, 17):
        for pos0 in (0, 1, 15, 16, 33, 128):
            q = rng.standard_normal((T, heads, abs_dim)).astype(np.float64) * 0.4
            kv = rng.standard_normal((pos0 + T + 1, abs_dim)).astype(np.float64) * 0.4
            ref = _mla_naive(q, kv, pos0, scale, kv_lora)
            got = _mla_query_blocked(q, kv, pos0, T, scale, kv_lora)
            diff = float(np.max(np.abs(ref - got)))
            assert diff < 1e-10, f"causal/block mismatch T={T} pos0={pos0}: {diff}"
            checked += 1
    print(f"PASS [mla_p1_shared_causal]: {checked} cases, BN=16/BM=2, max_diff<1e-10")


def test_mla_p1_splitk_merge():
    """Golden split-K merge over boundary lengths and empty tail splits."""
    rng = np.random.default_rng(20261220)
    heads, kv_lora, rope = 4, 16, 2
    abs_dim = kv_lora + rope
    scale = 1.0 / math.sqrt(abs_dim)
    checked = 0
    for npos in (1, 15, 16, 17, 33, 129, 513):
        q = rng.standard_normal((heads, abs_dim)).astype(np.float64) * 0.4
        kv = rng.standard_normal((npos, abs_dim)).astype(np.float64) * 0.4
        ref = _mla_naive(q[None, :, :], kv, npos - 1, scale, kv_lora)[0]
        for splits in (1, 4, 8, 16, 64):
            chunk = (npos + splits - 1) // splits
            parts_by_head = []
            for h in range(heads):
                parts = []
                for split in range(splits):
                    start = split * chunk
                    end = min(npos, start + chunk)
                    parts.append(_mla_split_part(q[h], kv[start:end], scale, kv_lora))
                parts_by_head.append(parts)
            got = np.stack([_mla_merge_parts(parts, kv_lora) for parts in parts_by_head])
            diff = float(np.max(np.abs(ref - got)))
            assert diff < 1e-10, f"split-K mismatch npos={npos} S={splits}: {diff}"
            checked += 1
    # Extreme score magnitudes exercise stable max/exp rescaling and empty tails.
    npos, splits = 513, 64
    q = rng.standard_normal((heads, abs_dim)).astype(np.float64) * 30.0
    kv = rng.standard_normal((npos, abs_dim)).astype(np.float64) * 30.0
    ref = _mla_naive(q[None, :, :], kv, npos - 1, scale, kv_lora)[0]
    chunk = (npos + splits - 1) // splits
    got = np.stack([
        _mla_merge_parts([
            _mla_split_part(q[h], kv[min(npos, s * chunk):min(npos, (s + 1) * chunk)],
                            scale, kv_lora)
            for s in range(splits)
        ], kv_lora)
        for h in range(heads)
    ])
    assert np.isfinite(got).all(), "non-finite split-K extreme-score result"
    diff = float(np.max(np.abs(ref - got)))
    assert diff < 1e-8, f"extreme-score split-K mismatch: {diff}"
    print(f"PASS [mla_p1_splitk_merge]: {checked} boundary cases + extreme scores, "
          f"max_diff<1e-8, empty-tail m=-1e30 handled")


def test_mla_p1_shader_contract(repo_root):
    """Static contract for additive shaders, LDS limits, and legacy fallback."""
    shader_dir = os.path.join(repo_root, "src", "shaders")
    names = ("ling_mla_attn_dec_rdna2.comp", "ling_mla_merge_rdna2.comp",
             "ling_mla_attn_pf_rdna2.comp")
    for name in names:
        with open(os.path.join(shader_dir, name), "r", encoding="utf-8") as f:
            src = f.read()
        assert "GL_KHR_cooperative_matrix" not in src
        assert "subgroupAdd" in src or name.endswith("merge_rdna2.comp")
    with open(os.path.join(shader_dir, "ling_mla_attn_dec_rdna2.comp"), "r", encoding="utf-8") as f:
        dec = f.read()
    with open(os.path.join(shader_dir, "ling_mla_attn_pf_rdna2.comp"), "r", encoding="utf-8") as f:
        pf = f.read()
    assert "const uint BN = 16u;" in dec and "const uint STRIDE = 580u;" in dec
    assert "sKV[BN][STRIDE]" in dec
    assert "const uint BM = 2u;" in pf and "const uint BN = 16u;" in pf
    assert "if (pos >= nPos[qi]) break;" in pf
    assert "ENGINE_LING_MLA_LEGACY" not in dec
    with open(os.path.join(repo_root, "src", "ling.hpp"), "r", encoding="utf-8") as f:
        ling = f.read()
    assert 'ling_env_enabled("ENGINE_LING_MLA_LEGACY")' in ling
    assert 'pipe_["ling_mla_attn_dec"]' in ling
    assert 'pipe_["ling_mla_merge"]' in ling
    assert 'pipe_["ling_mla_attn_pf"]' in ling
    assert 'reg("mla_part", uint64_t(64u) * c.heads * (c.kvLoraRank + 2u) * 4u);' in ling
    assert "if (!lingMlaLegacy_)" in ling
    assert "(nPos + 127u) / 128u" in ling
    print("PASS [mla_p1_shader_contract]: additive shaders, BN=16/STRIDE=580/BM=2, "
          "adaptive split-K, legacy-only scratch, and zero cooperative-matrix hits")


def test_group_topk_golden():
    rng = np.random.default_rng(7)
    E, K, n_group, topk_group, scale = 128, 8, 8, 4, 2.5
    logits = rng.standard_normal(E).astype(np.float32)
    bias = rng.standard_normal(E).astype(np.float32) * 0.25
    scores = sigmoid(logits)
    routed = scores + bias
    grp = routed.reshape(n_group, E // n_group)
    grp_scores = np.sum(np.sort(grp, axis=-1)[:, -2:], axis=-1)
    top_grps = np.argsort(-grp_scores)[:topk_group]
    mask = np.zeros(n_group, dtype=bool)
    mask[top_grps] = True
    masked = np.where(np.repeat(mask, E // n_group), routed, -1e30)
    sel = np.argsort(-masked)[:K]
    picked = scores[sel]
    wts = picked / (np.sum(picked) + 1e-20) * scale
    assert len(sel) == K and abs(float(np.sum(wts)) - scale) < 1e-5
    for idx in sel:
        assert mask[idx // (E // n_group)], "Selected expert outside topk_group!"
    print(f"PASS [moe_router_golden]: E=128/K=8/n_group=8/topk_group=4 sum(wts)={float(np.sum(wts)):.6f}")


# ---------------------------------------------------------------------------
# 3. Synthetic EXL3 mul1 safetensors fixture + C++ Checkpoint loader tests
# ---------------------------------------------------------------------------
def write_safetensors(path, tensors):
    # tensors: dict[name -> (dtype_str, shape_tuple, bytes)]
    header = {}
    offset = 0
    blobs = []
    for name, (dt, shape, data) in tensors.items():
        n = len(data)
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + n]}
        blobs.append(data)
        offset += n
    hbytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def f32_to_bf16_bytes(arr):
    u = arr.astype(np.float32).view(np.uint32)
    bf = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)
    return bf.tobytes()


def add_exl3_dummy(tensors, prefix, N, K, bits=4, add_mul1=True, add_mcg=False):
    KT, NT = K // 16, N // 16
    tr = np.zeros((KT, NT, 16 * bits), dtype=np.int16)
    su = np.ones((K,), dtype=np.float16)
    sv = np.ones((N,), dtype=np.float16)
    tensors[f"{prefix}.trellis"] = ("I16", tr.shape, tr.tobytes())
    tensors[f"{prefix}.suh"] = ("F16", su.shape, su.tobytes())
    tensors[f"{prefix}.svh"] = ("F16", sv.shape, sv.tobytes())
    if add_mul1:
        tensors[f"{prefix}.mul1"] = ("I32", (1,), np.zeros((1,), dtype=np.int32).tobytes())
    if add_mcg:
        tensors[f"{prefix}.mcg"] = ("I32", (1,), np.zeros((1,), dtype=np.int32).tobytes())


def build_synthetic_fixture(out_dir, codebook_cfg="mul1", per_tensor_mul1=True,
                            inject_mcg_tensor=False, nonuniform_expert=False, head_bits=4,
                            fused_kda=False, single_shard=False, vocab_size=256, head_pad_n=None):
    os.makedirs(out_dir, exist_ok=True)
    H, V, L, heads, head_dim = 256, vocab_size, 4, 2, 128
    head_n = head_pad_n if head_pad_n is not None else V
    dense_ff, moe_ff, E, K = 512, 256, 8, 2
    q_lora, kv_lora, qk_nope, qk_rope, v_dim = 256, 512, 128, 64, 128
    cfg = {
        "model_type": "bailing_hybrid",
        "architectures": ["BailingMoeV3ForCausalLM"],
        "hidden_size": H,
        "num_hidden_layers": L,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "head_dim": head_dim,
        "intermediate_size": dense_ff,
        "moe_intermediate_size": moe_ff,
        "moe_shared_expert_intermediate_size": moe_ff,
        "num_shared_experts": 1,
        "num_experts": E,
        "num_experts_per_tok": K,
        "first_k_dense_replace": 1,
        "layer_group_size": 4,
        "q_lora_rank": q_lora,
        "kv_lora_rank": kv_lora,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_dim,
        "short_conv_kernel_size": 4,
        "kda_safe_gate": True,
        "kda_lower_bound": -5.0,
        "no_kda_lora": True,
        "n_group": 4,
        "topk_group": 2,
        "routed_scaling_factor": 2.5,
        "gated_attention_proj_granularity_type": "head_wise",
        "rope_interleave": True,
        "rope_theta": 6000000.0,
        "rms_norm_eps": 1e-6,
        "vocab_size": V,
        "eos_token_id": 156895,
    }
    if codebook_cfg is not None:
        cfg["quantization_config"] = {"quant_method": "exl3", "codebook": codebook_cfg}

    tensors = {}
    # Embeddings: deterministic BF16 [V, H]
    rows = (np.arange(V, dtype=np.float32)[:, None] + 1.0) * 0.01 + np.arange(H, dtype=np.float32)[None, :] * 0.001
    tensors["model.word_embeddings.weight"] = ("BF16", (V, H), f32_to_bf16_bytes(rows))
    tensors["model.norm.weight"] = ("BF16", (H,), f32_to_bf16_bytes(np.ones(H, np.float32)))
    add_exl3_dummy(tensors, "lm_head", head_n, H, bits=head_bits, add_mul1=per_tensor_mul1, add_mcg=inject_mcg_tensor)

    def add_bf16(name, shape, val=0.05):
        arr = np.full(shape, val, dtype=np.float32)
        tensors[name] = ("BF16", shape, f32_to_bf16_bytes(arr))

    def add_f32(name, shape, val=0.05):
        arr = np.full(shape, val, dtype=np.float32)
        tensors[name] = ("F32", shape, arr.tobytes())

    for l in range(L):
        p = f"model.layers.{l}."
        add_bf16(p + "input_layernorm.weight", (H,), 1.0)
        add_bf16(p + "post_attention_layernorm.weight", (H,), 1.0)
        if (l + 1) % 4 != 0:
            proj = heads * head_dim
            # Deterministic non-trivial Q, K, V EXL3 trellises & scales so fused vs separate
            # equivalence verifies exact Q|K|V segment ordering (not trivial all-zero matrices).
            rng = np.random.default_rng(1000 + l)
            KT, NT = H // 16, proj // 16
            su_shared = np.where(rng.integers(0, 2, size=(H,)) == 0, 1.0, -1.0).astype(np.float16)
            seg_tr = [rng.integers(-32768, 32768, size=(KT, NT, 16 * 4), dtype=np.int16) for _ in range(3)]
            seg_sv = [((s + 1) * 0.25 + rng.uniform(0.05, 0.2, size=(proj,))).astype(np.float16) for s in range(3)]
            if fused_kda:
                tr_cat = np.ascontiguousarray(np.concatenate(seg_tr, axis=1))
                sv_cat = np.ascontiguousarray(np.concatenate(seg_sv, axis=0))
                pf = p + "attention.qkv_proj"
                tensors[f"{pf}.trellis"] = ("I16", tr_cat.shape, tr_cat.tobytes())
                tensors[f"{pf}.suh"] = ("F16", su_shared.shape, su_shared.tobytes())
                tensors[f"{pf}.svh"] = ("F16", sv_cat.shape, sv_cat.tobytes())
                if per_tensor_mul1:
                    tensors[f"{pf}.mul1"] = ("I32", (1,), np.zeros((1,), dtype=np.int32).tobytes())
            else:
                for s, nm in enumerate(("q_proj", "k_proj", "v_proj")):
                    pf = p + "attention." + nm
                    tensors[f"{pf}.trellis"] = ("I16", seg_tr[s].shape, seg_tr[s].tobytes())
                    tensors[f"{pf}.suh"] = ("F16", su_shared.shape, su_shared.tobytes())
                    tensors[f"{pf}.svh"] = ("F16", seg_sv[s].shape, seg_sv[s].tobytes())
                    if per_tensor_mul1:
                        tensors[f"{pf}.mul1"] = ("I32", (1,), np.zeros((1,), dtype=np.int32).tobytes())

            for nm in ("f_proj", "g_proj"):
                add_exl3_dummy(tensors, p + "attention." + nm, proj, H, bits=4, add_mul1=per_tensor_mul1)
            add_exl3_dummy(tensors, p + "attention.o_proj", H, proj, bits=4, add_mul1=per_tensor_mul1)
            add_bf16(p + "attention.b_proj.weight", (heads, H))

            # Deterministic non-trivial conv1d weights [proj, 1, 4] per segment (q | k | v)
            seg_conv = []
            for s in range(3):
                ch_idx = np.arange(proj, dtype=np.float32)[:, None, None]
                tap_idx = np.arange(4, dtype=np.float32)[None, None, :]
                arr = (0.01 * (l + 1) + 0.1 * (s + 1) + 0.001 * ch_idx + 0.02 * tap_idx).astype(np.float32)
                seg_conv.append(arr)
            if fused_kda:
                c_cat = np.ascontiguousarray(np.concatenate(seg_conv, axis=0))
                tensors[p + "attention.conv1d.weight"] = ("BF16", c_cat.shape, f32_to_bf16_bytes(c_cat))
            else:
                for s, nm in enumerate(("q_conv1d", "k_conv1d", "v_conv1d")):
                    tensors[p + f"attention.{nm}.weight"] = ("BF16", seg_conv[s].shape, f32_to_bf16_bytes(seg_conv[s]))

            add_f32(p + "attention.A_log", (heads,), 0.5)
            add_f32(p + "attention.dt_bias", (proj,), 0.0)
            add_bf16(p + "attention.o_norm.weight", (head_dim,), 1.0)
        else:
            add_exl3_dummy(tensors, p + "attention.q_a_proj", q_lora, H, bits=4, add_mul1=per_tensor_mul1)
            add_bf16(p + "attention.q_a_layernorm.weight", (q_lora,), 1.0)
            add_exl3_dummy(tensors, p + "attention.q_b_proj", heads * (qk_nope + qk_rope), q_lora, bits=4, add_mul1=per_tensor_mul1)
            add_bf16(p + "attention.kv_a_proj_with_mqa.weight", (kv_lora + qk_rope, H))
            add_bf16(p + "attention.kv_a_layernorm.weight", (kv_lora,), 1.0)
            add_exl3_dummy(tensors, p + "attention.kv_b_proj", heads * (qk_nope + v_dim), kv_lora, bits=4, add_mul1=per_tensor_mul1)
            add_bf16(p + "attention.g_proj.weight", (heads, H))
            add_exl3_dummy(tensors, p + "attention.dense", H, heads * v_dim, bits=4, add_mul1=per_tensor_mul1)

        if l < 1:
            add_exl3_dummy(tensors, p + "mlp.gate_proj", dense_ff, H, bits=4, add_mul1=per_tensor_mul1)
            add_exl3_dummy(tensors, p + "mlp.up_proj", dense_ff, H, bits=4, add_mul1=per_tensor_mul1)
            add_exl3_dummy(tensors, p + "mlp.down_proj", H, dense_ff, bits=4, add_mul1=per_tensor_mul1)
        else:
            add_bf16(p + "mlp.gate.weight", (E, H))
            add_f32(p + "mlp.gate.expert_bias", (E,), 0.0)
            add_exl3_dummy(tensors, p + "mlp.shared_experts.gate_proj", moe_ff, H, bits=4, add_mul1=per_tensor_mul1)
            add_exl3_dummy(tensors, p + "mlp.shared_experts.up_proj", moe_ff, H, bits=4, add_mul1=per_tensor_mul1)
            add_exl3_dummy(tensors, p + "mlp.shared_experts.down_proj", H, moe_ff, bits=4, add_mul1=per_tensor_mul1)
            for e in range(E):
                eb = 3 if (nonuniform_expert and l == 1 and e == 1) else 4
                add_exl3_dummy(tensors, p + f"mlp.experts.{e}.gate_proj", moe_ff, H, bits=eb, add_mul1=per_tensor_mul1)
                add_exl3_dummy(tensors, p + f"mlp.experts.{e}.up_proj", moe_ff, H, bits=eb, add_mul1=per_tensor_mul1)
                add_exl3_dummy(tensors, p + f"mlp.experts.{e}.down_proj", H, moe_ff, bits=eb, add_mul1=per_tensor_mul1)

    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f)
    if single_shard:
        write_safetensors(os.path.join(out_dir, "model.safetensors"), tensors)
    else:
        shard = "model-00001-of-00001.safetensors"
        write_safetensors(os.path.join(out_dir, shard), tensors)
        with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {k: shard for k in tensors}}, f)


def run_cpp_loader_tests(repo_root):
    tmp = tempfile.mkdtemp(prefix="p3t3_ling_test_")
    try:
        good = os.path.join(tmp, "good")
        good_fused = os.path.join(tmp, "good_fused")
        good_single = os.path.join(tmp, "good_single")
        good_padded_head = os.path.join(tmp, "good_padded_head")
        bad_mcg_cfg = os.path.join(tmp, "bad_mcg_cfg")
        bad_mcg_t = os.path.join(tmp, "bad_mcg_t")
        bad_no_mul1 = os.path.join(tmp, "bad_no_mul1")
        bad_nonunif = os.path.join(tmp, "bad_nonunif")
        bad_head6 = os.path.join(tmp, "bad_head6")

        build_synthetic_fixture(good)
        build_synthetic_fixture(good_fused, fused_kda=True)
        build_synthetic_fixture(good_single, fused_kda=True, single_shard=True)
        build_synthetic_fixture(good_padded_head, fused_kda=True, single_shard=True, vocab_size=200, head_pad_n=256)
        build_synthetic_fixture(bad_mcg_cfg, codebook_cfg="mcg")
        build_synthetic_fixture(bad_mcg_t, inject_mcg_tensor=True)
        build_synthetic_fixture(bad_no_mul1, codebook_cfg=None, per_tensor_mul1=False)
        build_synthetic_fixture(bad_nonunif, nonuniform_expert=True)
        build_synthetic_fixture(bad_head6, head_bits=6)

        bin_path = os.path.join(tmp, "test_ling_loader")
        cmd = [
            "g++", "-O2", "-std=c++20", "-Ithird_party",
            os.path.join(repo_root, "tools", "test_ling_loader.cpp"),
            os.path.join(repo_root, "build", "checkpoint.o"),
            os.path.join(repo_root, "build", "exl3_loader.o"),
            "-o", bin_path, "-lpthread",
        ]
        subprocess.run(cmd, cwd=repo_root, check=True)
        subprocess.run(
            [bin_path, good, good_fused, good_single, good_padded_head,
             bad_mcg_cfg, bad_mcg_t, bad_no_mul1, bad_nonunif, bad_head6],
            check=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_serve_py_detection(repo_root):
    gen_path = os.path.join(repo_root, "shifter_serve", "generation.py")
    app_path = os.path.join(repo_root, "shifter_serve", "app.py")
    eng_path = os.path.join(repo_root, "shifter_serve", "engine.py")
    serve_path = os.path.join(repo_root, "serve.py")
    with open(gen_path, "r", encoding="utf-8") as f:
        gen_src = f.read()
    with open(app_path, "r", encoding="utf-8") as f:
        app_src = f.read()
    with open(eng_path, "r", encoding="utf-8") as f:
        eng_src = f.read()
    assert "LING_EOS = (156895,)" in gen_src, "LING_EOS missing in shifter_serve/generation.py"
    assert 'self.is_ling = (mtype == "bailing_hybrid")' in gen_src, "bailing_hybrid detection missing in shifter_serve/generation.py"
    assert 'ap.add_argument("--chunk"' in app_src, "--chunk missing in shifter_serve/app.py"
    assert 'cmd += ["--chunk"' in eng_src, "--chunk forwarding missing in shifter_serve/engine.py"
    assert 'from shifter_serve.app import main' in open(serve_path, "r", encoding="utf-8").read()
    # Compile-check the split server sources
    for path, src in ((gen_path, gen_src), (app_path, app_src), (eng_path, eng_src), (serve_path, open(serve_path, "r", encoding="utf-8").read())):
        compile(src, path, "exec")
    print("PASS [serve_py]: LING_EOS=(156895,), bailing_hybrid detection, --chunk and server split present, syntax OK")


def main():
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    run_memory_audit()
    test_ling_counter_sizing(repo_root)
    test_ling_prefill_config(repo_root)
    test_ling_dense_exl3_contract(repo_root)
    test_ling_profile_contract(repo_root)
    test_kda_golden()
    test_mla_absorbed_vs_naive()
    test_mla_p1_shared_and_causal()
    test_mla_p1_splitk_merge()
    test_mla_p1_shader_contract(repo_root)
    test_group_topk_golden()
    run_cpp_loader_tests(repo_root)
    test_serve_py_detection(repo_root)
    import test_ling_dflash_host
    test_ling_dflash_host.main(repo_root)
    print("\nALL P3-T3 + LING DFLASH HOST & ORACLE TESTS PASSED!")


if __name__ == "__main__":
    main()
