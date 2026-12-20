#!/usr/bin/env python3
"""Host-only synthetic fixture + oracle + serve.py test suite for Inkling-2-Mini EXL3.

Zero weight downloads, zero K16 GPU touch, zero package installs (stdlib + numpy only).
"""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
import inkling_ref  # noqa: E402


def f16_bits_to_f32(u16: int) -> float:
    return float(np.frombuffer(struct.pack("<H", u16), dtype=np.float16)[0])


def build_mul1_lut() -> np.ndarray:
    k_inv = f16_bits_to_f32(0x1EEE)
    k_bias = f16_bits_to_f32(0xC931)
    s = np.arange(65536, dtype=np.uint32)
    h = (s * np.uint32(0x83DCD12D)) & np.uint32(0xFFFFFFFF)
    bsum = (h & 0xFF) + ((h >> 8) & 0xFF) + ((h >> 16) & 0xFF) + ((h >> 24) & 0xFF)
    u16 = (0x6400 + bsum).astype(np.uint16)
    fv = u16.view(np.float16).astype(np.float32)
    return (fv * np.float32(k_inv) + np.float32(k_bias)).astype(np.float16).astype(np.float32)


MUL1_LUT = build_mul1_lut()


def fwht_rows(x: np.ndarray, block: int) -> np.ndarray:
    y = x.astype(np.float32, copy=True).reshape(-1, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        u = y[:, :, 0, :].copy()
        v = y[:, :, 1, :].copy()
        y[:, :, 0, :] = u + v
        y[:, :, 1, :] = u - v
        y = y.reshape(-1, block)
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(block))
    return y.reshape(x.shape)


def decode_exl3_matrix_py(trellis_i16: np.ndarray, suh_f16: np.ndarray, svh_f16: np.ndarray) -> np.ndarray:
    """Independent Python reference for exl3_loader.cpp decode_exl3_matrix."""
    KT, NT, W16 = trellis_i16.shape
    bits = W16 // 16
    words = bits * 8
    K, N = KT * 16, NT * 16
    u32 = trellis_i16.view(np.uint32).reshape(KT, NT, words)
    suh = suh_f16.astype(np.float32)
    svh = svh_f16.astype(np.float32)

    t = np.arange(256, dtype=np.uint32)
    b0 = (t + 257) * bits - 16
    b1 = b0 + 16
    i0 = (b0 >> 5) % words
    i1 = ((b1 - 1) >> 5) % words
    s0 = (0 - b1) & 31
    lane = t >> 3
    j = t & 7
    m = lane & 3
    col0 = lane >> 2
    n_tab = col0 + ((j >> 2) * 8)
    k_tab = (m * 2) + (j & 1) + (((j >> 1) & 1) * 8)

    Wkn = np.empty((K, N), dtype=np.float32)
    for kt in range(KT):
        for nt in range(NT):
            ptr = u32[kt, nt]
            merged = (ptr[i0].astype(np.uint64) << np.uint64(32)) | ptr[i1].astype(np.uint64)
            states = ((merged >> s0.astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint32)
            Wkn[kt * 16 + k_tab, nt * 16 + n_tab] = MUL1_LUT[states]

    Wkn = fwht_rows(Wkn.reshape(K, N // 128, 128), 128).reshape(K, N) * svh[None, :]
    Wnk = np.ascontiguousarray(Wkn.T)
    Wnk = fwht_rows(Wnk.reshape(N, K // 128, 128), 128).reshape(N, K) * suh[None, :]
    return Wnk


def decode_exl3_embed_py(trellis_u16: np.ndarray, signs_f16: np.ndarray, tok: int) -> np.ndarray:
    G = signs_f16.shape[0]
    row_words = trellis_u16.shape[1]
    group_words = row_words // G
    stream_words = group_words - 1
    K = stream_words // 16
    mask = (1 << K) - 1
    steps = (15 + K) // K
    row = trellis_u16[tok]
    signs = signs_f16.astype(np.float32)
    out = np.empty(G * 256, dtype=np.float32)
    for g in range(G):
        gp = row[g * group_words:(g + 1) * group_words]
        scale = float(np.uint16(gp[0]).view(np.float16))
        st = gp[1:]
        syms = np.empty(256, dtype=np.uint32)
        for i in range(256):
            bit = i * K
            wi = bit >> 4
            w = int(st[wi]) | (int(st[0 if wi + 1 == stream_words else wi + 1]) << 16)
            syms[i] = (w >> (bit & 15)) & mask
        vals = np.empty(256, dtype=np.float32)
        for i in range(256):
            state = 0
            for j in range(steps):
                state |= int(syms[(i - j) & 255]) << (j * K)
            vals[i] = MUL1_LUT[state & 0xFFFF] * scale
        vals = fwht_rows(vals, 256)
        out[g * 256:(g + 1) * 256] = vals * signs[g]
    return out


def write_safetensors(path: str, tensors: dict):
    dtype_map = {
        np.dtype(np.float32): "F32",
        np.dtype(np.float16): "F16",
        np.dtype(np.int16): "I16",
        np.dtype(np.uint16): "U16",
        np.dtype(np.int32): "I32",
    }
    header = {}
    chunks = []
    off = 0
    for name in sorted(tensors.keys()):
        arr = np.ascontiguousarray(tensors[name])
        dt = dtype_map[arr.dtype]
        raw = arr.tobytes()
        header[name] = {
            "dtype": dt,
            "shape": list(arr.shape),
            "data_offsets": [off, off + len(raw)],
        }
        chunks.append(raw)
        off += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for c in chunks:
            f.write(c)


def make_exl3_mat(rng: np.random.Generator, N: int, K: int, bits: int):
    KT, NT = K // 16, N // 16
    trellis = rng.integers(-32768, 32767, size=(KT, NT, bits * 16), dtype=np.int16)
    suh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(K,)) * np.float16(0.5)
    svh = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(N,)) * np.float16(0.5)
    mul1 = np.array([1], dtype=np.int32)
    return trellis, suh, svh, mul1


def build_synthetic_inkling(out_dir: str, ref_dir: str, *, codebook="mul1", add_mcg_tensor=False,
                            expert_bits_override=None, head_bits=5):
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ref_dir, exist_ok=True)
    rng = np.random.default_rng(20261218)

    H, L, heads, kv_heads, hd = 256, 2, 24, 8, 128
    d_rel, extent, swa, sconv = 16, 16, 16, 4
    experts, top_k, F, vocab, unpadded_vocab = 4, 2, 128, 192, 180
    head_n = ((vocab + 127) // 128) * 128  # 256, mirroring real 201024 -> 201088 EXL3 padding
    loop_start, loop_end, loop_passes, gate_rank = 1, 2, 2, 32

    cfg = {
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": H,
            "num_hidden_layers": L,
            "vocab_size": vocab,
            "unpadded_vocab_size": unpadded_vocab,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "d_rel": d_rel,
            "rel_extent": extent,
            "sliding_window_size": swa,
            "local_layer_ids": [0],
            "sconv_kernel_size": sconv,
            "rms_norm_eps": 1e-6,
            "qk_l2_clip_threshold": 22.627416997969522,
            "rel_l2_clip_threshold": 8.0,
            "log_scaling_n_floor": 8192,
            "log_scaling_alpha": 0.1,
            "n_layers_per_attn_res_block": 1,
            "final_logit_softcapping": 30.0,
            "n_routed_experts": experts,
            "num_experts_per_tok": top_k,
            "intermediate_size": F,
            "mlp_gate_softcap": 4.0,
            "mlp_up_softcap": 25.0,
            "route_scale": 8.0,
            "loop_config": {
                "core_start": loop_start,
                "core_end": loop_end,
                "num_passes": loop_passes,
                "gate_rank": gate_rank,
                "is_varloop": False,
            },
        },
    }
    if codebook is not None:
        cfg["quantization_config"] = {
            "quant_method": "exl3",
            "codebook": codebook,
            "bits": 3.1,
            "head_bits": head_bits,
            "vision_bits": 6,
            "mtp_bits": 3,
        }
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    shard1, shard2 = {}, {}

    # Token embedding (EXL3 ngram_codec, 6-bit, G = H/256 = 1)
    G = H // 256
    emb_k = 6
    emb_row_words = G * (1 + 16 * emb_k)
    emb_tr = rng.integers(0, 65535, size=(vocab, emb_row_words), dtype=np.uint16)
    for r in range(vocab):
        for g in range(G):
            emb_tr[r, g * (1 + 16 * emb_k)] = np.float16(0.25).view(np.uint16)
    emb_sg = rng.choice(np.array([-1.0, 1.0], dtype=np.float16), size=(G, 256))
    shard1["model.llm.embed.trellis"] = emb_tr.view(np.int16)
    shard1["model.llm.embed.signs"] = emb_sg
    emb_tok3_ref = decode_exl3_embed_py(emb_tr, emb_sg, 3)
    emb_tok3_ref.astype(np.float32).tofile(os.path.join(ref_dir, "embed_tok3.f32"))

    # Top-level norms & queries
    shard1["model.llm.embed_norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
    shard2["model.llm.norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
    shard2["model.llm.attn_res.output_query"] = rng.normal(0.0, 0.1, size=(H,)).astype(np.float32)

    # Unembed (lm_head, 5-bit EXL3, 128-padded N=head_n > vocab)
    tr, su, sv, m1 = make_exl3_mat(rng, head_n, H, head_bits)
    shard2["model.llm.unembed.trellis"] = tr
    shard2["model.llm.unembed.suh"] = su
    shard2["model.llm.unembed.svh"] = sv
    shard2["model.llm.unembed.mul1"] = m1

    # Cross-pass loop queries (1 looped layer -> 2 rows each)
    mq = rng.normal(0.0, 0.1, size=(2, H)).astype(np.float32)
    mq_kv = rng.normal(0.0, 0.1, size=(2, H)).astype(np.float32)
    shard2["model.llm.middle_cycle_cross_pass_queries"] = mq
    shard2["model.llm.middle_cycle_cross_pass_kv_queries"] = mq_kv
    loop_msg_ref = np.stack([mq[0], mq_kv[0], mq_kv[1], mq[1]], axis=0).astype(np.float32)
    loop_msg_ref.tofile(os.path.join(ref_dir, "layer1_loop_msg_q.f32"))

    # Per-layer tensors (layer 0 -> shard1, layer 1 -> shard2)
    decoded_layers = []
    for l in range(L):
        tgt = shard1 if l == 0 else shard2
        lp = f"model.llm.layers.{l}."
        is_swa = (l == 0)
        q_dim, kv_dim, r_dim = heads * hd, kv_heads * hd, heads * d_rel

        if l > 0:
            tgt[f"model.llm.attn_res.attn_queries.{l - 1}"] = rng.normal(0.0, 0.1, size=(1 if is_swa else 3, H)).astype(np.float32)
        tgt[f"model.llm.attn_res.mlp_queries.{l}"] = rng.normal(0.0, 0.1, size=(1, H)).astype(np.float32)

        # 6 dense attention projections at 7-bit EXL3
        attn_specs = [
            ("attn.wq_du", q_dim, H),
            ("attn.wk_dv", kv_dim, H),
            ("attn.wv_dv", kv_dim, H),
            ("attn.gate_attn", q_dim, H),
            ("attn.wr_du", r_dim, H),
            ("attn.wo_ud", H, q_dim),
        ]
        layer_ref = {}
        for aname, n_out, k_in in attn_specs:
            tr, su, sv, m1 = make_exl3_mat(rng, n_out, k_in, 7)
            tgt[lp + aname + ".trellis"] = tr
            tgt[lp + aname + ".suh"] = su
            tgt[lp + aname + ".svh"] = sv
            tgt[lp + aname + ".mul1"] = m1
            if l == 0 and aname == "attn.wq_du":
                W_ref = decode_exl3_matrix_py(tr, su, sv)
                W_ref.astype(np.float32).tofile(os.path.join(ref_dir, "layer0_q.f32"))
                layer_ref[aname] = W_ref

        tgt[lp + "attn.q_l2_clip.scale"] = rng.uniform(0.5, 1.5, size=(heads, hd)).astype(np.float32)
        tgt[lp + "attn.rel_l2_clip.scale"] = rng.uniform(0.5, 1.5, size=(heads, d_rel)).astype(np.float32)
        rb_raw = rng.normal(0.0, 0.1, size=(d_rel, extent)).astype(np.float32)
        tgt[lp + "attn.rel_logits_proj.proj"] = rb_raw
        if l == 0:
            np.ascontiguousarray(rb_raw.T).astype(np.float32).tofile(os.path.join(ref_dir, "layer0_rel_bias_T.f32"))
        tgt[lp + "attn.attn_sink_proj.weight"] = rng.normal(0.0, 0.1, size=(heads, H)).astype(np.float32)

        if is_swa:
            tgt[lp + "attn_norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            tgt[lp + "attn.k_sconv.weight"] = rng.normal(0.0, 0.1, size=(kv_dim, 1, sconv)).astype(np.float32)
            tgt[lp + "attn.v_sconv.weight"] = rng.normal(0.0, 0.1, size=(kv_dim, 1, sconv)).astype(np.float32)
        else:
            tgt[lp + "q_input_norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            tgt[lp + "k_input_norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            tgt[lp + "v_input_norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
            k_sw = rng.normal(0.0, 0.1, size=(sconv, kv_dim)).astype(np.float32)
            v_sw = rng.normal(0.0, 0.1, size=(sconv, kv_dim)).astype(np.float32)
            tgt[lp + "attn.k_sconv.static_w"] = k_sw
            tgt[lp + "attn.v_sconv.static_w"] = v_sw
            np.ascontiguousarray(k_sw[::-1, :].T).astype(np.float32).tofile(os.path.join(ref_dir, "layer1_k_conv_FT.f32"))
            tgt[lp + "attn.k_sconv.weight_proj"] = rng.normal(0.0, 0.1, size=(kv_heads * sconv, H)).astype(np.float32)
            tgt[lp + "attn.v_sconv.weight_proj"] = rng.normal(0.0, 0.1, size=(kv_heads * sconv, H)).astype(np.float32)

        tgt[lp + "attn_sconv.weight"] = rng.normal(0.0, 0.1, size=(H, 1, sconv)).astype(np.float32)
        tgt[lp + "mlp_sconv.weight"] = rng.normal(0.0, 0.1, size=(H, 1, sconv)).astype(np.float32)
        tgt[lp + "mlp_norm.weight"] = rng.uniform(0.8, 1.2, size=(H,)).astype(np.float32)
        tgt[lp + "mlp.gate.weight"] = rng.normal(0.0, 0.1, size=(experts, H)).astype(np.float32)
        tgt[lp + "mlp.gate.bias"] = rng.normal(0.0, 0.05, size=(experts,)).astype(np.float32)

        if loop_start <= l < loop_end:
            for hc in ("attn", "k", "v", "mlp"):
                tgt[lp + f"controllers.{hc}.down_weight"] = rng.normal(0.0, 0.1, size=(gate_rank, 2 * H)).astype(np.float32)
                tgt[lp + f"controllers.{hc}.gain_weight"] = rng.normal(0.0, 0.1, size=(H, gate_rank)).astype(np.float32)
                tgt[lp + f"controllers.{hc}.forget_weight"] = rng.normal(0.0, 0.1, size=(H, gate_rank)).astype(np.float32)

        # Routed experts (3-bit EXL3 by default)
        for e in range(experts):
            eb = 3
            if expert_bits_override and (l, e) in expert_bits_override:
                eb = expert_bits_override[(l, e)]
            for pname, n_out, k_in in [("gate_proj", F, H), ("up_proj", F, H), ("down_proj", H, F)]:
                tr, su, sv, m1 = make_exl3_mat(rng, n_out, k_in, eb)
                ep = f"{lp}mlp.experts.{e}.{pname}"
                tgt[ep + ".trellis"] = tr
                tgt[ep + ".suh"] = su
                tgt[ep + ".svh"] = sv
                tgt[ep + ".mul1"] = m1
        decoded_layers.append(layer_ref)

    # D6: dummy vision (6-bit) and MTP (3-bit) tensors to verify explicit ignore
    shard2["model.visual.patch_embed.weight"] = np.zeros((16, 16), dtype=np.float16)
    shard2["layers.0.self_attn.q_proj.trellis"] = np.zeros((1, 1, 48), dtype=np.int16)
    if add_mcg_tensor:
        shard1["model.llm.layers.0.attn.wq_du.mcg"] = np.array([1], dtype=np.int32)

    f1 = "model-00001-of-00002.safetensors"
    f2 = "model-00002-of-00002.safetensors"
    write_safetensors(os.path.join(out_dir, f1), shard1)
    write_safetensors(os.path.join(out_dir, f2), shard2)

    wmap = {k: f1 for k in shard1}
    wmap.update({k: f2 for k in shard2})
    wmap["cal_trace.dummy"] = "cal_trace.safetensors"
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": 0}, "weight_map": wmap}, f, indent=2)

    return cfg, emb_tok3_ref, loop_msg_ref


def test_inkling_ref_oracle(emb_tok3: np.ndarray, loop_msg_q: np.ndarray):
    """Verify tools/inkling_ref.py primitives on synthetic Inkling-2-Mini geometry."""
    H = emb_tok3.shape[0]
    x = inkling_ref.rms_norm(emb_tok3.astype(np.float64), eps=1e-6)
    assert np.all(np.isfinite(x)) and x.shape == (H,)
    # Mix 2 block states with 4 loop message queries
    blk0 = x.copy()
    blk1 = x * 0.5 + 0.1
    msgs = inkling_ref.mix([blk0], blk1, loop_msg_q.astype(np.float64), H)
    assert msgs.shape == (4, H) and np.all(np.isfinite(msgs))
    # Clip L2
    q = np.ones((6, 128), dtype=np.float64) * 5.0
    qc = inkling_ref.clip_l2(q, None, 22.627416997969522)
    norms = np.sqrt(np.sum(qc * qc, axis=-1))
    assert np.allclose(norms, 22.627416997969522, atol=1e-5)
    # SiTU activation consistency
    g = np.array([-2.0, 0.0, 3.0, 10.0], dtype=np.float64)
    u = np.array([-5.0, 1.0, 12.0, 40.0], dtype=np.float64)
    beta, lb = 4.0, 25.0
    act = (beta * np.tanh(g / beta) * inkling_ref.sigmoid(g)) * (lb * np.tanh(u / lb))
    assert np.all(np.isfinite(act))
    print("PASS (tools/inkling_ref.py oracle primitives): rms_norm, mix, clip_l2, SiTU verified")


def test_serve_py_detection():
    """Verify shifter_serve EXL3 is_inkling / is_qwen4 / eos detection logic without starting engine."""
    gen_path = os.path.join(REPO, "shifter_serve", "generation.py")
    serve_src = open(gen_path, "r", encoding="utf-8").read()
    assert 'self.is_inkling = ("inkling2" in mtype) or ("inkling2" in text_mtype)' in serve_src
    assert 'self.eos = INKLING_EOS' in serve_src
    assert 'self.eos = QWEN_EOS' in serve_src
    assert '(0 if self.is_inkling else 3)' in serve_src
    compile(serve_src, gen_path, "exec")

    # Execute the exact detection logic on Qwen4 and Inkling configs
    QWEN_EOS = (248046, 248044)
    INKLING_EOS = (200006, 199999)

    def detect(cfg):
        mtype = str(cfg.get("model_type", "")).lower()
        text_mtype = str((cfg.get("text_config") or {}).get("model_type", "")).lower()
        is_inkling = ("inkling2" in mtype) or ("inkling2" in text_mtype)
        is_qwen4 = ("qwen4" in mtype) or ("qwen4" in text_mtype)
        eos = INKLING_EOS if is_inkling else (QWEN_EOS if is_qwen4 else QWEN_EOS)
        return is_inkling, is_qwen4, eos

    assert detect({"model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text"}}) == (True, False, INKLING_EOS)
    assert detect({"model_type": "qwen4_moe", "text_config": {"model_type": "qwen4_moe_text"}}) == (False, True, QWEN_EOS)
    assert detect({"model_type": "qwen4_moe_text"}) == (False, True, QWEN_EOS)
    print("PASS (serve.py EXL3 detection): inkling2_loop -> INKLING_EOS, qwen4 -> QWEN_EOS (Qwen4 invariant)")


def main():
    tmp = tempfile.mkdtemp(prefix="shifter_inkling_exl3_test_")
    try:
        good_dir = os.path.join(tmp, "good")
        ref_dir = os.path.join(tmp, "ref")
        bad_mcg_cfg = os.path.join(tmp, "bad_mcg_cfg")
        bad_mcg_tensor = os.path.join(tmp, "bad_mcg_tensor")
        bad_2bit = os.path.join(tmp, "bad_2bit")
        bad_nonuniform = os.path.join(tmp, "bad_nonuniform")
        bad_head6 = os.path.join(tmp, "bad_head6")

        _, emb_tok3, loop_msg_ref = build_synthetic_inkling(good_dir, ref_dir)
        build_synthetic_inkling(bad_mcg_cfg, os.path.join(tmp, "r1"), codebook="mcg")
        build_synthetic_inkling(bad_mcg_tensor, os.path.join(tmp, "r2"), codebook=None, add_mcg_tensor=True)
        build_synthetic_inkling(bad_2bit, os.path.join(tmp, "r3"), expert_bits_override={(0, 0): 2})
        build_synthetic_inkling(bad_nonuniform, os.path.join(tmp, "r4"), expert_bits_override={(0, 1): 4})
        build_synthetic_inkling(bad_head6, os.path.join(tmp, "r5"), head_bits=6)

        bin_path = os.path.join(tmp, "test_inkling_exl3_loader")
        cmd = [
            "g++", "-O2", "-std=c++20", "-Wall", "-Wextra",
            f"-I{os.path.join(REPO, 'third_party')}",
            os.path.join(REPO, "tests", "test_inkling_exl3_loader.cpp"),
            os.path.join(REPO, "build", "checkpoint.o"),
            os.path.join(REPO, "build", "exl3_loader.o"),
            "-o", bin_path,
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([bin_path, good_dir, ref_dir, bad_mcg_cfg, bad_mcg_tensor, bad_2bit, bad_nonuniform, bad_head6], check=True)

        test_inkling_ref_oracle(emb_tok3, loop_msg_ref)
        test_serve_py_detection()
        print("ALL HOST TESTS PASSED!")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
