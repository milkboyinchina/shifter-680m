// Ling-3.0-tiny (model_type == "bailing_hybrid") Vulkan execution graph (RDNA2-safe).
// Included from src/model.cpp inside namespace eng (zero Makefile edits; D10-invariant).
//
// Architecture:
//   - 24 layers: 18 KDA linear-attention layers + 6 MLA full-attention layers (every 4th layer).
//   - Layer 0: dense SwiGLU MLP (intermediate_size=4608).
//   - Layers 1..23: DeepSeek-V3-style group-limited sigmoid MoE (128 experts, top-8, n_group=8,
//     topk_group=4, routed_scaling_factor=2.5, expert_bias, 1 unscaled shared expert).
//   - Routed experts & lm_head stay in native EXL3 mul1 trellis format (exl3_gemv / exl3_gemm_rdna2).
//   - MLA uses compressed FP16 KV cache (c_kv[512] + k_pe[64] = 1,152 B/token/layer) with matrix
//     absorption (W_UK_T / W_UV in FP16) and head-wise sigmoid output gate.
#pragma once

namespace eng {

namespace {
struct LingTopkPush { uint64_t logits, bias, sel, wts; uint32_t E, K, nGroup, topkGroup; float routeScale; };
struct LingKdaRecPush { uint64_t qkv, fIn, bIn, alog, dtb, stateIn, stateOut, out_, normW, gOut; uint32_t heads, T, C, fStride, bStride, gStride; float eps, lowerBound; };
struct LingMlaPrepPush { uint64_t q, kvRaw, kvNormW, kvCache; uint32_t heads, nopeDim, ropeDim, kvLora, kvRawStride, pos0; float eps, theta; };
struct LingMlaProjPush { uint64_t inp, W, gate, out_; uint32_t heads, nopeDim, ropeDim, kvLora, vDim, gateStride; };
struct LingMlaAttnPush { uint64_t qAbs, kvCache, oLat; uint32_t heads, kvLora, ropeDim, pos0; float scale; };
struct LingBf16GemmPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct LingExl3QuantPush { uint64_t x, suh, sel, tok, out; uint32_t K, xStride, outStride, pad; };
struct LingExl3GemvPush { uint64_t trellis, a_rec, svh, out, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct LingExl3GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };
} // namespace

void Model::ling_upload_weights() {
  const auto &c = ck_.config();
  std::vector<std::string> names;
  auto add = [&](const std::string &n) {
    if (ck_.has_tensor(n)) names.push_back(n);
  };
  auto add_w = [&](const std::string &wn) {
    const auto &w = ck_.weight(wn);
    if (!w.core.empty()) add(w.core);
    if (!w.outputScale.empty()) add(w.outputScale);
    if (!w.suh.empty()) add(w.suh);
    if (!w.svh.empty()) add(w.svh);
  };

  add_w("text.norm");
  add_w("text.output_head");
  for (uint32_t L = 0; L < c.layers; ++L) {
    const std::string p = "text.layers." + std::to_string(L) + ".";
    add_w(p + "input_norm");
    add_w(p + "post_attn_norm");
    if (!c.fullAttention[L]) {
      add_w(p + "kda.qkv");
      add_w(p + "kda.f");
      add_w(p + "kda.g");
      add_w(p + "kda.b");
      add_w(p + "kda.o");
      add_w(p + "kda.conv");
      add_w(p + "kda.a_log");
      add_w(p + "kda.dt_bias");
      add_w(p + "kda.o_norm");
    } else {
      add_w(p + "mla.q_a");
      add_w(p + "mla.q_a_norm");
      add_w(p + "mla.q_b");
      add_w(p + "mla.kv_a");
      add_w(p + "mla.kv_a_norm");
      add_w(p + "mla.w_uk_t");
      add_w(p + "mla.w_uv");
      if (c.mlaHeadGate) add_w(p + "mla.g_proj");
      add_w(p + "mla.dense");
    }
    if (L < c.firstKDenseReplace) {
      add_w(p + "mlp.gate_up");
      add_w(p + "mlp.down");
    } else {
      add_w(p + "moe.router");
      add_w(p + "moe.expert_bias");
      if (c.numSharedExperts > 0u) {
        add_w(p + "moe.shared.gate");
        add_w(p + "moe.shared.down");
      }
      add_w(p + "moe.experts.0.gate");
      add_w(p + "moe.experts.0.up");
      add_w(p + "moe.experts.0.down");
    }
  }

  // Pack into device-local arenas (<= 1.75 GiB each)
  const uint64_t MaxArena = 1750ull * 1024 * 1024;
  std::vector<std::vector<std::pair<std::string, uint64_t>>> groups(1);
  uint64_t curSz = 0;
  for (const auto &n : names) {
    uint64_t sz = ck_.tensor_size(n);
    uint64_t aligned = (sz + 255ull) & ~255ull;
    if (curSz > 0 && curSz + aligned > MaxArena) {
      groups.emplace_back();
      curSz = 0;
    }
    groups.back().push_back({n, curSz});
    curSz += aligned;
  }

  const uint64_t StageSz = 64ull * 1024 * 1024;
  vk::Buffer stage = gpu_.alloc_host(StageSz, "ling upload stage");
  for (uint32_t ai = 0; ai < uint32_t(groups.size()); ++ai) {
    uint64_t arenaSz = 0;
    for (auto &[n, off] : groups[ai])
      arenaSz = std::max<uint64_t>(arenaSz, off + ((ck_.tensor_size(n) + 255ull) & ~255ull));
    if (arenaSz == 0) continue;
    arenas_.push_back(gpu_.alloc(arenaSz, "ling weights"));
    auto &arena = arenas_.back();
    for (auto &[n, off] : groups[ai]) {
      uint64_t sz = ck_.tensor_size(n);
      weights_[n] = {ai, off, sz};
      if (const auto *sc = ck_.scatter(n)) {
        uint64_t dstOff = off;
        for (const auto &b : *sc) {
          uint64_t done = 0;
          while (done < b.size) {
            uint64_t chunk = std::min<uint64_t>(StageSz, b.size - done);
            std::memcpy(stage.map, b.data + done, chunk);
            gpu_.begin();
            gpu_.copy(stage, 0, arena, dstOff + done, chunk);
            gpu_.submit_wait();
            done += chunk;
          }
          dstOff += b.size;
        }
      } else {
        auto b = ck_.tensor(n);
        uint64_t done = 0;
        while (done < b.size) {
          uint64_t chunk = std::min<uint64_t>(StageSz, b.size - done);
          std::memcpy(stage.map, b.data + done, chunk);
          gpu_.begin();
          gpu_.copy(stage, 0, arena, off + done, chunk);
          gpu_.submit_wait();
          done += chunk;
        }
      }
    }
  }
  gpu_.free(stage);
  ck_.release_owned(names, nullptr);
  ck_.release_exl3_page_cache();
}

void Model::ling_init(const std::filesystem::path &spv) {
  const auto &c = ck_.config();
  const bool hasCoop = gpu_.info().cooperativeMatrix;
  auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
    return gpu_.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
  };

  // Quantizers for Ling K dims: 256 (q_b_proj), 512 (moe/shared down), 1536 (hidden), 2048 (o_proj/dense), 4608 (layer 0 dense down)
  pipe_["quant_256"] = mk("quant", sizeof(QuantPush), {256u / 4u, 0u, 0u, 128u, 1u});
  pipe_["quant_512"] = mk("quant", sizeof(QuantPush), {512u / 16u, 0u, 0u, 512u, 1u});
  pipe_["quant_1536"] = mk("quant", sizeof(QuantPush), {1536u / 16u, 0u, 0u, 512u, 1u});
  pipe_["quant_2048"] = mk("quant", sizeof(QuantPush), {2048u / 16u, 0u, 0u, 512u, 1u});
  pipe_["quant_4608"] = mk("quant", sizeof(QuantPush), {4608u / 16u, 0u, 0u, 512u, 1u});
  pipe_["quant_swiglu_512"] = mk("quant", sizeof(QuantPush), {512u / 16u, 1u, 0u, 512u, 1u});
  pipe_["quant_swiglu_4608"] = mk("quant", sizeof(QuantPush), {4608u / 16u, 1u, 0u, 512u, 1u});

  // Dense INT8 & BF16 GEMV/GEMM (RDNA2-safe fallback when !hasCoop)
  pipe_["gemv_i8"] = mk("gemv_i8", sizeof(GemvI8Push));
  pipe_["gemv_bf16"] = mk("gemv_bf16", sizeof(Bf16Push));
  pipe_["gemm_i8_ling"] = hasCoop
      ? mk("gemm_i8", sizeof(GemmPush), {2u, 0u})
      : mk("gemm_i8_rdna2", sizeof(GemmPush), {4u, 0u, 5120u});
  pipe_["gemm_bf16_ling"] = hasCoop
      ? mk("gemm_bf16", sizeof(LingBf16GemmPush))
      : mk("gemm_bf16_rdna2", sizeof(LingBf16GemmPush), {0u, 0u});

  // Shared norms / combine / conv / MoE bucketing
  pipe_["rmsnorm"] = mk("rmsnorm", sizeof(NormPush), {0u, 0u, 0u});
  pipe_["combine"] = mk("combine", sizeof(CombinePush));
  pipe_["combine_norm"] = mk("combine_norm", sizeof(CombineNormPush), {0u});
  pipe_["combine_moe"] = mk("combine_moe", sizeof(CombineMoePush));
  pipe_["gdn_conv"] = mk("gdn_conv", sizeof(ConvPush));
  pipe_["gdn_conv_b"] = mk("gdn_conv_b", sizeof(ConvBPush), {0u, 0u});
  pipe_["group"] = mk("group", sizeof(GroupPush));

  // EXL3 mul1 quantizers & kernels (routed experts: 3/4-bit; lm_head: 3/4/5-bit)
  const uint32_t exl3HThreads = (c.hidden / 128u) * 32u;
  pipe_["exl3_quant_H_r1"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {exl3HThreads, 0u, 0u, 1u});
  pipe_["exl3_quant_H_r0"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {exl3HThreads, 0u, 0u, 0u});
  pipe_["exl3_quant_swiglu_512_r1"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(512u / 128u) * 32u, 1u, 0u, 1u});
  pipe_["exl3_quant_swiglu_512_r0"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(512u / 128u) * 32u, 1u, 0u, 0u});
  for (uint32_t bits : {3u, 4u, 5u}) {
    uint32_t nw = (bits == 5u) ? 2u : 1u;
    pipe_["exl3_gemv_" + std::to_string(bits)] =
        mk("exl3_gemv", sizeof(LingExl3GemvPush), {bits, 1u, 0u, nw});
  }
  for (uint32_t bits : {3u, 4u}) {
    pipe_["exl3_gemm_" + std::to_string(bits)] = hasCoop
        ? mk("exl3_gemm", sizeof(LingExl3GemmPush), {bits, 64u, 0u})
        : mk("exl3_gemm_rdna2", sizeof(LingExl3GemmPush), {bits, 64u, 0u});
  }

  // Additive Ling RDNA2-safe shaders (0 cooperative_matrix)
  pipe_["ling_topk"] = mk("ling_topk_rdna2", sizeof(LingTopkPush));
  pipe_["ling_kda_rec"] = mk("ling_kda_rec_rdna2", sizeof(LingKdaRecPush));
  pipe_["ling_mla_prep"] = mk("ling_mla_prep_rdna2", sizeof(LingMlaPrepPush));
  pipe_["ling_mla_abs_q"] = mk("ling_mla_proj_rdna2", sizeof(LingMlaProjPush), {0u});
  pipe_["ling_mla_proj_v"] = mk("ling_mla_proj_rdna2", sizeof(LingMlaProjPush), {1u});
  pipe_["ling_mla_attn"] = mk("ling_mla_attn_rdna2", sizeof(LingMlaAttnPush));

  ling_upload_weights();

  // Optional DFlash companion drafter (direct inclusionAI/Ling-3.0-tiny-UBTree load).
  const bool hasDraft = !opt_.draft.empty();
  if (hasDraft) {
    if (c.layers <= 22u) throw sq::Error("ling DFlash requires target layers >= 23 (target_layer_ids up to 22)");
    lingDflash_ = std::make_unique<LingDFlash>();
    lingDflash_->load_dir(opt_.draft, c.hidden, c.heads);
    std::fprintf(stderr, "ling-dflash: loaded %s (%u layers, hidden %u, ignored %u selector tensors, INT8 %.1f MiB)\n",
                 opt_.draft.filename().c_str(), lingDflash_->layers_, lingDflash_->hidden_,
                 lingDflash_->ignoredSelectorTensors_, lingDflash_->quantWeightBytes_ / 1048576.0);
  }

  // State allocation: 18 KDA layers (S[16,128,128] FP32 + convRing[3,6144] FP32)
  uint32_t kdaLayers = 0, mlaLayers = 0;
  for (bool full : c.fullAttention) (full ? mlaLayers : kdaLayers)++;
  gdnLayers_ = kdaLayers;
  const uint32_t C = 3u * c.heads * c.headDim; // 6144
  const uint64_t kdaLayerBytes = uint64_t(c.heads) * 128u * 128u * 4u + 3ull * C * 4u;
  state_ = gpu_.alloc(uint64_t(kdaLayers) * kdaLayerBytes, "ling kda state");
  if (hasDraft) {
    specState_ = gpu_.alloc(state_.size, "ling spec kda backup");
    const uint32_t D = c.heads * c.headDim;
    const uint64_t kdaInLayerBytes = uint64_t(16u) * C * 4u + uint64_t(16u) * D * 4u +
                                     uint64_t(16u) * c.heads * 4u;
    specKdaIn_ = gpu_.alloc(uint64_t(kdaLayers) * kdaInLayerBytes, "ling spec kda inputs");
  }

  // Compressed MLA KV cache: 6 layers * capacity * (512 + 64) * 2 B = 1,152 B/token/layer
  kvElemBytes_ = (c.kvLoraRank + c.qkRopeHeadDim) * 2u; // 1152
  const uint64_t kvTotalBytes = uint64_t(mlaLayers) * opt_.capacity * kvElemBytes_;
  kv_ = gpu_.alloc(kvTotalBytes, "ling mla kv");
  kvCommitted_ = opt_.capacity;

  // Scratch buffer sized for prefill chunk (cap at 512 tokens to bound K16 GTT footprint)
  if (opt_.chunk > 512u) opt_.chunk = 512u;
  const uint32_t Tmax = std::max<uint32_t>(1u, opt_.chunk);
  const uint32_t Smax = std::max<uint32_t>(Tmax, hasDraft ? 16u : 1u);
  lingTmax_ = Smax;
  const uint32_t H = c.hidden;
  const uint32_t A8S = 5120u; // 512-B header + up to 4608 INT8 codes
  uint64_t at = 0;
  auto reg = [&](const char *name, uint64_t bytes) {
    off_[name] = at;
    at += (bytes + 255ull) & ~255ull;
  };
  reg("x", uint64_t(Smax) * H * 4u);
  reg("xn", uint64_t(Smax) * H * 4u);
  reg("a8", uint64_t(Smax) * A8S);
  reg("qkv", uint64_t(Smax) * C * 4u);
  reg("conv", uint64_t(Smax) * C * 4u);
  reg("kda_f", uint64_t(Smax) * c.heads * c.headDim * 4u);
  reg("kda_g", uint64_t(Smax) * c.heads * c.headDim * 4u);
  reg("kda_b", uint64_t(Smax) * c.heads * 4u);
  reg("attn_o", uint64_t(Smax) * c.heads * c.headDim * 4u);
  reg("qa", uint64_t(Smax) * c.qLoraRank * 4u);
  reg("qan", uint64_t(Smax) * c.qLoraRank * 4u);
  reg("qb", uint64_t(Smax) * c.heads * (c.qkNopeHeadDim + c.qkRopeHeadDim) * 4u);
  reg("kva", uint64_t(Smax) * 640u * 4u); // padded to 640
  reg("qabs", uint64_t(Smax) * c.heads * (c.kvLoraRank + c.qkRopeHeadDim) * 4u);
  reg("olat", uint64_t(Smax) * c.heads * c.kvLoraRank * 4u);
  reg("mgate", uint64_t(Smax) * c.heads * 4u);
  reg("tmp", uint64_t(Smax) * H * 4u);
  reg("dense_gu", uint64_t(Smax) * 2u * c.denseFf * 4u);
  reg("rlog", uint64_t(Smax) * c.experts * 4u);
  reg("sel", uint64_t(Smax) * c.topK * 4u);
  reg("wts", uint64_t(Smax) * (c.topK + 1u) * 4u);
  reg("sh_gu", uint64_t(Smax) * 2u * c.sharedFf * 4u);
  reg("ys", uint64_t(Smax) * H * 4u);
  const uint32_t M = Smax * c.topK;
  reg("exl3_a", uint64_t(std::max<uint32_t>(M, Smax)) * 4608u);
  reg("gu", uint64_t(M) * 2u * c.expertFf * 4u);
  reg("yd", uint64_t(M + 1u) * H * 4u);
  reg("cnt", uint64_t(c.experts) * 4u);
  reg("off", uint64_t(c.experts) * 4u);
  reg("tok", uint64_t(M) * 4u);
  reg("exp", uint64_t(M) * 4u);
  reg("pos", uint64_t(M) * 4u);
  reg("ind", 16u * 4u);
  reg("tiles", uint64_t(c.experts + M) * 8u);
  if (hasDraft) reg("dftap", 5ull * Smax * H * 4u);
  scratch_ = gpu_.alloc(at, "ling scratch");

  // Host-visible IO buffer (logits + input embeddings; reserve padded headN for exl3_gemv)
  const uint32_t headN = uint32_t(ck_.weight("text.output_head").n);
  const uint32_t logitStride = std::max<uint32_t>(c.vocab, headN);
  const uint32_t logitRows = hasDraft ? 16u : 1u;
  ioLogitsOff_ = H * 4u + 256u;
  ioEmbedOff_ = (ioLogitsOff_ + uint64_t(logitRows) * logitStride * 4u + 4095ull) & ~4095ull;
  io_ = gpu_.alloc_host(ioEmbedOff_ + uint64_t(Smax) * H * 4u, "ling io");
  if (hasDraft) lingDflash_->init_gpu(gpu_, spv, opt_.capacity, Smax);

  reset();
}

void Model::ling_linear_i8(const std::string &wname, uint64_t inAddr, uint32_t T,
                           uint64_t outAddr, bool swiglu) {
  const auto &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k), N = uint32_t(w.n);
  const uint32_t A8S = 5120u;
  const uint64_t a8 = scratch_.address + off_["a8"];
  const std::string qp = (swiglu ? "quant_swiglu_" : "quant_") + std::to_string(K);
  QuantPush q{inAddr, 0, 0, 0, 0, 0, a8, K, swiglu ? (2u * K) : K, 0, 0, A8S, 0.0f, 0.0f};
  gpu_.dispatch(pipe_.at(qp), q, T);
  gpu_.barrier();
  if (T == 1u) {
    GemvI8Push g{addr(w.core), a8, addr(w.outputScale), outAddr, 0, K, N, 0, 0};
    gpu_.dispatch(pipe_.at("gemv_i8"), g, (N + 3u) / 4u);
  } else {
    GemmPush g{addr(w.core), a8, addr(w.outputScale), outAddr, 0, 0, 0, 0,
               K, N, 0, 0, T, N, 0, 0, 0};
    gpu_.dispatch(pipe_.at("gemm_i8_ling"), g, (N + 127u) / 128u, (T + 63u) / 64u);
  }
  gpu_.barrier();
}

void Model::ling_linear_bf16(const std::string &wname, uint64_t inAddr, uint32_t T,
                             uint64_t outAddr) {
  const auto &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k), N = uint32_t(w.n);
  if (T == 1u) {
    Bf16Push p{addr(w.core), inAddr, outAddr, K, N};
    gpu_.dispatch(pipe_.at("gemv_bf16"), p, (N + 3u) / 4u);
  } else {
    LingBf16GemmPush p{addr(w.core), inAddr, outAddr, K, N, T};
    gpu_.dispatch(pipe_.at("gemm_bf16_ling"), p, (N + 63u) / 64u, (T + 63u) / 64u);
  }
  gpu_.barrier();
}

void Model::ling_layer(uint32_t L, uint32_t T, uint32_t pos0, uint32_t kdaIdx, uint32_t mlaIdx,
                       bool captureKda) {
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const std::string p = "text.layers." + std::to_string(L) + ".";
  auto R = [&](const char *name) { return scratch_.address + off_.at(name); };

  // 1. Pre-attention RMSNorm (offset = 0)
  NormPush n1{R("x"), addr(p + "input_norm"), R("xn"), 0, H, 0u, c.eps};
  gpu_.dispatch(pipe_.at("rmsnorm"), n1, T);
  gpu_.barrier();

  // 2. KDA or MLA
  if (!c.fullAttention[L]) {
    const uint32_t C = 3u * c.heads * c.headDim; // 6144
    const uint64_t kdaLayerBytes = uint64_t(c.heads) * 128u * 128u * 4u + 3ull * C * 4u;
    const uint64_t sAddr = state_.address + uint64_t(kdaIdx) * kdaLayerBytes;
    const uint64_t ringAddr = sAddr + uint64_t(c.heads) * 128u * 128u * 4u;

    ling_linear_i8(p + "kda.qkv", R("xn"), T, R("qkv"));
    ling_linear_i8(p + "kda.f", R("xn"), T, R("kda_f"));
    ling_linear_i8(p + "kda.g", R("xn"), T, R("kda_g"));
    ling_linear_bf16(p + "kda.b", R("xn"), T, R("kda_b"));

    // Verify path: stash KDA inputs for fast KDA-only commit (qkv, f, b; fixed 16-token stride).
    if (captureKda) {
      const uint32_t D = c.heads * c.headDim;
      const uint64_t qkvStride = uint64_t(16u) * C * 4u;
      const uint64_t fStride = uint64_t(16u) * D * 4u;
      const uint64_t bStride = uint64_t(16u) * c.heads * 4u;
      const uint64_t layerInBytes = qkvStride + fStride + bStride;
      uint64_t base = uint64_t(kdaIdx) * layerInBytes;
      gpu_.copy(scratch_, off_.at("qkv"), specKdaIn_, base, uint64_t(T) * C * 4u);
      gpu_.copy(scratch_, off_.at("kda_f"), specKdaIn_, base + qkvStride, uint64_t(T) * D * 4u);
      gpu_.copy(scratch_, off_.at("kda_b"), specKdaIn_, base + qkvStride + fStride,
                uint64_t(T) * c.heads * 4u);
      gpu_.barrier();
    }

    if (T == 1u) {
      ConvPush cp{R("qkv"), addr(p + "kda.conv"), ringAddr, R("conv"), C, c.heads, c.headDim, c.eps};
      gpu_.dispatch(pipe_.at("gdn_conv"), cp, 3u * c.heads);
    } else {
      ConvBPush cp{R("qkv"), addr(p + "kda.conv"), ringAddr, R("conv"), ringAddr,
                   C, c.heads, c.headDim, T, C, c.eps};
      gpu_.dispatch(pipe_.at("gdn_conv_b"), cp, 3u * c.heads);
    }
    gpu_.barrier();

    LingKdaRecPush rp{R("conv"), R("kda_f"), R("kda_b"), addr(p + "kda.a_log"),
                      addr(p + "kda.dt_bias"), sAddr, sAddr, R("attn_o"),
                      addr(p + "kda.o_norm"), R("kda_g"),
                      c.heads, T, C, c.heads * c.headDim, c.heads, c.heads * c.headDim,
                      c.eps, c.kdaLowerBound};
    gpu_.dispatch(pipe_.at("ling_kda_rec"), rp, c.heads);
    gpu_.barrier();

    ling_linear_i8(p + "kda.o", R("attn_o"), T, R("tmp"));
  } else {
    const uint64_t kvSlice = kv_.address + uint64_t(mlaIdx) * opt_.capacity * kvElemBytes_;
    ling_linear_i8(p + "mla.q_a", R("xn"), T, R("qa"));
    NormPush qn{R("qa"), addr(p + "mla.q_a_norm"), R("qan"), 0, c.qLoraRank, 0u, c.eps};
    gpu_.dispatch(pipe_.at("rmsnorm"), qn, T);
    gpu_.barrier();

    ling_linear_i8(p + "mla.q_b", R("qan"), T, R("qb"));
    ling_linear_i8(p + "mla.kv_a", R("xn"), T, R("kva"));
    if (c.mlaHeadGate) ling_linear_bf16(p + "mla.g_proj", R("xn"), T, R("mgate"));

    LingMlaPrepPush pp{R("qb"), R("kva"), addr(p + "mla.kv_a_norm"), kvSlice,
                       c.heads, c.qkNopeHeadDim, c.qkRopeHeadDim, c.kvLoraRank,
                       640u, pos0, c.eps, c.ropeTheta};
    gpu_.dispatch(pipe_.at("ling_mla_prep"), pp, T, c.heads + 1u);
    gpu_.barrier();

    LingMlaProjPush absP{R("qb"), addr(p + "mla.w_uk_t"), 0, R("qabs"),
                         c.heads, c.qkNopeHeadDim, c.qkRopeHeadDim, c.kvLoraRank, c.vHeadDim, 0u};
    gpu_.dispatch(pipe_.at("ling_mla_abs_q"), absP, c.heads * ((c.kvLoraRank >> 5u) + 1u), T);
    gpu_.barrier();

    const float smScale = 1.0f / std::sqrt(float(c.qkNopeHeadDim + c.qkRopeHeadDim));
    LingMlaAttnPush ap{R("qabs"), kvSlice, R("olat"), c.heads, c.kvLoraRank, c.qkRopeHeadDim, pos0, smScale};
    gpu_.dispatch(pipe_.at("ling_mla_attn"), ap, c.heads, T);
    gpu_.barrier();

    LingMlaProjPush vP{R("olat"), addr(p + "mla.w_uv"), c.mlaHeadGate ? R("mgate") : 0, R("attn_o"),
                       c.heads, c.qkNopeHeadDim, c.qkRopeHeadDim, c.kvLoraRank, c.vHeadDim, c.heads};
    gpu_.dispatch(pipe_.at("ling_mla_proj_v"), vP, c.heads * (c.vHeadDim >> 5u), T);
    gpu_.barrier();

    ling_linear_i8(p + "mla.dense", R("attn_o"), T, R("tmp"));
  }

  // 3. Residual add + post-attention RMSNorm (offset = 0)
  CombineNormPush cn{R("x"), R("tmp"), addr(p + "post_attn_norm"), R("xn"), H, 0u, c.eps};
  gpu_.dispatch(pipe_.at("combine_norm"), cn, T);
  gpu_.barrier();

  // 4. MLP: Dense (L < firstKDenseReplace) or MoE (L >= firstKDenseReplace)
  if (L < c.firstKDenseReplace) {
    ling_linear_i8(p + "mlp.gate_up", R("xn"), T, R("dense_gu"));
    ling_linear_i8(p + "mlp.down", R("dense_gu"), T, R("tmp"), true);
    CombinePush addOnly{R("x"), R("tmp"), 0, T * H, 0u};
    gpu_.dispatch(pipe_.at("combine"), addOnly, (T * H + 255u) / 256u);
    gpu_.barrier();
  } else {
    // Router + group-limited sigmoid top-K
    ling_linear_bf16(p + "moe.router", R("xn"), T, R("rlog"));
    LingTopkPush tk{R("rlog"), addr(p + "moe.expert_bias"), R("sel"), R("wts"),
                    c.experts, c.topK, c.nGroup, c.topkGroup, c.routeScale};
    gpu_.dispatch(pipe_.at("ling_topk"), tk, T);
    gpu_.barrier();

    // Shared expert (for T == 1, place directly in yd[topK] so combine.comp adds routed + shared in one pass)
    if (c.numSharedExperts > 0u) {
      ling_linear_i8(p + "moe.shared.gate", R("xn"), T, R("sh_gu"));
      const uint64_t shDst = (T == 1u) ? (R("yd") + uint64_t(c.topK) * H * 4u) : R("ys");
      ling_linear_i8(p + "moe.shared.down", R("sh_gu"), T, shDst, true);
    }

    // Routed EXL3 experts
    const auto &wg = ck_.weight(p + "moe.experts.0.gate");
    const auto &wu = ck_.weight(p + "moe.experts.0.up");
    const auto &wd = ck_.weight(p + "moe.experts.0.down");
    const uint32_t F = c.expertFf;
    const uint32_t guStrideB = (H / 16u) * (F / 16u) * wg.exl3Bits * 32u;
    const uint32_t dnStrideB = (F / 16u) * (H / 16u) * wd.exl3Bits * 32u;

    if (T == 1u) {
      // Decode: 8 routed expert slots via exl3_quant + exl3_gemv
      LingExl3QuantPush qg{R("xn"), addr(wg.suh), R("sel"), 0, R("exl3_a"), H, 0, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r1"), qg, c.topK);
      gpu_.barrier();
      LingExl3GemvPush gg{addr(wg.core), R("exl3_a"), addr(wg.svh), R("gu"), R("sel"),
                          H, F, guStrideB, 4608u, 2u * F, 0u};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(wg.exl3Bits)), gg, F / 128u, c.topK);
      gpu_.barrier();

      LingExl3QuantPush qu{R("xn"), addr(wu.suh), R("sel"), 0, R("exl3_a"), H, 0, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r1"), qu, c.topK);
      gpu_.barrier();
      LingExl3GemvPush guP{addr(wu.core), R("exl3_a"), addr(wu.svh), R("gu"), R("sel"),
                           H, F, guStrideB, 4608u, 2u * F, F};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(wu.exl3Bits)), guP, F / 128u, c.topK);
      gpu_.barrier();

      LingExl3QuantPush qd{R("gu"), addr(wd.suh), R("sel"), 0, R("exl3_a"), F, 2u * F, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_swiglu_512_r1"), qd, c.topK);
      gpu_.barrier();
      LingExl3GemvPush gd{addr(wd.core), R("exl3_a"), addr(wd.svh), R("yd"), R("sel"),
                          F, H, dnStrideB, 4608u, H, 0u};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(wd.exl3Bits)), gd, H / 128u, c.topK);
      gpu_.barrier();

      // combine.comp sums k = 0..topK (routed slots 0..topK-1 + shared slot topK with wts[topK]=1.0)
      CombinePush cb{R("x"), R("yd"), R("wts"), H, c.topK};
      gpu_.dispatch(pipe_.at("combine"), cb, (H + 255u) / 256u);
      gpu_.barrier();
    } else {
      // Prefill: bucket tokens by expert via group.comp + exl3_gemm_rdna2 indirect dispatch
      const uint32_t M = T * c.topK;
      GroupPush gp{R("sel"), R("cnt"), R("off"), R("tok"), R("exp"), R("pos"), R("ind"), R("tiles"),
                   T, c.topK, c.experts, F / 128u, H / 128u, 64u};
      gpu_.dispatch(pipe_.at("group"), gp, 1u);
      gpu_.barrier();

      LingExl3QuantPush qg{R("xn"), addr(wg.suh), R("exp"), R("tok"), R("exl3_a"), H, H, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r0"), qg, M);
      gpu_.barrier();
      LingExl3GemmPush gg{addr(wg.core), R("exl3_a"), addr(wg.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                          H, F, guStrideB, 4608u, 2u * F, 0u};
      gpu_.dispatch_indirect(pipe_.at("exl3_gemm_" + std::to_string(wg.exl3Bits)), gg, scratch_, off_["ind"]);
      gpu_.barrier();

      LingExl3QuantPush qu{R("xn"), addr(wu.suh), R("exp"), R("tok"), R("exl3_a"), H, H, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r0"), qu, M);
      gpu_.barrier();
      LingExl3GemmPush guP{addr(wu.core), R("exl3_a"), addr(wu.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                           H, F, guStrideB, 4608u, 2u * F, F};
      gpu_.dispatch_indirect(pipe_.at("exl3_gemm_" + std::to_string(wu.exl3Bits)), guP, scratch_, off_["ind"]);
      gpu_.barrier();

      LingExl3QuantPush qd{R("gu"), addr(wd.suh), R("exp"), 0, R("exl3_a"), F, 2u * F, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_swiglu_512_r0"), qd, M);
      gpu_.barrier();
      LingExl3GemmPush gd{addr(wd.core), R("exl3_a"), addr(wd.svh), R("yd"), R("cnt"), R("off"), R("tiles"),
                          F, H, dnStrideB, 4608u, H, 0u};
      gpu_.dispatch_indirect(pipe_.at("exl3_gemm_" + std::to_string(wd.exl3Bits)), gd, scratch_, off_["ind"] + 12u);
      gpu_.barrier();

      CombineMoePush cm{R("x"), R("yd"), R("ys"), R("wts"), R("pos"), H, c.topK};
      gpu_.dispatch(pipe_.at("combine_moe"), cm, (H + 255u) / 256u, T);
      gpu_.barrier();
    }
  }

  // DFlash target feature tap: completed post-layer residual stream at layers 4,8,12,16,22.
  if (lingDflash_) {
    int tapIdx = (L == 4u) ? 0 : (L == 8u) ? 1 : (L == 12u) ? 2 : (L == 16u) ? 3 : (L == 22u) ? 4 : -1;
    if (tapIdx >= 0) {
      uint64_t dstOff = off_.at("dftap") + uint64_t(tapIdx) * lingTmax_ * H * 4u;
      gpu_.copy(scratch_, off_["x"], scratch_, dstOff, uint64_t(T) * H * 4u);
      gpu_.barrier();
    }
  }
}

void Model::ling_store_draft_context(uint32_t T, uint32_t pos0) {
  if (!lingDflash_) return;
  lingDflash_->store_context(gpu_, scratch_.address + off_.at("dftap"), lingTmax_, T, pos0);
}

void Model::ling_head(uint64_t xLastAddr) {
  ling_head_batch(xLastAddr, 1u, io_.address + ioLogitsOff_);
}

void Model::ling_head_batch(uint64_t xAddr, uint32_t T, uint64_t outLogitsAddr) {
  const auto &c = ck_.config();
  auto R = [&](const char *name) { return scratch_.address + off_.at(name); };
  NormPush fn{xAddr, addr("text.norm"), R("xn"), 0, c.hidden, 0u, c.eps};
  gpu_.dispatch(pipe_.at("rmsnorm"), fn, T);
  gpu_.barrier();
  ling_lm_head_batch(R("xn"), T, outLogitsAddr);
}

void Model::ling_lm_head_batch(uint64_t xNormAddr, uint32_t T, uint64_t outLogitsAddr) {
  const auto &c = ck_.config();
  const auto &hw = ck_.weight("text.output_head");
  auto R = [&](const char *name) { return scratch_.address + off_.at(name); };
  const uint32_t headN = uint32_t(hw.n);
  const uint32_t rowStride = std::max<uint32_t>(c.vocab, headN);
  LingExl3QuantPush qh{xNormAddr, addr(hw.suh), 0, 0, R("exl3_a"), c.hidden, c.hidden, 4608u, 0};
  gpu_.dispatch(pipe_.at("exl3_quant_H_r1"), qh, T);
  gpu_.barrier();
  LingExl3GemvPush gh{addr(hw.core), R("exl3_a"), addr(hw.svh), outLogitsAddr, 0,
                      c.hidden, headN, 0u, 4608u, rowStride, 0u};
  gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(hw.exl3Bits)), gh, headN / 128u, T);
  gpu_.barrier();
}

std::vector<float> Model::ling_step(uint32_t token, int stopAfter) {
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("context capacity exhausted");
  const uint32_t H = c.hidden;

  float *embDst = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
  embed_token(token, embDst);

  gpu_.begin();
  gpu_.copy(io_, ioEmbedOff_, scratch_, off_["x"], uint64_t(H) * 4u);
  gpu_.barrier();

  uint32_t kdaIdx = 0, mlaIdx = 0;
  for (uint32_t L = 0; L < c.layers; ++L) {
    ling_layer(L, 1u, pos_, kdaIdx, mlaIdx);
    if (c.fullAttention[L]) mlaIdx++; else kdaIdx++;
    if (stopAfter >= 0 && int(L) == stopAfter) break;
  }

  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["x"], io_, 0, uint64_t(H) * 4u);
    gpu_.submit_wait();
    pos_++;
    std::vector<float> out(H);
    std::memcpy(out.data(), io_.map, uint64_t(H) * 4u);
    return out;
  }

  ling_store_draft_context(1u, pos_);
  ling_head(scratch_.address + off_["x"]);
  gpu_.submit_wait();
  pos_++;
  const uint32_t headN = uint32_t(ck_.weight("text.output_head").n);
  lastLogits_.resize(c.vocab);
  std::memcpy(lastLogits_.data(), static_cast<const uint8_t *>(io_.map) + ioLogitsOff_,
              uint64_t(c.vocab) * 4u);
  (void)headN;
  return lastLogits_;
}

void Model::ling_prefill(const std::vector<uint32_t> &ids) {
  if (ids.empty()) return;
  const auto &c = ck_.config();
  if (pos_ + ids.size() > opt_.capacity) throw sq::Error("context capacity exhausted");
  const uint32_t H = c.hidden;
  const uint32_t total = uint32_t(ids.size());

  for (uint32_t done = 0; done < total;) {
    // Keep per-submit GPU duration well below the 2 s AMDGPU TDR watchdog as MLA KV grows.
    uint32_t maxT = opt_.chunk;
    if (pos_ >= 65536u) maxT = std::min<uint32_t>(maxT, 32u);
    else if (pos_ >= 16384u) maxT = std::min<uint32_t>(maxT, 64u);
    else if (pos_ >= 4096u) maxT = std::min<uint32_t>(maxT, 128u);
    else if (pos_ >= 1536u) maxT = std::min<uint32_t>(maxT, 256u);
    const uint32_t T = std::min<uint32_t>(maxT, total - done);
    float *embDst = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
    for (uint32_t t = 0; t < T; ++t)
      embed_token(ids[done + t], embDst + size_t(t) * H);

    gpu_.begin();
    gpu_.copy(io_, ioEmbedOff_, scratch_, off_["x"], uint64_t(T) * H * 4u);
    gpu_.barrier();

    uint32_t kdaIdx = 0, mlaIdx = 0;
    for (uint32_t L = 0; L < c.layers; ++L) {
      ling_layer(L, T, pos_, kdaIdx, mlaIdx);
      if (c.fullAttention[L]) {
        mlaIdx++;
        if (L + 1u < c.layers) {
          gpu_.submit_wait();
          gpu_.begin();
        }
      } else {
        kdaIdx++;
      }
    }
    ling_store_draft_context(T, pos_);
    if (done + T == total) {
      ling_head(scratch_.address + off_["x"] + uint64_t(T - 1u) * H * 4u);
    }
    gpu_.submit_wait();
    pos_ += T;
    done += T;
    emit_prefill_progress(0, total, total, done, total);
  }
  lastLogits_.resize(c.vocab);
  std::memcpy(lastLogits_.data(), static_cast<const uint8_t *>(io_.map) + ioLogitsOff_,
              uint64_t(c.vocab) * 4u);
}


void Model::ling_verify_forward(const std::vector<uint32_t> &tokens,
                                std::vector<std::vector<float>> &outLogits) {
  if (!lingDflash_)
    throw sq::Error("ling_verify_forward requires --draft Ling DFlash directory");
  const auto &c = ck_.config();
  const uint32_t T = uint32_t(tokens.size());
  const uint32_t H = c.hidden;
  if (T < 2u || T > 16u)
    throw sq::Error("ling_verify_forward: tokens.size()=" + std::to_string(T) + " must be in [2, 16]");
  if (pos_ + T > opt_.capacity)
    throw sq::Error("context capacity exhausted");
  float *emb = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
  for (uint32_t t = 0; t < T; ++t)
    embed_token(tokens[t], emb + uint64_t(t) * H);

  stamps_.clear();
  timing_.clear();
  gpu_.begin();
  // Pre-verify KDA compatibility backup (restored + fast KDA-only replay in verify_commit).
  gpu_.copy(state_, 0, specState_, 0, state_.size);
  gpu_.barrier();
  gpu_.copy(io_, ioEmbedOff_, scratch_, off_["x"], uint64_t(T) * H * 4u);
  gpu_.barrier();

  uint32_t kdaIdx = 0, mlaIdx = 0;
  for (uint32_t L = 0; L < c.layers; ++L) {
    ling_layer(L, T, pos_, kdaIdx, mlaIdx, /*captureKda=*/true);
    if (c.fullAttention[L]) mlaIdx++; else kdaIdx++;
    // Flush per MLA layer to stay below the 2 s AMDGPU TDR watchdog (same as prefill).
    if (c.fullAttention[L] && L + 1u < c.layers) {
      gpu_.submit_wait();
      gpu_.begin();
    }
  }
  ling_head_batch(scratch_.address + off_["x"], T, io_.address + ioLogitsOff_);
  stamp("head");
  gpu_.host_barrier();
  gpu_.submit_wait();

  lastVerifyT_ = T;
  outLogits.resize(T);
  const uint32_t headN = uint32_t(ck_.weight("text.output_head").n);
  const uint32_t rowStride = std::max<uint32_t>(c.vocab, headN);
  const float *src = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
  for (uint32_t t = 0; t < T; ++t) {
    outLogits[t].resize(c.vocab);
    std::memcpy(outLogits[t].data(), src + uint64_t(t) * rowStride, uint64_t(c.vocab) * 4u);
  }
}

void Model::ling_verify_commit(const std::vector<uint32_t> &tokens, uint32_t keep,
                               const std::vector<float> &finalLogits) {
  if (!lingDflash_)
    throw sq::Error("ling_verify_commit requires --draft Ling DFlash directory");
  const uint32_t T = uint32_t(tokens.size());
  if (keep == 0 || keep > T || T != lastVerifyT_)
    throw sq::Error("ling_verify_commit: bad keep count");
  const auto &c = ck_.config();
  const uint32_t C = 3u * c.heads * c.headDim;
  const uint32_t D = c.heads * c.headDim;
  const uint64_t kdaLayerBytes = uint64_t(c.heads) * 128u * 128u * 4u + 3ull * C * 4u;
  const uint64_t qkvStride = uint64_t(16u) * C * 4u;
  const uint64_t fStride = uint64_t(16u) * D * 4u;
  const uint64_t bStride = uint64_t(16u) * c.heads * 4u;
  const uint64_t layerInBytes = qkvStride + fStride + bStride;
  const uint64_t convAddr = scratch_.address + off_.at("conv");

  // Fast KDA-only commit: restore pre-verify KDA/conv-ring state and replay only
  // gdn_conv(_b) + ling_kda_rec (out_ = 0) for `keep` tokens from the inputs saved
  // during ling_verify_forward. Zero MoE/MLA/dense projections/lm_head.
  // MLA KV for positions pos_..pos_+T-1 was already written during verify_forward
  // (advancing pos_ by keep keeps the accepted prefix; rejected tail rows are
  // overwritten by the next step). Draft context KV is committed from the already
  // captured target feature taps (dftap) for the accepted `keep` rows.
  gpu_.begin();
  gpu_.copy(specState_, 0, state_, 0, state_.size);
  gpu_.barrier();
  uint32_t kdaIdx = 0;
  for (uint32_t L = 0; L < c.layers; ++L) {
    if (c.fullAttention[L]) continue;
    const std::string p = "text.layers." + std::to_string(L) + ".";
    const uint64_t base = uint64_t(kdaIdx) * layerInBytes;
    const uint64_t inQkv = specKdaIn_.address + base;
    const uint64_t inF = inQkv + qkvStride;
    const uint64_t inB = inF + fStride;
    const uint64_t sAddr = state_.address + uint64_t(kdaIdx) * kdaLayerBytes;
    const uint64_t ringAddr = sAddr + uint64_t(c.heads) * 128u * 128u * 4u;

    if (keep == 1u) {
      ConvPush cp{inQkv, addr(p + "kda.conv"), ringAddr, convAddr, C, c.heads, c.headDim, c.eps};
      gpu_.dispatch(pipe_.at("gdn_conv"), cp, 3u * c.heads);
    } else {
      ConvBPush cp{inQkv, addr(p + "kda.conv"), ringAddr, convAddr, ringAddr,
                   C, c.heads, c.headDim, keep, C, c.eps};
      gpu_.dispatch(pipe_.at("gdn_conv_b"), cp, 3u * c.heads);
    }
    gpu_.barrier();
    LingKdaRecPush rp{convAddr, inF, inB, addr(p + "kda.a_log"), addr(p + "kda.dt_bias"),
                      sAddr, sAddr, 0ull, 0ull, 0ull,
                      c.heads, keep, C, D, c.heads, D, c.eps, c.kdaLowerBound};
    gpu_.dispatch(pipe_.at("ling_kda_rec"), rp, c.heads);
    gpu_.barrier();
    ++kdaIdx;
  }
  ling_store_draft_context(keep, pos_);
  gpu_.submit_wait();
  pos_ += keep;
  lastLogits_ = finalLogits;
}

std::vector<uint32_t> Model::ling_dflash_draft_block(uint32_t anchorTok, uint32_t K,
                                                      std::vector<std::vector<float>> *outLogits) {
  if (!lingDflash_)
    throw sq::Error("ling_dflash_draft_block requires --draft Ling DFlash directory");
  if (K == 0u || K > lingDflash_->blockSize_ - 1u)
    throw sq::Error("ling_dflash_draft_block: K out of range");
  const auto &c = ck_.config();
  const uint32_t H = c.hidden;
  const uint32_t T = K + 1u;
  if (pos_ + T > opt_.capacity)
    throw sq::Error("context capacity exhausted");
  std::vector<float> emb(size_t(T) * H);
  embed_token(anchorTok, emb.data());
  std::vector<float> mask(H);
  embed_token(lingDflash_->maskTokenId_, mask.data());
  for (uint32_t t = 1; t < T; ++t)
    std::memcpy(emb.data() + size_t(t) * H, mask.data(), size_t(H) * 4u);

  gpu_.begin();
  lingDflash_->forward_backbone_host(gpu_, emb.data(), T, pos_);
  const uint32_t headN = uint32_t(ck_.weight("text.output_head").n);
  const uint32_t rowStride = std::max<uint32_t>(c.vocab, headN);
  const uint64_t logitsAddr = io_.address + ioLogitsOff_;
  // Anchor-inclusive convention: rows 1..K (not row 0) predict positions pos_+1..pos_+K.
  ling_lm_head_batch(lingDflash_->final_hidden_addr() + uint64_t(H) * 4u, K, logitsAddr);
  lingDflash_->argmax_rows(gpu_, logitsAddr, K, c.vocab, rowStride);
  gpu_.host_barrier();
  gpu_.submit_wait();

  std::vector<uint32_t> ids(K);
  std::memcpy(ids.data(), lingDflash_->ids_host(), size_t(K) * 4u);
  if (outLogits) {
    outLogits->resize(K);
    const float *src = reinterpret_cast<const float *>(static_cast<const uint8_t *>(io_.map) + ioLogitsOff_);
    for (uint32_t t = 0; t < K; ++t) {
      (*outLogits)[t].resize(c.vocab);
      std::memcpy((*outLogits)[t].data(), src + uint64_t(t) * rowStride, uint64_t(c.vocab) * 4u);
    }
  }
  return ids;
}

} // namespace eng
