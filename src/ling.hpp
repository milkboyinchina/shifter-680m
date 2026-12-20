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
struct LingMlaDecPush { uint64_t qAbs, kvCache, part; uint32_t heads, kvLora, ropeDim, pos0, splits; float scale; };
struct LingMlaMergePush { uint64_t part, oLat; uint32_t heads, kvLora, splits; };
struct LingMlaPfPush { uint64_t qAbs, kvCache, oLat; uint32_t heads, kvLora, ropeDim, pos0, T; float scale; };
struct LingBf16GemmPush { uint64_t w, x, y; uint32_t K, rows, T; };
struct LingExl3QuantPush { uint64_t x, suh, sel, tok, out; uint32_t K, xStride, outStride, pad; };
struct LingExl3GemvPush { uint64_t trellis, a_rec, svh, out, sel; uint32_t K, N, expertStrideBytes, aStrideB, outStride, outColOff; };
struct LingExl3GemmPush { uint64_t trellis, a_rec, svh, y, cnt, off, tiles; uint32_t K, N, expertStrideBytes, aStrideB, yStride, yColOff; };

constexpr uint32_t LingMaxTimestamps = 2048;

bool ling_env_enabled(const char *name) {
  const char *v = std::getenv(name);
  return v && std::strcmp(v, "1") == 0;
}

uint32_t ling_env_u32(const char *name, uint32_t fallback) {
  const char *v = std::getenv(name);
  if (!v || !*v) return fallback;
  char *end = nullptr;
  unsigned long n = std::strtoul(v, &end, 10);
  if (!end || *end != '\0') return fallback;
  return uint32_t(n);
}

struct LingHistStats {
  uint32_t active = 0, min = 0, max = 0, tiles = 0;
  double median = 0.0, p90 = 0.0;
};

LingHistStats ling_hist_stats(const uint32_t *cnt, uint32_t n) {
  LingHistStats s;
  if (n == 0)
    return s;
  std::vector<uint32_t> sorted(cnt, cnt + n);
  std::sort(sorted.begin(), sorted.end());
  s.min = sorted.front();
  s.max = sorted.back();
  s.median = (double(sorted[(n - 1) / 2]) + double(sorted[n / 2])) * 0.5;
  // Nearest-rank p90: index ceil(0.90 * n) - 1.
  s.p90 = double(sorted[(uint64_t(n) * 9u + 9u) / 10u - 1u]);
  for (uint32_t v : sorted) {
    s.active += v > 0;
    if (v > 0)
      s.tiles += (v + 63u) / 64u;
  }
  return s;
}

std::string ling_stage_string(const std::map<std::string, double> &stages,
                              double scale = 1.0) {
  std::string out;
  char buf[64];
  for (const auto &[name, ms] : stages) {
    if (!out.empty())
      out.push_back(',');
    std::snprintf(buf, sizeof(buf), "%s:%.3f", name.c_str(), ms * scale);
    out += buf;
  }
  return out.empty() ? "none" : out;
}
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
      if (ck_.has_weight(p + "mlp.up")) {
        add_w(p + "mlp.gate");
        add_w(p + "mlp.up");
      } else {
        add_w(p + "mlp.gate_up");
      }
      add_w(p + "mlp.down");
    } else {
      add_w(p + "moe.router");
      add_w(p + "moe.expert_bias");
      if (c.numSharedExperts > 0u) {
        if (ck_.has_weight(p + "moe.shared.up")) {
          add_w(p + "moe.shared.gate");
          add_w(p + "moe.shared.up");
        } else {
          add_w(p + "moe.shared.gate");
        }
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
  // Read the opt-in flags once per model. Histogram mode implies profiling;
  // both unset leaves the normal Ling path without timestamps or readbacks.
  lingProf_.hist = ling_env_enabled("ENGINE_LING_PROFILE_HIST");
  lingProf_.enabled = ling_env_enabled("ENGINE_LING_PROFILE") || lingProf_.hist;
  lingMlaLegacy_ = ling_env_enabled("ENGINE_LING_MLA_LEGACY");
  lingPosSchedule_ = 0u;
  if (const char *sched = std::getenv("ENGINE_LING_POS_SCHEDULE"); sched && *sched) {
    if (std::strcmp(sched, "mid") == 0) lingPosSchedule_ = 1u;
    else if (std::strcmp(sched, "flat") == 0) lingPosSchedule_ = 2u;
    else if (std::strcmp(sched, "strict") != 0)
      std::fprintf(stderr,
                   "ling: unknown ENGINE_LING_POS_SCHEDULE='%s' (strict|mid|flat), using strict\n",
                   sched);
  }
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
  pipe_["exl3_quant_1536_r1"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(1536u / 128u) * 32u, 0u, 0u, 1u});
  pipe_["exl3_quant_1536_r0"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(1536u / 128u) * 32u, 0u, 0u, 0u});
  pipe_["exl3_quant_256_r1"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(256u / 128u) * 32u, 0u, 0u, 1u});
  pipe_["exl3_quant_256_r0"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(256u / 128u) * 32u, 0u, 0u, 0u});
  pipe_["exl3_quant_2048_r1"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(2048u / 128u) * 32u, 0u, 0u, 1u});
  pipe_["exl3_quant_2048_r0"] = mk("exl3_quant", sizeof(LingExl3QuantPush), {(2048u / 128u) * 32u, 0u, 0u, 0u});
  // K=4608 exceeds exl3_quant's 1024-thread limit: wave-looping additive variant.
  pipe_["exl3_quant_4608_r1"] = mk("ling_exl3_quant_rdna2", sizeof(LingExl3QuantPush), {0u, 1u});
  pipe_["exl3_quant_4608_r0"] = mk("ling_exl3_quant_rdna2", sizeof(LingExl3QuantPush), {0u, 0u});
  pipe_["exl3_quant_swiglu_4608_r1"] = mk("ling_exl3_quant_rdna2", sizeof(LingExl3QuantPush), {1u, 1u});
  pipe_["exl3_quant_swiglu_4608_r0"] = mk("ling_exl3_quant_rdna2", sizeof(LingExl3QuantPush), {1u, 0u});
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
  pipe_["ling_mla_attn_dec"] = mk("ling_mla_attn_dec_rdna2", sizeof(LingMlaDecPush));
  pipe_["ling_mla_merge"] = mk("ling_mla_merge_rdna2", sizeof(LingMlaMergePush));
  pipe_["ling_mla_attn_pf"] = mk("ling_mla_attn_pf_rdna2", sizeof(LingMlaPfPush));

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

  // Scratch buffer sized for the prefill chunk. The default 512 cap bounds the
  // K16 GTT footprint; ENGINE_LING_CHUNK raises it (max 2048) only for a
  // measured TDR-headroom window.
  const uint32_t chunkEnv = ling_env_u32("ENGINE_LING_CHUNK", 512u);
  const uint32_t chunkCap = std::min<uint32_t>(
      std::min<uint32_t>(chunkEnv, 2048u), std::max<uint32_t>(1u, opt_.capacity));
  if (opt_.chunk > chunkCap) opt_.chunk = chunkCap;
  const uint32_t Tmax = std::max<uint32_t>(1u, opt_.chunk);
  if (chunkEnv != 512u || lingPosSchedule_ != 0u)
    std::fprintf(stderr, "ling_prefill_config: chunk=%u pos_schedule=%s\n", opt_.chunk,
                 lingPosSchedule_ == 0u ? "strict" : lingPosSchedule_ == 1u ? "mid" : "flat");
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
  // Decode split-K partials: [64, heads, kvLora + 2] FP32 (~2 MiB at 16 heads).
  // Keep the legacy A/B path on its original scratch layout.
  if (!lingMlaLegacy_)
    reg("mla_part", uint64_t(64u) * c.heads * (c.kvLoraRank + 2u) * 4u);
  // K=4608 activation records (16 + 2*4608 = 9232 B) need a wider stride.
  reg("exl3_a_dense", uint64_t(Smax) * 9472u);
  reg("gu", uint64_t(M) * 2u * c.expertFf * 4u);
  reg("yd", uint64_t(M + 1u) * H * 4u);
  // group.comp has 256 invocations and writes cnt[0..255]/off[0..255]
  // unconditionally. Keep both regions at least 1 KiB even when E=128.
  reg("cnt", std::max<uint32_t>(256u, c.experts) * 4u);
  reg("off", std::max<uint32_t>(256u, c.experts) * 4u);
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
  // Dense exl3_gemm_rdna2 (tiles == 0) reads cnt[0] = tokens and off[0] = 0.
  denseCnt_ = gpu_.alloc_host(8u, "ling dense cnt");
  {
    auto *dc = static_cast<uint32_t *>(denseCnt_.map);
    dc[0] = 1u;
    dc[1] = 0u;
  }

  if (lingProf_.hist) {
    lingProf_.histLayers = 0;
    for (uint32_t L = 0; L < c.layers; ++L)
      lingProf_.histLayers += (L >= c.firstKDenseReplace);
    lingProf_.histBuf = gpu_.alloc_host(uint64_t(lingProf_.histLayers) * c.experts * 4u,
                                        "ling profile cnt");
  }
  if (hasDraft) lingDflash_->init_gpu(gpu_, spv, opt_.capacity, Smax);

  reset();
  if (lingProf_.enabled) {
    std::fprintf(stderr,
                 "ling_profile: event=init enabled=1 hist=%d hist_layers=%u hist_bytes=%zu "
                 "max_timestamps=%u\n",
                 lingProf_.hist ? 1 : 0, lingProf_.histLayers, lingProf_.histBuf.size,
                 LingMaxTimestamps);
  }
}

bool Model::ling_timestamps_enabled() const {
  return lingProf_.enabled || opt_.timing;
}

void Model::ling_reset_decode() {
  if (!lingProf_.enabled)
    return;
  lingProf_.decodeToken = 0;
  lingProf_.decodeSamples = 0;
  lingProf_.decodeSubmits = 0;
  lingProf_.decodeGpuMs = 0.0;
  lingProf_.decodeHostWaitMs = 0.0;
  lingProf_.decodeMaxGpuMs = 0.0;
  lingProf_.decodeMaxHostWaitMs = 0.0;
  lingProf_.decodeStages.clear();
}

void Model::ling_reset_profile() {
  if (!ling_timestamps_enabled())
    return;
  stamps_.clear();
  timing_.clear();
  lingProf_.submitId = 0;
  lingProf_.histLayer = 0;
  ling_reset_decode();
  ling_begin_call();
}

void Model::ling_begin_call() {
  if (!ling_timestamps_enabled())
    return;
  stamps_.clear();
  lingProf_.histLayer = 0;
  lingProf_.histSubmitBegin = 0;
  lingProf_.callSubmits = 0;
  lingProf_.callMla = 0;
  lingProf_.callGpuMs = 0.0;
  lingProf_.callHostWaitMs = 0.0;
  lingProf_.callMaxGpuMs = 0.0;
  lingProf_.callMaxHostWaitMs = 0.0;
  lingProf_.callStages.clear();
  if (ling_timestamps_enabled())
    timing_.clear();
}

void Model::ling_begin_submit() {
  if (!ling_timestamps_enabled())
    return;
  stamps_.clear();
  ling_stamp("start");
  lingProf_.histSubmitBegin = lingProf_.histLayer;
}

void Model::ling_stamp(const char *what) {
  if (!ling_timestamps_enabled())
    return;
  if (stamps_.size() >= LingMaxTimestamps)
    throw sq::Error("Ling timestamp pool exhausted");
  gpu_.write_ts(uint32_t(stamps_.size()));
  stamps_.push_back(what);
}

void Model::ling_submit_wait(uint32_t pos0, uint32_t T, uint32_t mlaIdx,
                             const char *phase, uint32_t chunk, uint32_t token) {
  const bool profile = lingProf_.enabled;
  const bool timestamps = ling_timestamps_enabled();
  std::chrono::steady_clock::time_point hostStart;
  if (profile)
    hostStart = std::chrono::steady_clock::now();
  gpu_.submit_wait();
  double hostWaitMs = 0.0;
  if (profile)
    hostWaitMs = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - hostStart).count();

  std::map<std::string, double> submitStages;
  double gpuMs = 0.0;
  if (timestamps && stamps_.size() > 1) {
    auto ts = gpu_.read_ts(uint32_t(stamps_.size()));
    gpuMs = ts.back() / 1e6;
    for (std::size_t k = 1; k < stamps_.size(); ++k) {
      const double stageMs = (ts[k] - ts[k - 1]) / 1e6;
      submitStages[stamps_[k]] += stageMs;
      timing_[stamps_[k]] += stageMs;
      if (profile)
        lingProf_.callStages[stamps_[k]] += stageMs;
    }
    timing_["total"] += gpuMs;
  }
  if (timestamps)
    stamps_.clear();
  if (!profile)
    return;

  const uint64_t submitId = ++lingProf_.submitId;
  ++lingProf_.callSubmits;
  lingProf_.callMla = mlaIdx;
  lingProf_.callGpuMs += gpuMs;
  lingProf_.callHostWaitMs += hostWaitMs;
  lingProf_.callMaxGpuMs = std::max(lingProf_.callMaxGpuMs, gpuMs);
  lingProf_.callMaxHostWaitMs = std::max(lingProf_.callMaxHostWaitMs, hostWaitMs);

  if (lingProf_.hist && lingProf_.histLayer > lingProf_.histSubmitBegin) {
    const auto *base = static_cast<const uint32_t *>(lingProf_.histBuf.map);
    for (uint32_t slot = lingProf_.histSubmitBegin; slot < lingProf_.histLayer; ++slot) {
      const auto s = ling_hist_stats(base + size_t(slot) * ck_.config().experts,
                                    ck_.config().experts);
      std::fprintf(stderr,
                   "ling_profile: event=hist phase=%s chunk=%u token=%u submit_id=%llu "
                   "pos0=%u T=%u layer=%u active=%u min=%u median=%.1f p90=%.1f "
                   "max=%u tiles=%u\n",
                   phase, chunk, token, (unsigned long long)submitId, pos0, T,
                   slot + ck_.config().firstKDenseReplace, s.active, s.min, s.median,
                   s.p90, s.max, s.tiles);
    }
  }

  // Keep decode stderr compact: retain every prefill submit and decode
  // submits at the same tokens that emit a call snapshot. Other decode
  // submits are still included in the 1..255 aggregate and its maxima.
  const bool decodeSnapshot = token != 0u &&
      (token == 1u || token == 64u || token == 128u || token == 192u || token == 255u);
  if (T > 1u || decodeSnapshot) {
    std::fprintf(stderr,
                 "ling_profile: event=submit phase=%s chunk=%u token=%u submit_id=%llu "
                 "pos0=%u T=%u mla=%u gpu_ms=%.3f host_wait_ms=%.3f "
                 "max_submit_ms=%.3f max_host_wait_ms=%.3f\n",
                 phase, chunk, token, (unsigned long long)submitId, pos0, T, mlaIdx,
                 gpuMs, hostWaitMs, lingProf_.callMaxGpuMs, lingProf_.callMaxHostWaitMs);
  }
}

void Model::ling_emit_call(const char *phase, uint32_t pos0, uint32_t T,
                           uint32_t chunk, uint32_t token) {
  if (!lingProf_.enabled)
    return;
  double stageSum = 0.0;
  for (const auto &[name, ms] : lingProf_.callStages) {
    (void)name;
    stageSum += ms;
  }
  const double residual = lingProf_.callGpuMs - stageSum;
  std::fprintf(stderr,
               "ling_profile: event=summary phase=%s chunk=%u token=%u pos0=%u T=%u "
               "submits=%u mla=%u gpu_ms=%.3f host_wait_ms=%.3f max_submit_ms=%.3f "
               "max_host_wait_ms=%.3f stage_sum_ms=%.3f residual_ms=%.3f stages=%s\n",
               phase, chunk, token, pos0, T, lingProf_.callSubmits, lingProf_.callMla,
               lingProf_.callGpuMs, lingProf_.callHostWaitMs, lingProf_.callMaxGpuMs,
               lingProf_.callMaxHostWaitMs, stageSum, residual,
               ling_stage_string(lingProf_.callStages).c_str());
}

void Model::ling_accumulate_decode() {
  if (!lingProf_.enabled)
    return;
  ++lingProf_.decodeToken;
  if (lingProf_.decodeSamples >= 255)
    return;
  ++lingProf_.decodeSamples;
  lingProf_.decodeSubmits += lingProf_.callSubmits;
  lingProf_.decodeGpuMs += lingProf_.callGpuMs;
  lingProf_.decodeHostWaitMs += lingProf_.callHostWaitMs;
  lingProf_.decodeMaxGpuMs = std::max(lingProf_.decodeMaxGpuMs, lingProf_.callMaxGpuMs);
  lingProf_.decodeMaxHostWaitMs =
      std::max(lingProf_.decodeMaxHostWaitMs, lingProf_.callMaxHostWaitMs);
  for (const auto &[name, ms] : lingProf_.callStages)
    lingProf_.decodeStages[name] += ms;
  if (lingProf_.decodeSamples == 255)
    ling_emit_decode_average();
}

void Model::ling_emit_decode_average() {
  if (!lingProf_.enabled || lingProf_.decodeSamples == 0)
    return;
  const double scale = 1.0 / double(lingProf_.decodeSamples);
  double stageSum = 0.0;
  for (const auto &[name, ms] : lingProf_.decodeStages) {
    (void)name;
    stageSum += ms;
  }
  const double avgGpu = lingProf_.decodeGpuMs * scale;
  const double avgHost = lingProf_.decodeHostWaitMs * scale;
  const double avgStageSum = stageSum * scale;
  std::fprintf(stderr,
               "ling_profile: event=decode_avg first_token=1 last_token=%u count=%u "
               "submits=%u avg_gpu_ms=%.3f avg_host_wait_ms=%.3f max_submit_ms=%.3f "
               "max_host_wait_ms=%.3f stage_sum_ms=%.3f residual_ms=%.3f stages=%s\n",
               lingProf_.decodeSamples, lingProf_.decodeSamples, lingProf_.decodeSubmits,
               avgGpu, avgHost, lingProf_.decodeMaxGpuMs, lingProf_.decodeMaxHostWaitMs,
               avgStageSum, avgGpu - avgStageSum,
               ling_stage_string(lingProf_.decodeStages, scale).c_str());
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

void Model::ling_linear_exl3(const std::string &wname, uint64_t inAddr, uint32_t T,
                             uint64_t outAddr, uint32_t outStride, uint32_t outColOff,
                             bool swiglu) {
  const auto &w = ck_.weight(wname);
  const uint32_t K = uint32_t(w.k), N = uint32_t(w.n);
  const bool r1 = (T == 1u);
  // exl3_a stride is 4608 B, enough for K <= 2048 (16 + 2K <= 4112).
  const bool wide = K > 2048u;
  const uint64_t aRec = scratch_.address + off_[wide ? "exl3_a_dense" : "exl3_a"];
  const uint32_t aStride = wide ? 9472u : 4608u;

  std::string qp;
  if (wide) qp = swiglu ? "exl3_quant_swiglu_4608" : "exl3_quant_4608";
  else if (swiglu) qp = "exl3_quant_swiglu_512";
  else qp = "exl3_quant_" + std::to_string(K);
  qp += r1 ? "_r1" : "_r0";

  LingExl3QuantPush q{inAddr, addr(w.suh), 0, 0, aRec, K,
                      swiglu ? 2u * K : (r1 ? 0u : K), aStride, 0};
  gpu_.dispatch(pipe_.at(qp), q, T);
  gpu_.barrier();

  if (r1) {
    LingExl3GemvPush g{addr(w.core), aRec, addr(w.svh), outAddr, 0, K, N, 0, aStride,
                       outStride, outColOff};
    gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(w.exl3Bits)), g, N / 128u, 1u);
  } else {
    LingExl3GemmPush g{addr(w.core), aRec, addr(w.svh), outAddr, denseCnt_.address,
                       denseCnt_.address + 4u, 0, K, N, 0, aStride, outStride, outColOff};
    gpu_.dispatch(pipe_.at("exl3_gemm_" + std::to_string(w.exl3Bits)), g, N / 128u,
                  (T + 63u) / 64u, 1u);
  }
  gpu_.barrier();
}

void Model::ling_dense(const std::string &wname, uint64_t inAddr, uint32_t T,
                       uint64_t outAddr, uint32_t outStride, uint32_t outColOff,
                       bool swiglu) {
  const auto &w = ck_.weight(wname);
  if (w.codec == sq::Codec::EXL3)
    ling_linear_exl3(wname, inAddr, T, outAddr, outStride, outColOff, swiglu);
  else
    ling_linear_i8(wname, inAddr, T, outAddr, swiglu);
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
  ling_stamp("norm");

  // 2. KDA or MLA
  if (!c.fullAttention[L]) {
    const uint32_t C = 3u * c.heads * c.headDim; // 6144
    const uint64_t kdaLayerBytes = uint64_t(c.heads) * 128u * 128u * 4u + 3ull * C * 4u;
    const uint64_t sAddr = state_.address + uint64_t(kdaIdx) * kdaLayerBytes;
    const uint64_t ringAddr = sAddr + uint64_t(c.heads) * 128u * 128u * 4u;

    ling_dense(p + "kda.qkv", R("xn"), T, R("qkv"), C);
    ling_stamp("kda.qkv");
    ling_dense(p + "kda.f", R("xn"), T, R("kda_f"), c.heads * c.headDim);
    ling_stamp("kda.f");
    ling_dense(p + "kda.g", R("xn"), T, R("kda_g"), c.heads * c.headDim);
    ling_stamp("kda.g");
    ling_linear_bf16(p + "kda.b", R("xn"), T, R("kda_b"));
    ling_stamp("kda.b");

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
    ling_stamp("kda.conv");

    LingKdaRecPush rp{R("conv"), R("kda_f"), R("kda_b"), addr(p + "kda.a_log"),
                      addr(p + "kda.dt_bias"), sAddr, sAddr, R("attn_o"),
                      addr(p + "kda.o_norm"), R("kda_g"),
                      c.heads, T, C, c.heads * c.headDim, c.heads, c.heads * c.headDim,
                      c.eps, c.kdaLowerBound};
    gpu_.dispatch(pipe_.at("ling_kda_rec"), rp, c.heads);
    gpu_.barrier();
    ling_stamp("kda.rec");

    ling_dense(p + "kda.o", R("attn_o"), T, R("tmp"), H);
    ling_stamp("kda.o");
  } else {
    const uint64_t kvSlice = kv_.address + uint64_t(mlaIdx) * opt_.capacity * kvElemBytes_;
    ling_dense(p + "mla.q_a", R("xn"), T, R("qa"), c.qLoraRank);
    ling_stamp("mla.q_a");
    NormPush qn{R("qa"), addr(p + "mla.q_a_norm"), R("qan"), 0, c.qLoraRank, 0u, c.eps};
    gpu_.dispatch(pipe_.at("rmsnorm"), qn, T);
    gpu_.barrier();
    ling_stamp("mla.q_a_norm");

    ling_dense(p + "mla.q_b", R("qan"), T, R("qb"), c.heads * (c.qkNopeHeadDim + c.qkRopeHeadDim));
    ling_stamp("mla.q_b");
    ling_dense(p + "mla.kv_a", R("xn"), T, R("kva"), 640u);
    ling_stamp("mla.kv_a");
    if (c.mlaHeadGate) {
      ling_linear_bf16(p + "mla.g_proj", R("xn"), T, R("mgate"));
      ling_stamp("mla.g_proj");
    }

    LingMlaPrepPush pp{R("qb"), R("kva"), addr(p + "mla.kv_a_norm"), kvSlice,
                       c.heads, c.qkNopeHeadDim, c.qkRopeHeadDim, c.kvLoraRank,
                       640u, pos0, c.eps, c.ropeTheta};
    gpu_.dispatch(pipe_.at("ling_mla_prep"), pp, T, c.heads + 1u);
    gpu_.barrier();
    ling_stamp("mla.prep");

    LingMlaProjPush absP{R("qb"), addr(p + "mla.w_uk_t"), 0, R("qabs"),
                         c.heads, c.qkNopeHeadDim, c.qkRopeHeadDim, c.kvLoraRank, c.vHeadDim, 0u};
    gpu_.dispatch(pipe_.at("ling_mla_abs_q"), absP, c.heads * ((c.kvLoraRank >> 5u) + 1u), T);
    gpu_.barrier();
    ling_stamp("mla.abs_q");

    const float smScale = 1.0f / std::sqrt(float(c.qkNopeHeadDim + c.qkRopeHeadDim));
    const bool useLegacyMla = lingMlaLegacy_ || c.heads != 16u ||
                              c.kvLoraRank != 512u || c.qkRopeHeadDim != 64u;
    if (useLegacyMla) {
      LingMlaAttnPush ap{R("qabs"), kvSlice, R("olat"), c.heads, c.kvLoraRank,
                         c.qkRopeHeadDim, pos0, smScale};
      gpu_.dispatch(pipe_.at("ling_mla_attn"), ap, c.heads, T);
    } else if (T == 1u) {
      const uint32_t nPos = pos0 + 1u;
      const uint32_t splits = (nPos <= 128u) ? 1u :
          std::min<uint32_t>(64u, std::max<uint32_t>(16u, (nPos + 127u) / 128u));
      LingMlaDecPush dp{R("qabs"), kvSlice, R("mla_part"), c.heads, c.kvLoraRank,
                        c.qkRopeHeadDim, pos0, splits, smScale};
      gpu_.dispatch(pipe_.at("ling_mla_attn_dec"), dp, splits, 1u, 1u);
      gpu_.barrier();
      LingMlaMergePush mp{R("mla_part"), R("olat"), c.heads, c.kvLoraRank, splits};
      gpu_.dispatch(pipe_.at("ling_mla_merge"), mp, c.heads, 1u, 1u);
    } else {
      LingMlaPfPush pfPush{R("qabs"), kvSlice, R("olat"), c.heads, c.kvLoraRank,
                            c.qkRopeHeadDim, pos0, T, smScale};
      gpu_.dispatch(pipe_.at("ling_mla_attn_pf"), pfPush, (T + 1u) / 2u, 1u, 1u);
    }
    gpu_.barrier();
    ling_stamp("mla.attn");

    LingMlaProjPush vP{R("olat"), addr(p + "mla.w_uv"), c.mlaHeadGate ? R("mgate") : 0, R("attn_o"),
                       c.heads, c.qkNopeHeadDim, c.qkRopeHeadDim, c.kvLoraRank, c.vHeadDim, c.heads};
    gpu_.dispatch(pipe_.at("ling_mla_proj_v"), vP, c.heads * (c.vHeadDim >> 5u), T);
    gpu_.barrier();
    ling_stamp("mla.proj_v");

    ling_dense(p + "mla.dense", R("attn_o"), T, R("tmp"), H);
    ling_stamp("mla.dense");
  }

  // 3. Residual add + post-attention RMSNorm (offset = 0)
  CombineNormPush cn{R("x"), R("tmp"), addr(p + "post_attn_norm"), R("xn"), H, 0u, c.eps};
  gpu_.dispatch(pipe_.at("combine_norm"), cn, T);
  gpu_.barrier();
  ling_stamp("comb_norm");

  // 4. MLP: Dense (L < firstKDenseReplace) or MoE (L >= firstKDenseReplace)
  if (L < c.firstKDenseReplace) {
    if (ck_.has_weight(p + "mlp.up")) {
      ling_dense(p + "mlp.gate", R("xn"), T, R("dense_gu"), 2u * c.denseFf, 0u);
      ling_dense(p + "mlp.up", R("xn"), T, R("dense_gu"), 2u * c.denseFf, c.denseFf);
    } else {
      ling_dense(p + "mlp.gate_up", R("xn"), T, R("dense_gu"));
    }
    ling_stamp("mlp.gate_up");
    ling_dense(p + "mlp.down", R("dense_gu"), T, R("tmp"), H, 0u, true);
    ling_stamp("mlp.down");
    CombinePush addOnly{R("x"), R("tmp"), 0, T * H, 0u};
    gpu_.dispatch(pipe_.at("combine"), addOnly, (T * H + 255u) / 256u);
    gpu_.barrier();
    ling_stamp("mlp.comb");
  } else {
    // Router + group-limited sigmoid top-K
    ling_linear_bf16(p + "moe.router", R("xn"), T, R("rlog"));
    ling_stamp("moe.router");
    LingTopkPush tk{R("rlog"), addr(p + "moe.expert_bias"), R("sel"), R("wts"),
                    c.experts, c.topK, c.nGroup, c.topkGroup, c.routeScale};
    gpu_.dispatch(pipe_.at("ling_topk"), tk, T);
    gpu_.barrier();
    ling_stamp("moe.topk");

    // Shared expert (for T == 1, place directly in yd[topK] so combine.comp adds routed + shared in one pass)
    if (c.numSharedExperts > 0u) {
      if (ck_.has_weight(p + "moe.shared.up")) {
        ling_dense(p + "moe.shared.gate", R("xn"), T, R("sh_gu"), 2u * c.sharedFf, 0u);
        ling_dense(p + "moe.shared.up", R("xn"), T, R("sh_gu"), 2u * c.sharedFf, c.sharedFf);
      } else {
        ling_dense(p + "moe.shared.gate", R("xn"), T, R("sh_gu"));
      }
      const uint64_t shDst = (T == 1u) ? (R("yd") + uint64_t(c.topK) * H * 4u) : R("ys");
      ling_dense(p + "moe.shared.down", R("sh_gu"), T, shDst, H, 0u, true);
    }
    ling_stamp("moe.shared");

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
      ling_stamp("moe.exl3_q_g");
      LingExl3GemvPush gg{addr(wg.core), R("exl3_a"), addr(wg.svh), R("gu"), R("sel"),
                          H, F, guStrideB, 4608u, 2u * F, 0u};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(wg.exl3Bits)), gg, F / 128u, c.topK);
      gpu_.barrier();
      ling_stamp("moe.exl3_gate");

      LingExl3QuantPush qu{R("xn"), addr(wu.suh), R("sel"), 0, R("exl3_a"), H, 0, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r1"), qu, c.topK);
      gpu_.barrier();
      ling_stamp("moe.exl3_q_u");
      LingExl3GemvPush guP{addr(wu.core), R("exl3_a"), addr(wu.svh), R("gu"), R("sel"),
                           H, F, guStrideB, 4608u, 2u * F, F};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(wu.exl3Bits)), guP, F / 128u, c.topK);
      gpu_.barrier();
      ling_stamp("moe.exl3_up");

      LingExl3QuantPush qd{R("gu"), addr(wd.suh), R("sel"), 0, R("exl3_a"), F, 2u * F, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_swiglu_512_r1"), qd, c.topK);
      gpu_.barrier();
      ling_stamp("moe.exl3_q_d");
      LingExl3GemvPush gd{addr(wd.core), R("exl3_a"), addr(wd.svh), R("yd"), R("sel"),
                          F, H, dnStrideB, 4608u, H, 0u};
      gpu_.dispatch(pipe_.at("exl3_gemv_" + std::to_string(wd.exl3Bits)), gd, H / 128u, c.topK);
      gpu_.barrier();
      ling_stamp("moe.exl3_down");

      // combine.comp sums k = 0..topK (routed slots 0..topK-1 + shared slot topK with wts[topK]=1.0)
      CombinePush cb{R("x"), R("yd"), R("wts"), H, c.topK};
      gpu_.dispatch(pipe_.at("combine"), cb, (H + 255u) / 256u);
      gpu_.barrier();
      ling_stamp("moe.combine");
    } else {
      // Prefill: bucket tokens by expert via group.comp + exl3_gemm_rdna2 indirect dispatch
      const uint32_t M = T * c.topK;
      GroupPush gp{R("sel"), R("cnt"), R("off"), R("tok"), R("exp"), R("pos"), R("ind"), R("tiles"),
                   T, c.topK, c.experts, F / 128u, H / 128u, 64u};
      gpu_.dispatch(pipe_.at("group"), gp, 1u);
      gpu_.barrier();
      if (lingProf_.hist) {
        const uint32_t slot = lingProf_.histLayer++;
        if (slot >= lingProf_.histLayers)
          throw sq::Error("Ling histogram layer overflow");
        gpu_.copy(scratch_, off_["cnt"], lingProf_.histBuf,
                  uint64_t(slot) * c.experts * 4u, uint64_t(c.experts) * 4u);
        gpu_.host_barrier();
      }
      ling_stamp("moe.group");

      LingExl3QuantPush qg{R("xn"), addr(wg.suh), R("exp"), R("tok"), R("exl3_a"), H, H, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r0"), qg, M);
      gpu_.barrier();
      ling_stamp("moe.exl3_q_g");
      LingExl3GemmPush gg{addr(wg.core), R("exl3_a"), addr(wg.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                          H, F, guStrideB, 4608u, 2u * F, 0u};
      gpu_.dispatch_indirect(pipe_.at("exl3_gemm_" + std::to_string(wg.exl3Bits)), gg, scratch_, off_["ind"]);
      gpu_.barrier();
      ling_stamp("moe.exl3_gate");

      LingExl3QuantPush qu{R("xn"), addr(wu.suh), R("exp"), R("tok"), R("exl3_a"), H, H, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_H_r0"), qu, M);
      gpu_.barrier();
      ling_stamp("moe.exl3_q_u");
      LingExl3GemmPush guP{addr(wu.core), R("exl3_a"), addr(wu.svh), R("gu"), R("cnt"), R("off"), R("tiles"),
                           H, F, guStrideB, 4608u, 2u * F, F};
      gpu_.dispatch_indirect(pipe_.at("exl3_gemm_" + std::to_string(wu.exl3Bits)), guP, scratch_, off_["ind"]);
      gpu_.barrier();
      ling_stamp("moe.exl3_up");

      LingExl3QuantPush qd{R("gu"), addr(wd.suh), R("exp"), 0, R("exl3_a"), F, 2u * F, 4608u, 0};
      gpu_.dispatch(pipe_.at("exl3_quant_swiglu_512_r0"), qd, M);
      gpu_.barrier();
      ling_stamp("moe.exl3_q_d");
      LingExl3GemmPush gd{addr(wd.core), R("exl3_a"), addr(wd.svh), R("yd"), R("cnt"), R("off"), R("tiles"),
                          F, H, dnStrideB, 4608u, H, 0u};
      gpu_.dispatch_indirect(pipe_.at("exl3_gemm_" + std::to_string(wd.exl3Bits)), gd, scratch_, off_["ind"] + 12u);
      gpu_.barrier();
      ling_stamp("moe.exl3_down");

      CombineMoePush cm{R("x"), R("yd"), R("ys"), R("wts"), R("pos"), H, c.topK};
      gpu_.dispatch(pipe_.at("combine_moe"), cm, (H + 255u) / 256u, T);
      gpu_.barrier();
      ling_stamp("moe.combine");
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
  ling_stamp("head.lm_head");
}

std::vector<float> Model::ling_step(uint32_t token, int stopAfter) {
  const auto &c = ck_.config();
  if (pos_ >= opt_.capacity) throw sq::Error("context capacity exhausted");
  const uint32_t H = c.hidden;
  const uint32_t tokenIndex = lingProf_.decodeToken + 1u;
  const uint32_t callPos = pos_;
  ling_begin_call();

  float *embDst = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
  embed_token(token, embDst);

  gpu_.begin();
  ling_begin_submit();
  gpu_.copy(io_, ioEmbedOff_, scratch_, off_["x"], uint64_t(H) * 4u);
  gpu_.barrier();
  ling_stamp("embed_copy");

  uint32_t kdaIdx = 0, mlaIdx = 0;
  for (uint32_t L = 0; L < c.layers; ++L) {
    ling_layer(L, 1u, pos_, kdaIdx, mlaIdx);
    if (c.fullAttention[L]) mlaIdx++; else kdaIdx++;
    if (stopAfter >= 0 && int(L) == stopAfter) break;
  }

  if (stopAfter >= 0) {
    gpu_.copy(scratch_, off_["x"], io_, 0, uint64_t(H) * 4u);
    ling_stamp("comb");
    ling_submit_wait(callPos, 1u, mlaIdx, "hidden", 0, tokenIndex);
    ling_emit_call("hidden", callPos, 1u, 0, tokenIndex);
    pos_++;
    std::vector<float> out(H);
    std::memcpy(out.data(), io_.map, uint64_t(H) * 4u);
    return out;
  }

  ling_store_draft_context(1u, pos_);
  ling_head(scratch_.address + off_["x"]);
  ling_submit_wait(callPos, 1u, mlaIdx, "decode", 0, tokenIndex);
  ++pos_;
  if (lingProf_.enabled) {
    if (tokenIndex == 1u || (tokenIndex <= 255u && tokenIndex % 64u == 0u) ||
        tokenIndex == 255u) {
      ling_emit_call("decode", callPos, 1u, 0, tokenIndex);
    }
    ling_accumulate_decode();
  }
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
  ling_reset_decode();

  uint32_t chunk = 0;
  for (uint32_t done = 0; done < total; ++chunk) {
    // Keep per-submit GPU duration well below the 2 s AMDGPU TDR watchdog as MLA KV grows.
    // strict = original chart; mid = keep the full chunk until pos 4096; flat = full chunk always.
    uint32_t maxT = opt_.chunk;
    if (lingPosSchedule_ != 2u) {
      if (pos_ >= 65536u) maxT = std::min<uint32_t>(maxT, 32u);
      else if (pos_ >= 16384u) maxT = std::min<uint32_t>(maxT, 64u);
      else if (pos_ >= 4096u) maxT = std::min<uint32_t>(maxT, 128u);
      else if (pos_ >= 1536u && lingPosSchedule_ == 0u) maxT = std::min<uint32_t>(maxT, 256u);
    }
    const uint32_t T = std::min<uint32_t>(maxT, total - done);
    const uint32_t chunkStart = pos_;
    if (uint32_t *dc = static_cast<uint32_t *>(denseCnt_.map)) dc[0] = T;
    ling_begin_call();
    float *embDst = reinterpret_cast<float *>(static_cast<uint8_t *>(io_.map) + ioEmbedOff_);
    for (uint32_t t = 0; t < T; ++t)
      embed_token(ids[done + t], embDst + size_t(t) * H);

    gpu_.begin();
    ling_begin_submit();
    gpu_.copy(io_, ioEmbedOff_, scratch_, off_["x"], uint64_t(T) * H * 4u);
    gpu_.barrier();
    ling_stamp("embed_copy");

    uint32_t kdaIdx = 0, mlaIdx = 0;
    for (uint32_t L = 0; L < c.layers; ++L) {
      ling_layer(L, T, pos_, kdaIdx, mlaIdx);
      if (c.fullAttention[L]) {
        mlaIdx++;
        if (L + 1u < c.layers) {
          ling_submit_wait(chunkStart, T, mlaIdx, "prefill_chunk", chunk, 0);
          gpu_.begin();
          ling_begin_submit();
        }
      } else {
        kdaIdx++;
      }
    }
    ling_store_draft_context(T, pos_);
    if (done + T == total) {
      ling_head(scratch_.address + off_["x"] + uint64_t(T - 1u) * H * 4u);
    }
    ling_submit_wait(chunkStart, T, mlaIdx, "prefill_chunk", chunk, 0);
    ling_emit_call("prefill_chunk", chunkStart, T, chunk, 0);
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
