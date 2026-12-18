// Inkling-2-Mini (inkling2_loop_text) EXL3 loader and mul1 codebook validator.
// Included inside namespace sq from src/exl3_loader.cpp (D10: zero Makefile edits).
#pragma once

namespace detail {

inline void validate_exl3_codebook_mul1(const json &cfg, const std::filesystem::path &dir,
                                        const StStore &st) {
  auto check_cb = [](const std::string &cb, const char *src) {
    if (!cb.empty() && cb != "mul1")
      throw Error(std::string("EXL3 unsupported codebook '") + cb + "' in " + src +
                  " (only 'mul1' is supported; 'mcg' is not supported)");
  };
  if (cfg.contains("quantization_config") && cfg["quantization_config"].is_object()) {
    const auto &qc = cfg["quantization_config"];
    if (qc.contains("codebook") && qc["codebook"].is_string())
      check_cb(qc["codebook"].get<std::string>(), "config.json");
  }
  const auto qcPath = dir / "quantization_config.json";
  if (std::filesystem::exists(qcPath)) {
    std::ifstream qf(qcPath);
    std::string head(64, '\0');
    qf.read(head.data(), 64);
    head.resize(std::size_t(qf.gcount()));
    // Skip Git-LFS pointer stubs ("version https://git-lfs.github.com/spec/v1")
    if (!head.empty() && head.find('{') != std::string::npos) {
      qf.clear();
      qf.seekg(0);
      try {
        json qj = json::parse(qf);
        if (qj.is_object() && qj.contains("codebook") && qj["codebook"].is_string())
          check_cb(qj["codebook"].get<std::string>(), "quantization_config.json");
      } catch (const json::exception &) {
        // Non-JSON or truncated auxiliary file; rely on tensor-level check below.
      }
    }
  }
  // Tensor-level guard: reject any mcg/mcg_multiplier tensors even if config omitted codebook.
  for (const auto &[name, _] : st.tensors) {
    if ((name.size() >= 4 && name.compare(name.size() - 4, 4, ".mcg") == 0) ||
        (name.size() >= 15 && name.compare(name.size() - 15, 15, ".mcg_multiplier") == 0)) {
      throw Error("EXL3 unsupported mcg codebook tensor '" + name + "' (only 'mul1' is supported)");
    }
  }
}

inline void open_exl3_shards(const std::filesystem::path &dir,
                             const std::set<std::string> &shardFiles,
                             std::vector<std::tuple<int, const uint8_t *, std::size_t>> &mapped,
                             std::size_t &totalSize, StStore &st) {
  totalSize = 0;
  for (const auto &fn : shardFiles) {
    auto p = dir / fn;
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw Error("EXL3 cannot open shard " + p.string());
    struct stat sb {};
    fstat(fd, &sb);
    std::size_t sz = std::size_t(sb.st_size);
    void *m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw Error("EXL3 mmap failed for " + p.string());
    }
    const uint8_t *base = static_cast<const uint8_t *>(m);
    mapped.emplace_back(fd, base, sz);
    totalSize += sz;

    uint64_t hdrLen = 0;
    std::memcpy(&hdrLen, base, 8);
    json hdr = json::parse(base + 8, base + 8 + hdrLen);
    const uint8_t *dataBase = base + 8 + hdrLen;
    for (auto &[name, info] : hdr.items()) {
      if (name == "__metadata__") continue;
      uint64_t o0 = info["data_offsets"][0], o1 = info["data_offsets"][1];
      StTensor t;
      t.data = dataBase + o0;
      t.size = std::size_t(o1 - o0);
      t.dtype = info["dtype"].get<std::string>();
      for (auto &d : info["shape"]) t.shape.push_back(d.get<uint64_t>());
      st.tensors[name] = std::move(t);
    }
  }
}

} // namespace detail

void Checkpoint::load_exl3_inkling(const std::filesystem::path &dir,
                                          const void *cfgJson,
                                          const void *tcJson,
                                          const void *idxJson,
                                          int64_t tStartNs) {
  const auto &cfg = *static_cast<const nlohmann::json *>(cfgJson);
  const auto &tc = *static_cast<const nlohmann::json *>(tcJson);
  const auto &idx = *static_cast<const nlohmann::json *>(idxJson);
  auto tStart = std::chrono::steady_clock::time_point(std::chrono::nanoseconds(tStartNs));
  Config &k = config_;
  k.modelType = "inkling2_loop_text";
  k.hidden = tc["hidden_size"];
  k.layers = tc["num_hidden_layers"];
  k.heads = tc["num_attention_heads"];
  k.kvHeads = tc["num_key_value_heads"];
  k.headDim = tc["head_dim"];
  k.dRel = tc["d_rel"];
  k.relExtent = tc["rel_extent"];
  k.swaWindow = tc["sliding_window_size"];
  k.convKernel = tc["sconv_kernel_size"];
  k.eps = tc["rms_norm_eps"].get<float>();
  k.qkClip = tc["qk_l2_clip_threshold"].get<float>();
  k.relClip = tc["rel_l2_clip_threshold"].get<float>();
  k.logScaleFloor = tc["log_scaling_n_floor"];
  k.logScaleAlpha = tc["log_scaling_alpha"].get<float>();
  k.attnResBlock = tc["n_layers_per_attn_res_block"];
  k.experts = tc.contains("n_routed_experts") ? tc["n_routed_experts"].get<uint32_t>()
                                              : tc["num_experts"].get<uint32_t>();
  k.topK = tc["num_experts_per_tok"];
  k.expertFf = tc.contains("intermediate_size") ? tc["intermediate_size"].get<uint32_t>()
                                                : tc["moe_intermediate_size"].get<uint32_t>();
  k.sharedFf = 0;
  k.situBeta = tc["mlp_gate_softcap"].get<float>();
  k.situLinearBeta = tc["mlp_up_softcap"].get<float>();
  k.routeScale = tc["route_scale"].get<float>();
  k.logitSoftcap = tc.value("final_logit_softcapping", 30.0f);
  k.vocab = tc["vocab_size"];
  k.unpaddedVocab = tc.value("unpadded_vocab_size", k.vocab);

  k.isSwa.assign(k.layers, false);
  if (tc.contains("local_layer_ids") && tc["local_layer_ids"].is_array()) {
    for (const auto &lid : tc["local_layer_ids"]) {
      uint32_t id = lid.get<uint32_t>();
      if (id < k.layers) k.isSwa[id] = true;
    }
  } else if (tc.contains("sliding_window_pattern") && tc["sliding_window_pattern"].is_array()) {
    for (uint32_t i = 0; i < k.layers && i < tc["sliding_window_pattern"].size(); ++i)
      k.isSwa[i] = tc["sliding_window_pattern"][i].get<bool>();
  }

  if (tc.contains("loop_config") && tc["loop_config"].is_object()) {
    const auto &lc = tc["loop_config"];
    k.loopStart = lc.value("core_start", 0u);
    k.loopEnd = lc.value("core_end", 0u);
    k.loopPasses = lc.value("num_passes", 1u);
    k.loopGateRank = lc.value("gate_rank", 64u);
    if (lc.value("is_varloop", false))
      throw Error("EXL3 inkling2_loop_text: variable-pass loop (is_varloop=true) is unsupported");
  }

  // Open only model shards referenced by model.llm.* (explicitly ignores model.visual.*,
  // MTP/DSpark layers.*/markov_head.*, and cal_trace.safetensors per D6).
  std::set<std::string> shardFiles;
  for (const auto &[tname, fname] : idx["weight_map"].items()) {
    if (tname.rfind("model.llm.", 0) != 0) continue;
    std::string fn = fname.get<std::string>();
    if (fn == "cal_trace.safetensors") continue;
    shardFiles.insert(fn);
  }
  if (shardFiles.empty())
    throw Error("EXL3 inkling2_loop_text: no model.llm.* tensors found in model.safetensors.index.json");

  StStore st;
  std::vector<std::tuple<int, const uint8_t *, std::size_t>> mapped;
  detail::open_exl3_shards(dir, shardFiles, mapped, size_, st);
  for (auto &[fd, base, sz] : mapped) shards_.push_back({fd, base, sz});

  // Enforce codebook == "mul1" (reject mcg / non-mul1 fast).
  detail::validate_exl3_codebook_mul1(cfg, dir, st);

  // D6: text-only first pass — MTP/DSpark and vision tensors are ignored.
  hasMtp_ = false;

  std::mutex mu;
  auto store_owned = [&](const std::string &name, std::vector<uint8_t> &&buf) {
    std::lock_guard<std::mutex> lk(mu);
    owned_.push_back(std::move(buf));
    const auto &b = owned_.back();
    direct_[name] = {b.data(), b.size()};
  };
  auto reg_i8_ink = [&](const std::string &name, const float *W, uint32_t N, uint32_t K) {
    std::vector<uint8_t> c, s;
    quantize_i8_channel(W, N, K, c, s);
    store_owned(name + ".weight", std::move(c));
    store_owned(name + ".scale_out", std::move(s));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::I8;
    w.n = N;
    w.k = K;
    w.core = name + ".weight";
    w.outputScale = name + ".scale_out";
    w.segments = {{0, N, 0}};
    weights_[name] = std::move(w);
  };
  auto reg_bf16 = [&](const std::string &name, const std::vector<float> &vals, uint32_t N, uint32_t K) {
    std::vector<uint8_t> buf(vals.size() * 2);
    auto *p = reinterpret_cast<uint16_t *>(buf.data());
    for (std::size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
    store_owned(name, std::move(buf));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::BF16;
    w.n = N;
    w.k = K;
    w.core = name;
    weights_[name] = std::move(w);
  };
  auto reg_f32 = [&](const std::string &name, const std::vector<float> &vals, uint32_t N, uint32_t K) {
    std::vector<uint8_t> buf(vals.size() * 4);
    std::memcpy(buf.data(), vals.data(), buf.size());
    store_owned(name, std::move(buf));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::F32;
    w.n = N;
    w.k = K;
    w.core = name;
    weights_[name] = std::move(w);
  };

  // 1. Token embeddings (mmap'd EXL3 ngram_codec, decoded on-the-fly per token)
  {
    const auto &et = st.at("model.llm.embed.trellis");
    const auto &es = st.at("model.llm.embed.signs");
    exl3EmbedTrellis_ = reinterpret_cast<const uint16_t *>(et.data);
    exl3EmbedRowWords_ = uint32_t(et.shape[1]);
    exl3EmbedGroups_ = uint32_t(es.shape[0]);
    exl3EmbedK_ = (exl3EmbedRowWords_ / exl3EmbedGroups_ - 1u) / 16u;
    exl3EmbedSigns_ = st.read_f32("model.llm.embed.signs");
    Weight w;
    w.name = "text.embed";
    w.codec = Codec::EXL3;
    w.n = k.vocab;
    w.k = k.hidden;
    weights_["text.embed"] = std::move(w);
  }

  // 2. Output head (native GPU EXL3 trellis, zero-copy mmap, must be 3/4/5-bit)
  {
    const auto &tr = st.at("model.llm.unembed.trellis");
    const auto &su = st.at("model.llm.unembed.suh");
    const auto &sv = st.at("model.llm.unembed.svh");
    if (tr.shape.size() != 3 || (tr.shape[2] % 16u) != 0)
      throw Error("EXL3 inkling2_loop_text: invalid model.llm.unembed.trellis shape");
    uint64_t headN = tr.shape[1] * 16u;
    if (headN < k.vocab || (headN % 128u) != 0 || sv.shape.size() != 1 || sv.shape[0] != headN)
      throw Error("EXL3 inkling2_loop_text: model.llm.unembed trellis/svh N mismatch (trellis N=" +
                  std::to_string(headN) + ", vocab=" + std::to_string(k.vocab) + ")");
    uint32_t headBits = uint32_t(tr.shape[2] / 16u);
    if (headBits < 3u || headBits > 5u)
      throw Error("EXL3 inkling2_loop_text: lm_head bits=" + std::to_string(headBits) +
                  " unsupported by exl3_gemv (must be 3, 4, or 5)");
    direct_["lm_head.trellis"] = {tr.data, tr.size};
    direct_["lm_head.suh"] = {su.data, su.size};
    direct_["lm_head.svh"] = {sv.data, sv.size};
    Weight w;
    w.name = "lm_head";
    w.codec = Codec::EXL3;
    w.n = headN;
    w.k = k.hidden;
    w.exl3Bits = headBits;
    w.core = "lm_head.trellis";
    w.suh = "lm_head.suh";
    w.svh = "lm_head.svh";
    weights_["lm_head"] = std::move(w);
  }

  // 3. Routed MoE experts (zero-copy scatter native GPU EXL3, uniform 3- or 4-bit per layer)
  for (uint32_t L = 0; L < k.layers; ++L) {
    const std::string hfP = "model.llm.layers." + std::to_string(L) + ".";
    const std::string shP = "text.layers." + std::to_string(L) + ".";
    struct Spec { const char *hfName; const char *shName; uint32_t N; uint32_t K; };
    Spec specs[] = {
        {"gate_proj", "moe.experts.0.gate", k.expertFf, k.hidden},
        {"up_proj",   "moe.experts.0.up",   k.expertFf, k.hidden},
        {"down_proj", "moe.experts.0.down", k.hidden,   k.expertFf},
    };
    for (const auto &sp : specs) {
      std::string wname = shP + sp.shName;
      std::vector<Bytes> trVec, suhVec, svhVec;
      trVec.reserve(k.experts);
      suhVec.reserve(k.experts);
      svhVec.reserve(k.experts);
      uint32_t bits = 0;
      for (uint32_t e = 0; e < k.experts; ++e) {
        std::string ep = hfP + "mlp.experts." + std::to_string(e) + "." + sp.hfName;
        const auto &tr = st.at(ep + ".trellis");
        const auto &su = st.at(ep + ".suh");
        const auto &sv = st.at(ep + ".svh");
        if (tr.shape.size() != 3 || (tr.shape[2] % 16u) != 0)
          throw Error("EXL3 inkling2_loop_text: invalid expert trellis shape on " + ep);
        uint32_t eb = uint32_t(tr.shape[2] / 16u);
        if (eb != 3u && eb != 4u)
          throw Error("EXL3 inkling2_loop_text: expert " + ep + " has bits=" + std::to_string(eb) +
                      " (exl3_gemm_rdna2 requires uniform 3- or 4-bit experts)");
        if (e == 0) bits = eb;
        else if (eb != bits)
          throw Error("EXL3 inkling2_loop_text: non-uniform expert bitrate in " + wname +
                      " (expected " + std::to_string(bits) + ", got " + std::to_string(eb) + ")");
        trVec.push_back({tr.data, tr.size});
        suhVec.push_back({su.data, su.size});
        svhVec.push_back({sv.data, sv.size});
      }
      scatter_[wname + ".trellis"] = std::move(trVec);
      scatter_[wname + ".suh"] = std::move(suhVec);
      scatter_[wname + ".svh"] = std::move(svhVec);
      Weight w;
      w.name = wname;
      w.codec = Codec::EXL3;
      w.n = uint64_t(k.experts) * sp.N;
      w.k = sp.K;
      w.exl3Bits = bits;
      w.core = wname + ".trellis";
      w.suh = wname + ".suh";
      w.svh = wname + ".svh";
      weights_[wname] = std::move(w);
    }
  }

  // Pre-read shared loop cross-pass message queries if looped core is present.
  std::vector<float> mqAll, mqKvAll;
  if (k.loopPasses > 1 && k.loopEnd > k.loopStart) {
    mqAll = st.read_f32("model.llm.middle_cycle_cross_pass_queries");
    mqKvAll = st.read_f32("model.llm.middle_cycle_cross_pass_kv_queries");
  }

  // 4. Parallel CPU-decode of 144 7-bit dense attention projections -> INT8 + small F32/BF16 weights.
  const uint32_t H = k.hidden;
  const uint32_t kvDim = k.kvHeads * k.headDim;
  std::atomic<uint32_t> nextJob{0};
  const uint32_t nJobs = k.layers + 1u;
  unsigned nTh = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  std::exception_ptr errPtr;
  std::mutex errMu;

  for (unsigned ti = 0; ti < nTh; ++ti) {
    workers.emplace_back([&]() {
      try {
        while (true) {
          uint32_t job = nextJob.fetch_add(1);
          if (job >= nJobs) break;

          if (job == k.layers) {
            reg_f32("token_embd_norm.weight", st.read_f32("model.llm.embed_norm.weight"), 1, H);
            reg_f32("output_norm.weight", st.read_f32("model.llm.norm.weight"), 1, H);
            reg_f32("output_res_query.weight", st.read_f32("model.llm.attn_res.output_query"), 1, H);
            continue;
          }

          const uint32_t L = job;
          const std::string hfP = "model.llm.layers." + std::to_string(L) + ".";
          const std::string bp = "blk." + std::to_string(L) + ".";
          const std::string tp = "text.layers." + std::to_string(L) + ".";
          const bool isSwa = k.isSwa[L];

          // A. 6 dense attention projections (7-bit EXL3 -> CPU-decoded FP32 -> INT8-channel)
          struct AttnSpec { const char *hf; const char *sh; };
          const AttnSpec attnSpecs[6] = {
              {"attn.wq_du",     "attention.q"},
              {"attn.wk_dv",     "attention.k"},
              {"attn.wv_dv",     "attention.v"},
              {"attn.gate_attn", "attention.gate"},
              {"attn.wr_du",     "attention.rel"},
              {"attn.wo_ud",     "attention.output"},
          };
          for (const auto &as : attnSpecs) {
            uint32_t outN = 0, outK = 0;
            auto W = decode_exl3_matrix(st, hfP + as.hf, outN, outK);
            reg_i8_ink(tp + as.sh, W.data(), outN, outK);
          }

          // B. Attention clips, relative bias (transposed [d_rel, extent] -> [extent, d_rel]), sinks
          reg_f32(bp + "attn_q_clip.weight", st.read_f32(hfP + "attn.q_l2_clip.scale"), k.heads, k.headDim);
          reg_f32(bp + "attn_rel_clip.weight", st.read_f32(hfP + "attn.rel_l2_clip.scale"), k.heads, k.dRel);
          {
            const uint32_t extent = isSwa ? k.swaWindow : k.relExtent;
            auto rawRb = st.read_f32(hfP + "attn.rel_logits_proj.proj"); // [dRel, extent]
            if (rawRb.size() != std::size_t(k.dRel) * extent)
              throw Error("EXL3 inkling2_loop_text: unexpected rel_logits_proj.proj size on layer " + std::to_string(L));
            std::vector<float> rbT(std::size_t(extent) * k.dRel);
            for (uint32_t dr = 0; dr < k.dRel; ++dr)
              for (uint32_t e = 0; e < extent; ++e)
                rbT[std::size_t(e) * k.dRel + dr] = rawRb[std::size_t(dr) * extent + e];
            reg_f32(bp + "attn_rel_bias.weight", rbT, extent, k.dRel);
          }
          reg_bf16(bp + "attn_sink_proj.weight", st.read_f32(hfP + "attn.attn_sink_proj.weight"), k.heads, H);

          // C. ShortConv weights (static vs dynamic) + post-convs
          if (isSwa) {
            reg_f32(bp + "attn_norm.weight", st.read_f32(hfP + "attn_norm.weight"), 1, H);
            reg_f32(bp + "attn_k_conv.weight", st.read_f32(hfP + "attn.k_sconv.weight"), kvDim, k.convKernel);
            reg_f32(bp + "attn_v_conv.weight", st.read_f32(hfP + "attn.v_sconv.weight"), kvDim, k.convKernel);
          } else {
            reg_f32(bp + "attn_q_inp_norm.weight", st.read_f32(hfP + "q_input_norm.weight"), 1, H);
            reg_f32(bp + "attn_k_inp_norm.weight", st.read_f32(hfP + "k_input_norm.weight"), 1, H);
            reg_f32(bp + "attn_v_inp_norm.weight", st.read_f32(hfP + "v_input_norm.weight"), 1, H);
            // Dynamic static_w is [convKernel, kvDim] indexed by backward lag (0=cur, K-1=oldest).
            // inkling_sconv.comp expects [kvDim, convKernel] in conv1d order (0=oldest, K-1=cur).
            auto flip_transpose = [&](const std::string &tname) {
              auto raw = st.read_f32(tname);
              std::vector<float> out(std::size_t(kvDim) * k.convKernel);
              for (uint32_t lag = 0; lag < k.convKernel; ++lag)
                for (uint32_t c = 0; c < kvDim; ++c)
                  out[std::size_t(c) * k.convKernel + (k.convKernel - 1u - lag)] =
                      raw[std::size_t(lag) * kvDim + c];
              return out;
            };
            reg_f32(bp + "attn_k_conv.weight", flip_transpose(hfP + "attn.k_sconv.static_w"), kvDim, k.convKernel);
            reg_f32(bp + "attn_v_conv.weight", flip_transpose(hfP + "attn.v_sconv.static_w"), kvDim, k.convKernel);
            reg_bf16(bp + "attn_k_conv_proj.weight", st.read_f32(hfP + "attn.k_sconv.weight_proj"),
                     k.kvHeads * k.convKernel, H);
            reg_bf16(bp + "attn_v_conv_proj.weight", st.read_f32(hfP + "attn.v_sconv.weight_proj"),
                     k.kvHeads * k.convKernel, H);
          }
          reg_f32(bp + "attn_post_conv.weight", st.read_f32(hfP + "attn_sconv.weight"), H, k.convKernel);
          reg_f32(bp + "ffn_post_conv.weight", st.read_f32(hfP + "mlp_sconv.weight"), H, k.convKernel);

          // D. Norms, AttnRes queries, Router + bias
          reg_f32(bp + "ffn_norm.weight", st.read_f32(hfP + "mlp_norm.weight"), 1, H);
          if (L > 0) {
            auto arq = st.read_f32("model.llm.attn_res.attn_queries." + std::to_string(L - 1u));
            reg_f32(bp + "attn_res_query.weight", arq, isSwa ? 1u : 3u, H);
          }
          reg_f32(bp + "ffn_res_query.weight",
                  st.read_f32("model.llm.attn_res.mlp_queries." + std::to_string(L)), 1, H);
          reg_f32(bp + "ffn_gate_inp.weight", st.read_f32(hfP + "mlp.gate.weight"), k.experts, H);
          reg_f32(bp + "exp_probs_b.bias", st.read_f32(hfP + "mlp.gate.bias"), 1, k.experts);

          // E. Looped-core message queries + low-rank controllers
          if (k.loopPasses > 1 && L >= k.loopStart && L < k.loopEnd) {
            const uint32_t j = L - k.loopStart;
            std::vector<float> msgQ(4u * std::size_t(H));
            std::memcpy(&msgQ[0u * H], &mqAll[std::size_t(2u * j) * H], H * sizeof(float));
            std::memcpy(&msgQ[1u * H], &mqKvAll[std::size_t(2u * j) * H], H * sizeof(float));
            std::memcpy(&msgQ[2u * H], &mqKvAll[std::size_t(2u * j + 1u) * H], H * sizeof(float));
            std::memcpy(&msgQ[3u * H], &mqAll[std::size_t(2u * j + 1u) * H], H * sizeof(float));
            reg_f32(bp + "loop_msg_query.weight", msgQ, 4u, H);

            const std::pair<const char *, const char *> ctrlMap[4] = {
                {"attn", "q"}, {"k", "k"}, {"v", "v"}, {"mlp", "ffn"},
            };
            for (const auto &[hfC, shC] : ctrlMap) {
              std::string cp = hfP + "controllers." + hfC + ".";
              std::string sp = bp + "loop_" + shC + "_ctrl_";
              reg_bf16(sp + "down.weight", st.read_f32(cp + "down_weight"), k.loopGateRank, 2u * H);
              reg_bf16(sp + "gain.weight", st.read_f32(cp + "gain_weight"), H, k.loopGateRank);
              reg_bf16(sp + "forget.weight", st.read_f32(cp + "forget_weight"), H, k.loopGateRank);
            }
          }
        }
      } catch (...) {
        std::lock_guard<std::mutex> lk(errMu);
        if (!errPtr) errPtr = std::current_exception();
      }
    });
  }
  for (auto &th : workers) th.join();
  if (errPtr) std::rethrow_exception(errPtr);

  double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  std::fprintf(stderr, "exl3: loaded inkling2_loop_text %s (%u phys layers, experts=%ubpw, head=%ubpw) in %.2f s\n",
               dir.filename().c_str(), k.layers,
               weights_.at("text.layers.0.moe.experts.0.gate").exl3Bits,
               weights_.at("lm_head").exl3Bits, sec);
}
