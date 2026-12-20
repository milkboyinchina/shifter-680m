// Direct EXL3 (mul1) loader for inclusionAI/Ling-3.0-tiny (model_type == "bailing_hybrid").
// Included from src/exl3_loader.cpp inside namespace sq (zero Makefile edits; D10-invariant).
//
// Validation contract:
//   - Requires explicit codebook == "mul1" (rejects "mcg" or non-"mul1" fast).
//   - Requires uniform integer 3- or 4-bit routed experts per MoE layer (exl3_gemm_rdna2).
//   - Requires integer 3-, 4-, or 5-bit lm_head (exl3_gemv).
//   - Supports both EXL3-quantized (.trellis/.suh/.svh) and unquantized (.weight) dense/embed tensors.
#pragma once

namespace sq {

void Checkpoint::load_exl3_ling_dir(const std::filesystem::path &dir) {
  auto tStart = std::chrono::steady_clock::now();
  isExl3_ = true;

  const auto cfgPath = dir / "config.json";
  const auto idxPath = dir / "model.safetensors.index.json";
  const auto singlePath = dir / "model.safetensors";
  if (!std::filesystem::exists(cfgPath))
    throw Error("EXL3 Ling directory missing config.json: " + dir.string());
  const bool hasIdx = std::filesystem::exists(idxPath);
  const bool hasSingle = std::filesystem::exists(singlePath);
  if (!hasIdx && !hasSingle)
    throw Error("EXL3 Ling directory missing model.safetensors.index.json and model.safetensors: " + dir.string());

  json cfg = json::parse(std::ifstream(cfgPath));
  const json &tc = cfg.contains("text_config") ? cfg["text_config"] : cfg;
  Config &c = config_;
  c.modelType = tc.value("model_type", "");
  if (c.modelType != "bailing_hybrid")
    throw Error("EXL3 Ling loader expected model_type == bailing_hybrid (got " + c.modelType + ")");

  // Explicit codebook == "mul1" validation from config.json / quantization_config.json
  bool jsonMul1Confirmed = false;
  auto check_qcfg = [&](const json &qcfg, const std::string &src) {
    if (!qcfg.is_object()) return;
    if (qcfg.contains("codebook") && qcfg["codebook"].is_string()) {
      std::string cb = qcfg["codebook"].get<std::string>();
      if (cb != "mul1")
        throw Error("EXL3 Ling loader requires codebook == 'mul1' (" + src + " has '" + cb + "')");
      jsonMul1Confirmed = true;
    }
  };
  if (cfg.contains("quantization_config")) check_qcfg(cfg["quantization_config"], "config.json");
  if (tc.contains("quantization_config")) check_qcfg(tc["quantization_config"], "config.json[text_config]");
  const auto qcfgPath = dir / "quantization_config.json";
  if (std::filesystem::exists(qcfgPath))
    check_qcfg(json::parse(std::ifstream(qcfgPath)), "quantization_config.json");

  c.hidden = tc["hidden_size"];
  c.layers = tc["num_hidden_layers"];
  c.heads = tc["num_attention_heads"];
  c.kvHeads = tc.value("num_key_value_heads", c.heads);
  c.headDim = tc["head_dim"];
  c.experts = tc["num_experts"];
  c.topK = tc["num_experts_per_tok"];
  c.denseFf = tc["intermediate_size"];
  c.expertFf = tc["moe_intermediate_size"];
  c.numSharedExperts = tc.value("num_shared_experts", 1u);
  c.sharedFf = tc.value("moe_shared_expert_intermediate_size", c.expertFf) * c.numSharedExperts;
  c.firstKDenseReplace = tc.value("first_k_dense_replace", 1u);
  c.vocab = tc["vocab_size"];
  c.eps = tc.value("rms_norm_eps", 1e-6f);
  c.ropeTheta = tc.value("rope_theta", 6000000.0f);
  c.qLoraRank = tc.value("q_lora_rank", 256u);
  c.kvLoraRank = tc.value("kv_lora_rank", 512u);
  c.qkNopeHeadDim = tc.value("qk_nope_head_dim", 128u);
  c.qkRopeHeadDim = tc.value("qk_rope_head_dim", 64u);
  c.vHeadDim = tc.value("v_head_dim", 128u);
  c.rotaryDim = c.qkRopeHeadDim;
  c.ropeInterleave = tc.value("rope_interleave", true);
  c.linKeyHeads = c.heads;
  c.linValueHeads = c.heads;
  c.linKeyDim = c.headDim;
  c.linValueDim = c.headDim;
  c.convKernel = tc.value("short_conv_kernel_size", 4u);
  c.kdaSafeGate = tc.value("kda_safe_gate", true);
  c.kdaLowerBound = c.kdaSafeGate ? tc.value("kda_lower_bound", -5.0f) : 0.0f;
  c.nGroup = tc.value("n_group", 8u);
  c.topkGroup = tc.value("topk_group", 4u);
  c.routeScale = tc.value("routed_scaling_factor", 2.5f);
  std::string gateGran = tc.value("gated_attention_proj_granularity_type", "head_wise");
  if (gateGran != "head_wise" && !gateGran.empty())
    throw Error("EXL3 Ling loader only supports head_wise MLA output gate (got " + gateGran + ")");
  c.mlaHeadGate = (gateGran == "head_wise");
  if (!tc.value("no_kda_lora", true))
    throw Error("EXL3 Ling loader requires no_kda_lora == true");
  if (c.hidden % 128u != 0u || c.headDim != 128u || c.kvLoraRank != 512u || c.qkRopeHeadDim != 64u)
    throw Error("EXL3 Ling geometry unsupported by RDNA2 kernels");

  // Layer schedule: MLA on every layer_group_size-th layer and any tail past the last full group
  uint32_t grp = tc.value("layer_group_size", 4u);
  uint32_t fullEnd = (c.layers / grp) * grp;
  c.fullAttention.clear();
  for (uint32_t i = 0; i < c.layers; ++i)
    c.fullAttention.push_back(((i + 1u) % grp == 0u) || (i >= fullEnd));

  // Open & mmap all safetensors shards (indexed multi-shard or single-shard model.safetensors)
  std::set<std::string> shardFiles;
  if (hasIdx) {
    json idx = json::parse(std::ifstream(idxPath));
    for (auto &[tname, fname] : idx["weight_map"].items())
      shardFiles.insert(fname.get<std::string>());
  } else {
    shardFiles.insert("model.safetensors");
  }

  StStore st;
  size_ = 0;
  for (const auto &fn : shardFiles) {
    auto p = dir / fn;
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw Error("EXL3 Ling cannot open shard " + p.string());
    struct stat sb {};
    fstat(fd, &sb);
    std::size_t sz = std::size_t(sb.st_size);
    void *m = mmap(nullptr, sz, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
      ::close(fd);
      throw Error("EXL3 Ling mmap failed for " + p.string());
    }
    const uint8_t *base = static_cast<const uint8_t *>(m);
    shards_.push_back({fd, base, sz});
    size_ += sz;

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

  // Reject any .mcg tensor immediately; require explicit mul1 on every .trellis tensor
  for (const auto &[tname, _] : st.tensors) {
    if (tname.size() > 4 && tname.compare(tname.size() - 4, 4, ".mcg") == 0)
      throw Error("EXL3 Ling loader rejects 'mcg' codebook tensor: " + tname);
  }
  auto assert_mul1 = [&](const std::string &prefix) {
    if (st.has(prefix + ".mcg"))
      throw Error("EXL3 Ling loader rejects 'mcg' codebook on " + prefix);
    if (!jsonMul1Confirmed && !st.has(prefix + ".mul1"))
      throw Error("EXL3 Ling loader requires explicit 'mul1' codebook on " + prefix);
  };

  // Safe matrix reader supporting both EXL3 mul1 (.trellis) and unquantized (.weight)
  auto read_matrix = [&](const std::string &prefix, uint32_t &outN, uint32_t &outK) -> std::vector<float> {
    if (st.has(prefix + ".trellis")) {
      assert_mul1(prefix);
      const auto &tr = st.at(prefix + ".trellis");
      if (tr.shape.size() != 3 || (tr.shape[2] % 16u) != 0u)
        throw Error("EXL3 Ling non-integer bitrate or bad trellis rank on " + prefix);
      uint32_t N = uint32_t(tr.shape[1]) * 16u;
      uint32_t K = uint32_t(tr.shape[0]) * 16u;
      if ((N % 128u) != 0u || (K % 128u) != 0u)
        throw Error("EXL3 Ling trellis shape not multiple of 128 on " + prefix);
      return decode_exl3_matrix(st, prefix, outN, outK);
    }
    const auto &wt = st.at(prefix + ".weight");
    if (wt.shape.size() != 2) throw Error("EXL3 Ling expected 2D weight on " + prefix + ".weight");
    outN = uint32_t(wt.shape[0]);
    outK = uint32_t(wt.shape[1]);
    return st.read_f32(prefix + ".weight");
  };

  std::mutex mu;

  // Dense EXL3 registration: keep always-active 4-bit projections in native
  // mul1 form (zero-copy mmap -> GPU) instead of decode + INT8 re-quant.
  // ENGINE_LING_DENSE_I8=1 forces the legacy INT8 path for same-binary A/B.
  const bool denseI8 = [] {
    const char *v = std::getenv("ENGINE_LING_DENSE_I8");
    return v && std::strcmp(v, "1") == 0;
  }();
  const char *minNs = std::getenv("ENGINE_LING_DENSE_EXL3_MIN_N");
  const uint32_t denseMinN = minNs ? uint32_t(std::strtoul(minNs, nullptr, 10)) : 0u;
  std::atomic<uint32_t> nativeDense{0}, fallbackI8{0};
  auto exl3_ok = [&](const std::string &prefix, uint32_t expectedN = 0u) -> bool {
    if (denseI8 || !st.has(prefix + ".trellis")) return false;
    assert_mul1(prefix);
    const auto &tr = st.at(prefix + ".trellis");
    if (tr.shape.size() != 3 || (tr.shape[2] % 16u) != 0u) return false;
    const uint32_t N = uint32_t(tr.shape[1]) * 16u;
    const uint32_t K = uint32_t(tr.shape[0]) * 16u;
    const uint32_t bits = uint32_t(tr.shape[2] / 16u);
    if (bits != 3u && bits != 4u) return false;
    if ((N % 128u) != 0u || (K % 128u) != 0u) return false;
    if (expectedN != 0u && N != expectedN) return false;
    if (N < denseMinN) return false;
    return st.has(prefix + ".suh") && st.has(prefix + ".svh");
  };
  auto reg_exl3 = [&](const std::string &name, const std::string &prefix) {
    const auto &tr = st.at(prefix + ".trellis");
    const auto &su = st.at(prefix + ".suh");
    const auto &sv = st.at(prefix + ".svh");
    const uint32_t N = uint32_t(tr.shape[1]) * 16u;
    const uint32_t K = uint32_t(tr.shape[0]) * 16u;
    std::lock_guard<std::mutex> lk(mu);
    direct_[name + ".trellis"] = {tr.data, tr.size};
    direct_[name + ".suh"] = {su.data, su.size};
    direct_[name + ".svh"] = {sv.data, sv.size};
    Weight w;
    w.name = name;
    w.codec = Codec::EXL3;
    w.n = N;
    w.k = K;
    w.exl3Bits = uint32_t(tr.shape[2] / 16u);
    w.core = name + ".trellis";
    w.suh = name + ".suh";
    w.svh = name + ".svh";
    weights_[name] = std::move(w);
    nativeDense.fetch_add(1);
  };

  auto store_owned = [&](const std::string &name, std::vector<uint8_t> &&buf) {
    std::lock_guard<std::mutex> lk(mu);
    owned_.push_back(std::move(buf));
    const auto &b = owned_.back();
    direct_[name] = {b.data(), b.size()};
  };
  auto reg_i8 = [&](const std::string &name, const float *W, uint32_t N, uint32_t K) {
    std::vector<uint8_t> codes, scales;
    quantize_i8_channel(W, N, K, codes, scales);
    store_owned(name + ".weight", std::move(codes));
    store_owned(name + ".scale_out", std::move(scales));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::I8;
    w.n = N;
    w.k = K;
    w.core = name + ".weight";
    w.outputScale = name + ".scale_out";
    weights_[name] = std::move(w);
  };
  auto reg_bf16 = [&](const std::string &name, const std::vector<float> &vals, uint32_t N, uint32_t K) {
    std::vector<uint8_t> buf(vals.size() * 2);
    auto *p = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_bf16(vals[i]);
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
  auto reg_f16 = [&](const std::string &name, const std::vector<float> &vals, uint32_t N, uint32_t K) {
    std::vector<uint8_t> buf(vals.size() * 2);
    auto *p = reinterpret_cast<uint16_t *>(buf.data());
    for (size_t i = 0; i < vals.size(); ++i) p[i] = f32_to_f16(vals[i]);
    store_owned(name, std::move(buf));
    std::lock_guard<std::mutex> lk(mu);
    Weight w;
    w.name = name;
    w.codec = Codec::BF16; // 16-bit raw resource storage (FP16 consumed by ling_mla_proj_rdna2)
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

  // 1. Token embeddings: model.word_embeddings (EXL3 ngram_codec OR unquantized BF16/FP16/F32)
  {
    if (st.has("model.word_embeddings.trellis")) {
      const auto &et = st.at("model.word_embeddings.trellis");
      const auto &es = st.at("model.word_embeddings.signs");
      exl3EmbedTrellis_ = reinterpret_cast<const uint16_t *>(et.data);
      exl3EmbedRowWords_ = uint32_t(et.shape[1]);
      exl3EmbedGroups_ = uint32_t(es.shape[0]);
      exl3EmbedK_ = (exl3EmbedRowWords_ / exl3EmbedGroups_ - 1u) / 16u;
      exl3EmbedSigns_ = st.read_f32("model.word_embeddings.signs");
    } else {
      const auto &ew = st.at("model.word_embeddings.weight");
      if (ew.shape.size() != 2 || ew.shape[0] != c.vocab || ew.shape[1] != c.hidden)
        throw Error("EXL3 Ling model.word_embeddings.weight shape mismatch");
      exl3EmbedRaw_ = ew.data;
      exl3EmbedRawDtype_ = ew.dtype;
    }
    Weight w;
    w.name = "text.token_embedding";
    w.codec = Codec::EXL3;
    w.n = c.vocab;
    w.k = c.hidden;
    weights_["text.token_embedding"] = std::move(w);
  }

  // 2. Output head (native EXL3 mul1 trellis, 3/4/5-bit)
  {
    assert_mul1("lm_head");
    const auto &tr = st.at("lm_head.trellis");
    const auto &su = st.at("lm_head.suh");
    const auto &sv = st.at("lm_head.svh");
    if (tr.shape.size() != 3 || (tr.shape[2] % 16u) != 0u)
      throw Error("EXL3 Ling lm_head trellis must have integer bitrate");
    uint32_t headBits = uint32_t(tr.shape[2] / 16u);
    if (headBits < 3u || headBits > 5u)
      throw Error("EXL3 Ling lm_head bitrate must be 3, 4, or 5 (got " + std::to_string(headBits) + ")");
    uint32_t headK = uint32_t(tr.shape[0]) * 16u;
    uint32_t headN = uint32_t(tr.shape[1]) * 16u;
    if (headK != c.hidden || headN < c.vocab || (headN % 128u) != 0u)
      throw Error("EXL3 Ling lm_head trellis shape mismatch (K=" + std::to_string(headK) +
                  ", N=" + std::to_string(headN) + ", vocab=" + std::to_string(c.vocab) + ")");
    direct_["text.output_head.trellis"] = {tr.data, tr.size};
    direct_["text.output_head.suh"] = {su.data, su.size};
    direct_["text.output_head.svh"] = {sv.data, sv.size};
    Weight w;
    w.name = "text.output_head";
    w.codec = Codec::EXL3;
    w.n = headN;
    w.k = headK;
    w.exl3Bits = headBits;
    w.core = "text.output_head.trellis";
    w.suh = "text.output_head.suh";
    w.svh = "text.output_head.svh";
    weights_["text.output_head"] = std::move(w);
  }

  // 3. Final RMSNorm (plain gamma, no +1)
  reg_bf16("text.norm", st.read_f32("model.norm.weight"), 1u, c.hidden);

  // 4. Native zero-copy EXL3 MoE routed experts (layers firstKDenseReplace .. layers-1)
  uint32_t sampleExpertBits = 0;
  for (uint32_t L = c.firstKDenseReplace; L < c.layers; ++L) {
    const std::string hfP = "model.layers." + std::to_string(L) + ".";
    const std::string shP = "text.layers." + std::to_string(L) + ".";
    struct Spec { const char *hfName; const char *shName; uint32_t N; uint32_t K; };
    Spec specs[] = {
        {"gate_proj", "moe.experts.0.gate", c.expertFf, c.hidden},
        {"up_proj",   "moe.experts.0.up",   c.expertFf, c.hidden},
        {"down_proj", "moe.experts.0.down", c.hidden,   c.expertFf},
    };
    for (const auto &sp : specs) {
      std::string wname = shP + sp.shName;
      std::vector<Bytes> trVec, suhVec, svhVec;
      trVec.reserve(c.experts);
      suhVec.reserve(c.experts);
      svhVec.reserve(c.experts);
      uint32_t bits = 0;
      for (uint32_t e = 0; e < c.experts; ++e) {
        std::string ep = hfP + "mlp.experts." + std::to_string(e) + "." + sp.hfName;
        assert_mul1(ep);
        const auto &tr = st.at(ep + ".trellis");
        const auto &su = st.at(ep + ".suh");
        const auto &sv = st.at(ep + ".svh");
        if (tr.shape.size() != 3 || (tr.shape[2] % 16u) != 0u)
          throw Error("EXL3 Ling expert non-integer bitrate on " + ep);
        uint32_t eb = uint32_t(tr.shape[2] / 16u);
        if (eb != 3u && eb != 4u)
          throw Error("EXL3 Ling routed experts must be 3- or 4-bit (got " + std::to_string(eb) + " on " + ep + ")");
        if (e == 0u) bits = eb;
        else if (eb != bits)
          throw Error("EXL3 Ling non-uniform expert bitrate within layer " + std::to_string(L) + " on " + ep);
        trVec.push_back({tr.data, tr.size});
        suhVec.push_back({su.data, su.size});
        svhVec.push_back({sv.data, sv.size});
      }
      if (!sampleExpertBits) sampleExpertBits = bits;
      scatter_[wname + ".trellis"] = std::move(trVec);
      scatter_[wname + ".suh"] = std::move(suhVec);
      scatter_[wname + ".svh"] = std::move(svhVec);
      Weight w;
      w.name = wname;
      w.codec = Codec::EXL3;
      w.n = uint64_t(c.experts) * sp.N;
      w.k = sp.K;
      w.exl3Bits = bits;
      w.core = wname + ".trellis";
      w.suh = wname + ".suh";
      w.svh = wname + ".svh";
      weights_[wname] = std::move(w);
    }
  }

  // 5. Decode per-layer dense projections (KDA / MLA / dense MLP / MoE router & shared) in parallel
  const uint32_t H = c.hidden;
  std::atomic<uint32_t> nextLayer{0};
  unsigned nTh = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
  std::vector<std::thread> workers;
  std::exception_ptr errPtr;
  std::mutex errMu;

  for (unsigned ti = 0; ti < nTh; ++ti) {
    workers.emplace_back([&]() {
      try {
        while (true) {
          uint32_t L = nextLayer.fetch_add(1);
          if (L >= c.layers) break;
          const std::string hfP = "model.layers." + std::to_string(L) + ".";
          const std::string shP = "text.layers." + std::to_string(L) + ".";

          // Norms (plain gamma, no +1)
          reg_bf16(shP + "input_norm", st.read_f32(hfP + "input_layernorm.weight"), 1u, H);
          reg_bf16(shP + "post_attn_norm", st.read_f32(hfP + "post_attention_layernorm.weight"), 1u, H);

          // Attention: KDA or MLA
          if (!c.fullAttention[L]) {
            const uint32_t segC = c.heads * c.headDim;
            const uint32_t C = 3u * segC;
            uint32_t n1 = 0, k1 = 0, n2 = 0, k2 = 0, n3 = 0, k3 = 0;
            const std::string qkvP = hfP + "attention.qkv_proj";
            if (st.has(qkvP + ".trellis") || st.has(qkvP + ".weight")) {
              if (exl3_ok(qkvP)) {
                reg_exl3(shP + "kda.qkv", qkvP);
              } else {
                auto wqkv = read_matrix(qkvP, n1, k1);
                if (n1 != C || k1 != H)
                  throw Error("EXL3 Ling fused attention.qkv_proj shape mismatch on " + qkvP);
                reg_i8(shP + "kda.qkv", wqkv.data(), n1, k1);
                fallbackI8.fetch_add(1);
              }
            } else {
              auto wq = read_matrix(hfP + "attention.q_proj", n1, k1);
              auto wk = read_matrix(hfP + "attention.k_proj", n2, k2);
              auto wv = read_matrix(hfP + "attention.v_proj", n3, k3);
              std::vector<float> qkv;
              qkv.reserve(wq.size() + wk.size() + wv.size());
              qkv.insert(qkv.end(), wq.begin(), wq.end());
              qkv.insert(qkv.end(), wk.begin(), wk.end());
              qkv.insert(qkv.end(), wv.begin(), wv.end());
              reg_i8(shP + "kda.qkv", qkv.data(), n1 + n2 + n3, k1);
              fallbackI8.fetch_add(1);
            }

            if (exl3_ok(hfP + "attention.f_proj")) reg_exl3(shP + "kda.f", hfP + "attention.f_proj");
            else { auto wf = read_matrix(hfP + "attention.f_proj", n1, k1); reg_i8(shP + "kda.f", wf.data(), n1, k1); fallbackI8.fetch_add(1); }
            if (exl3_ok(hfP + "attention.g_proj")) reg_exl3(shP + "kda.g", hfP + "attention.g_proj");
            else { auto wg = read_matrix(hfP + "attention.g_proj", n1, k1); reg_i8(shP + "kda.g", wg.data(), n1, k1); fallbackI8.fetch_add(1); }
            auto wb = read_matrix(hfP + "attention.b_proj", n1, k1);
            reg_bf16(shP + "kda.b", wb, n1, k1);
            if (exl3_ok(hfP + "attention.o_proj")) reg_exl3(shP + "kda.o", hfP + "attention.o_proj");
            else { auto wo = read_matrix(hfP + "attention.o_proj", n1, k1); reg_i8(shP + "kda.o", wo.data(), n1, k1); fallbackI8.fetch_add(1); }

            // Fused attention.conv1d.weight [C, 1, 4] (ExLlamaV3 q|k|v order) OR separate q/k/v_conv1d -> [4, C] BF16
            std::vector<float> trC(4u * C);
            const std::string fusedConv = hfP + "attention.conv1d.weight";
            if (st.has(fusedConv)) {
              const auto &ct = st.at(fusedConv);
              const bool okShape = (ct.shape.size() == 3u && ct.shape[0] == C && ct.shape[1] == 1u && ct.shape[2] == 4u) ||
                                   (ct.shape.size() == 2u && ct.shape[0] == C && ct.shape[1] == 4u);
              if (!okShape)
                throw Error("EXL3 Ling fused attention.conv1d.weight shape mismatch on " + fusedConv);
              auto cf = st.read_f32(fusedConv);
              for (uint32_t ch = 0; ch < C; ++ch) {
                for (uint32_t t = 0; t < 4u; ++t)
                  trC[size_t(t) * C + ch] = cf[size_t(ch) * 4u + t];
              }
            } else {
              auto cq = st.read_f32(hfP + "attention.q_conv1d.weight");
              auto ck = st.read_f32(hfP + "attention.k_conv1d.weight");
              auto cv = st.read_f32(hfP + "attention.v_conv1d.weight");
              for (uint32_t ch = 0; ch < segC; ++ch) {
                for (uint32_t t = 0; t < 4u; ++t) {
                  trC[size_t(t) * C + ch] = cq[size_t(ch) * 4u + t];
                  trC[size_t(t) * C + segC + ch] = ck[size_t(ch) * 4u + t];
                  trC[size_t(t) * C + 2u * segC + ch] = cv[size_t(ch) * 4u + t];
                }
              }
            }
            reg_bf16(shP + "kda.conv", trC, 4u, C);

            auto alog = st.read_f32(hfP + "attention.A_log");
            reg_f32(shP + "kda.a_log", alog, 1u, uint32_t(alog.size()));
            auto dtb = st.read_f32(hfP + "attention.dt_bias");
            reg_f32(shP + "kda.dt_bias", dtb, 1u, uint32_t(dtb.size()));
            reg_bf16(shP + "kda.o_norm", st.read_f32(hfP + "attention.o_norm.weight"), 1u, c.headDim);
          } else {
            uint32_t n1 = 0, k1 = 0;
            if (exl3_ok(hfP + "attention.q_a_proj")) reg_exl3(shP + "mla.q_a", hfP + "attention.q_a_proj");
            else { auto wqa = read_matrix(hfP + "attention.q_a_proj", n1, k1); reg_i8(shP + "mla.q_a", wqa.data(), n1, k1); fallbackI8.fetch_add(1); }
            reg_bf16(shP + "mla.q_a_norm", st.read_f32(hfP + "attention.q_a_layernorm.weight"), 1u, c.qLoraRank);

            if (exl3_ok(hfP + "attention.q_b_proj")) reg_exl3(shP + "mla.q_b", hfP + "attention.q_b_proj");
            else { auto wqb = read_matrix(hfP + "attention.q_b_proj", n1, k1); reg_i8(shP + "mla.q_b", wqb.data(), n1, k1); fallbackI8.fetch_add(1); }

            // Pad kv_a_proj_with_mqa (576 x H) to 640 x H (multiple of 128) for INT8 GEMM/GEMV
            if (exl3_ok(hfP + "attention.kv_a_proj_with_mqa", 640u)) {
              reg_exl3(shP + "mla.kv_a", hfP + "attention.kv_a_proj_with_mqa");
            } else {
              auto wkva = read_matrix(hfP + "attention.kv_a_proj_with_mqa", n1, k1);
              uint32_t padN = ((n1 + 127u) / 128u) * 128u;
              wkva.resize(size_t(padN) * k1, 0.0f);
              reg_i8(shP + "mla.kv_a", wkva.data(), padN, k1);
              fallbackI8.fetch_add(1);
            }
            reg_bf16(shP + "mla.kv_a_norm", st.read_f32(hfP + "attention.kv_a_layernorm.weight"), 1u, c.kvLoraRank);

            // Split kv_b_proj [heads * (nope + v), kvLora] -> W_UK_T [heads, kvLora, nope] + W_UV [heads, v, kvLora] FP16
            auto wkvb = read_matrix(hfP + "attention.kv_b_proj", n1, k1);
            const uint32_t kvSpan = c.qkNopeHeadDim + c.vHeadDim;
            std::vector<float> wUkT(size_t(c.heads) * c.kvLoraRank * c.qkNopeHeadDim);
            std::vector<float> wUv(size_t(c.heads) * c.vHeadDim * c.kvLoraRank);
            for (uint32_t h = 0; h < c.heads; ++h) {
              for (uint32_t d = 0; d < c.qkNopeHeadDim; ++d) {
                const float *src = &wkvb[size_t(h * kvSpan + d) * c.kvLoraRank];
                for (uint32_t r = 0; r < c.kvLoraRank; ++r)
                  wUkT[(size_t(h) * c.kvLoraRank + r) * c.qkNopeHeadDim + d] = src[r];
              }
              for (uint32_t d = 0; d < c.vHeadDim; ++d) {
                const float *src = &wkvb[size_t(h * kvSpan + c.qkNopeHeadDim + d) * c.kvLoraRank];
                std::memcpy(&wUv[(size_t(h) * c.vHeadDim + d) * c.kvLoraRank], src, c.kvLoraRank * sizeof(float));
              }
            }
            reg_f16(shP + "mla.w_uk_t", wUkT, c.heads * c.kvLoraRank, c.qkNopeHeadDim);
            reg_f16(shP + "mla.w_uv", wUv, c.heads * c.vHeadDim, c.kvLoraRank);

            if (c.mlaHeadGate) {
              auto wgp = read_matrix(hfP + "attention.g_proj", n1, k1);
              reg_bf16(shP + "mla.g_proj", wgp, n1, k1);
            }
            if (exl3_ok(hfP + "attention.dense")) reg_exl3(shP + "mla.dense", hfP + "attention.dense");
            else { auto wdn = read_matrix(hfP + "attention.dense", n1, k1); reg_i8(shP + "mla.dense", wdn.data(), n1, k1); fallbackI8.fetch_add(1); }
          }

          // MLP: Dense (L < firstKDenseReplace) or MoE (L >= firstKDenseReplace)
          if (L < c.firstKDenseReplace) {
            uint32_t n1 = 0, k1 = 0, n2 = 0, k2 = 0;
            if (exl3_ok(hfP + "mlp.gate_proj") && exl3_ok(hfP + "mlp.up_proj")) {
              reg_exl3(shP + "mlp.gate", hfP + "mlp.gate_proj");
              reg_exl3(shP + "mlp.up", hfP + "mlp.up_proj");
            } else {
              auto wg = read_matrix(hfP + "mlp.gate_proj", n1, k1);
              auto wu = read_matrix(hfP + "mlp.up_proj", n2, k2);
              wg.insert(wg.end(), wu.begin(), wu.end());
              reg_i8(shP + "mlp.gate_up", wg.data(), n1 + n2, k1);
              fallbackI8.fetch_add(1);
            }
            if (exl3_ok(hfP + "mlp.down_proj")) reg_exl3(shP + "mlp.down", hfP + "mlp.down_proj");
            else { auto wd = read_matrix(hfP + "mlp.down_proj", n1, k1); reg_i8(shP + "mlp.down", wd.data(), n1, k1); fallbackI8.fetch_add(1); }
          } else {
            auto rt = st.read_f32(hfP + "mlp.gate.weight");
            reg_bf16(shP + "moe.router", rt, c.experts, H);
            auto eb = st.read_f32(hfP + "mlp.gate.expert_bias");
            reg_f32(shP + "moe.expert_bias", eb, 1u, c.experts);

            if (c.numSharedExperts > 0u) {
              uint32_t n1 = 0, k1 = 0, n2 = 0, k2 = 0;
              if (exl3_ok(hfP + "mlp.shared_experts.gate_proj") && exl3_ok(hfP + "mlp.shared_experts.up_proj")) {
                reg_exl3(shP + "moe.shared.gate", hfP + "mlp.shared_experts.gate_proj");
                reg_exl3(shP + "moe.shared.up", hfP + "mlp.shared_experts.up_proj");
              } else {
                auto wg = read_matrix(hfP + "mlp.shared_experts.gate_proj", n1, k1);
                auto wu = read_matrix(hfP + "mlp.shared_experts.up_proj", n2, k2);
                wg.insert(wg.end(), wu.begin(), wu.end());
                reg_i8(shP + "moe.shared.gate", wg.data(), n1 + n2, k1);
                fallbackI8.fetch_add(1);
              }
              if (exl3_ok(hfP + "mlp.shared_experts.down_proj")) reg_exl3(shP + "moe.shared.down", hfP + "mlp.shared_experts.down_proj");
              else { auto wd = read_matrix(hfP + "mlp.shared_experts.down_proj", n1, k1); reg_i8(shP + "moe.shared.down", wd.data(), n1, k1); fallbackI8.fetch_add(1); }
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
  std::fprintf(stderr, "exl3-ling: dense native_exl3=%u fallback_i8=%u (dense_i8=%d min_n=%u)\n",
               nativeDense.load(), fallbackI8.load(), denseI8 ? 1 : 0, denseMinN);
  std::fprintf(stderr, "exl3-ling: loaded %s (%u layers, mul1, experts=%ubpw, head=%ubpw) in %.2f s\n",
               dir.filename().c_str(), c.layers, sampleExpertBits,
               weights_.at("text.output_head").exl3Bits, sec);
}

} // namespace sq
