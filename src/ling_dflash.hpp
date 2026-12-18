// Ling-3.0-tiny DFlash companion drafter (inclusionAI/Ling-3.0-tiny-UBTree,
// flashflow_anchor_inclusive_v1) — self-contained loader + RDNA2-safe Vulkan
// execution (zero Makefile edits; D10-invariant).
//
// Included from src/model.cpp (and standalone host test tools). The class owns
// its own pipelines, weight arena, scratch and draft context KV cache; Model
// only orchestrates target capture / target lm_head and serving.
#pragma once

#include "vk.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace eng {
namespace dfdetail {

struct QuantPush { uint64_t x, signs, scaleIn, sel, scaleMap, tok, out; uint32_t K, xStride, rowBase, rowStride, outStride; float beta, lb; };
struct GemvI8Push { uint64_t w, a8, scaleOut, out_, sel; uint32_t K, rows, a8Stride, outStride; };
struct GemmPush { uint64_t w, a8, scaleOut, y, cnt, off, corr, tiles; uint32_t K, rows, rowsPerExpert, rowBase, T, ldy, yCol, wuStride, wuRow0; };
struct NormPush { uint64_t x, w, y, gate; uint32_t n, offset; float eps; };
struct CombinePush { uint64_t x, y, wts; uint32_t n, K; };
struct CombineNormPush { uint64_t x, add, w, y; uint32_t n, offset; float eps; };
struct GatherPush { uint64_t tap, out_; uint32_t T, Tmax, H; };
struct QkvRopePush {
  uint64_t qkv, qOut, kCache, vCache, qNormW, kNormW;
  uint32_t heads, T, pos0;
  float theta, eps;
};
struct AttnPush { uint64_t q, kCache, vCache, out_; uint32_t heads, Tblock, nCtx; float scale; };
struct ArgmaxPush { uint64_t logits, outIds; uint32_t vocab, T, stride; };

inline uint16_t f32_to_bf16(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
  return uint16_t((u + r) >> 16);
}
inline float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct HWeight {
  uint32_t n = 0, k = 0;
  std::vector<uint8_t> codes;    // int8 [n][k]
  std::vector<uint16_t> scales;  // BF16 [n]
};

struct HLayer {
  std::vector<uint16_t> inNorm, postNorm, qNorm, kNorm;
  HWeight qkv, o, gateUp, down;
};

struct MappedSafetensors {
  int fd = -1;
  const uint8_t *base = nullptr;
  std::size_t size = 0;
  std::map<std::string, const uint8_t *> ptr;
  std::map<std::string, std::size_t> bytes;
  std::map<std::string, std::vector<uint64_t>> shape;
  std::map<std::string, std::string> dtype;
  ~MappedSafetensors() {
    if (base) ::munmap(const_cast<uint8_t *>(base), size);
    if (fd >= 0) ::close(fd);
  }
};

// Minimal shape-checked BF16 direct reader (parse header only; tensor payload read on demand).
inline void parse_safetensors_bf16(const std::filesystem::path &p, MappedSafetensors &st) {
  st.fd = ::open(p.c_str(), O_RDONLY);
  if (st.fd < 0) throw std::runtime_error("DFlash cannot open " + p.string());
  struct stat sb {};
  if (::fstat(st.fd, &sb) != 0) throw std::runtime_error("DFlash fstat failed: " + p.string());
  st.size = std::size_t(sb.st_size);
  if (st.size < 16) throw std::runtime_error("DFlash safetensors too small: " + p.string());
  void *m = ::mmap(nullptr, st.size, PROT_READ, MAP_SHARED, st.fd, 0);
  if (m == MAP_FAILED) throw std::runtime_error("DFlash mmap failed: " + p.string());
  st.base = static_cast<const uint8_t *>(m);
  uint64_t hdrLen = 0;
  std::memcpy(&hdrLen, st.base, 8);
  if (hdrLen == 0 || hdrLen > st.size - 8) throw std::runtime_error("DFlash bad safetensors header length");
  nlohmann::json hdr;
  try {
    hdr = nlohmann::json::parse(st.base + 8, st.base + 8 + hdrLen);
  } catch (const std::exception &e) {
    throw std::runtime_error(std::string("DFlash safetensors header JSON error: ") + e.what());
  }
  if (!hdr.is_object()) throw std::runtime_error("DFlash safetensors header is not an object");
  const uint8_t *data = st.base + 8 + hdrLen;
  const uint64_t dataSize = st.size - 8 - hdrLen;
  for (auto &[name, info] : hdr.items()) {
    if (name == "__metadata__") continue;
    if (!info.is_object() || !info.contains("dtype") || !info.contains("shape") || !info.contains("data_offsets"))
      throw std::runtime_error("DFlash malformed tensor entry: " + name);
    std::string dt = info["dtype"].get<std::string>();
    std::vector<uint64_t> shp;
    for (auto &d : info["shape"]) shp.push_back(d.get<uint64_t>());
    uint64_t o0 = info["data_offsets"][0].get<uint64_t>();
    uint64_t o1 = info["data_offsets"][1].get<uint64_t>();
    if (o1 < o0 || o1 > dataSize) throw std::runtime_error("DFlash tensor offsets out of bounds: " + name);
    uint64_t elems = 1;
    for (uint64_t d : shp) {
      if (d == 0) elems = 0;
      else elems *= d;
    }
    if (dt == "BF16" && (o1 - o0) != elems * 2) throw std::runtime_error("DFlash BF16 byte size mismatch: " + name);
    st.ptr[name] = data + o0;
    st.bytes[name] = std::size_t(o1 - o0);
    st.shape[name] = std::move(shp);
    st.dtype[name] = std::move(dt);
  }
}

inline const nlohmann::json &cfg_get(const nlohmann::json &a, const nlohmann::json &b, const char *key) {
  static const nlohmann::json missing;
  if (a.is_object() && a.contains(key)) return a[key];
  if (b.is_object() && b.contains(key)) return b[key];
  return missing;
}

inline uint32_t cfg_u32(const nlohmann::json &j, const char *label) {
  if (!j.is_number_integer()) throw std::runtime_error(std::string("DFlash config missing/invalid ") + label);
  int64_t v = j.get<int64_t>();
  if (v < 0 || v > 0xFFFFFFFFll) throw std::runtime_error(std::string("DFlash config out of range: ") + label);
  return uint32_t(v);
}

inline std::vector<float> read_bf16_as_f32(const MappedSafetensors &st, const std::string &name,
                                           uint64_t rows, uint64_t cols, bool matrix) {
  auto it = st.ptr.find(name);
  if (it == st.ptr.end()) throw std::runtime_error("DFlash missing tensor: " + name);
  if (st.dtype.at(name) != "BF16") throw std::runtime_error("DFlash tensor must be BF16: " + name);
  const auto &shp = st.shape.at(name);
  if (matrix) {
    if (shp.size() != 2 || shp[0] != rows || shp[1] != cols)
      throw std::runtime_error("DFlash tensor shape mismatch: " + name);
  } else {
    if (shp.size() != 1 || shp[0] != rows)
      throw std::runtime_error("DFlash vector shape mismatch: " + name);
  }
  uint64_t n = rows * (matrix ? cols : 1u);
  std::vector<float> out(static_cast<size_t>(n));
  const auto *p = reinterpret_cast<const uint16_t *>(it->second);
  for (uint64_t i = 0; i < n; ++i) out[size_t(i)] = bf16_to_f32(p[i]);
  return out;
}

inline std::vector<uint16_t> read_bf16_raw(const MappedSafetensors &st, const std::string &name, uint64_t len) {
  auto it = st.ptr.find(name);
  if (it == st.ptr.end()) throw std::runtime_error("DFlash missing tensor: " + name);
  if (st.dtype.at(name) != "BF16") throw std::runtime_error("DFlash tensor must be BF16: " + name);
  const auto &shp = st.shape.at(name);
  if (shp.size() != 1 || shp[0] != len) throw std::runtime_error("DFlash norm shape mismatch: " + name);
  std::vector<uint16_t> out(static_cast<size_t>(len));
  std::memcpy(out.data(), it->second, size_t(len) * 2);
  return out;
}

inline HWeight quantize_i8(const std::vector<float> &W, uint32_t N, uint32_t K) {
  if (W.size() != size_t(N) * K) throw std::runtime_error("DFlash internal quant shape mismatch");
  HWeight w;
  w.n = N;
  w.k = K;
  w.codes.resize(size_t(N) * K);
  w.scales.resize(N);
  for (uint32_t n = 0; n < N; ++n) {
    const float *row = W.data() + size_t(n) * K;
    float amax = 0.0f;
    for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(row[k]));
    float s = (amax > 0.0f) ? (amax / 127.0f) : 1.0f;
    uint16_t sb = f32_to_bf16(s);
    w.scales[n] = sb;
    float sf = bf16_to_f32(sb);
    float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
    int8_t *d = reinterpret_cast<int8_t *>(w.codes.data()) + size_t(n) * K;
    for (uint32_t k = 0; k < K; ++k) {
      long q = std::lrintf(row[k] * inv);
      d[k] = int8_t(std::clamp<long>(q, -127, 127));
    }
  }
  return w;
}

} // namespace dfdetail

// Self-contained DFlash drafter (5-layer Qwen3-style backbone + target feature projection).
class LingDFlash {
 public:
  // ---- host config / weights ----
  uint32_t hidden_ = 0, heads_ = 0, headDim_ = 128, ffn_ = 0, layers_ = 5;
  float eps_ = 1e-6f, theta_ = 6000000.0f;
  uint32_t blockSize_ = 16, maskTokenId_ = 156892;
  std::vector<uint32_t> targetLayerIds_;
  dfdetail::HWeight fc_;
  dfdetail::HLayer layersHost_[5];
  std::vector<uint16_t> hiddenNormHost_, finalNormHost_;
  uint32_t ignoredSelectorTensors_ = 0;
  uint64_t quantWeightBytes_ = 0;

  void load_dir(const std::filesystem::path &dir, uint32_t expectHidden = 0, uint32_t expectHeads = 0) {
    const auto cfgPath = dir / "config.json";
    const auto stPath = dir / "model.safetensors";
    if (!std::filesystem::exists(cfgPath))
      throw std::runtime_error("DFlash directory missing config.json: " + dir.string());
    if (!std::filesystem::exists(stPath))
      throw std::runtime_error("DFlash directory missing model.safetensors: " + dir.string());
    nlohmann::json cfg;
    {
      std::ifstream f(cfgPath);
      if (!f) throw std::runtime_error("DFlash cannot read config.json");
      cfg = nlohmann::json::parse(f);
    }
    if (!cfg.is_object()) throw std::runtime_error("DFlash config.json must be an object");
    const nlohmann::json &dc = cfg.contains("dflash_config") ? cfg["dflash_config"] : nlohmann::json::object();

    // Contract / architecture gates.
    std::string modelType = cfg.value("model_type", "");
    if (modelType != "qwen3")
      throw std::runtime_error("DFlash requires model_type == qwen3 (got '" + modelType + "')");
    std::string arch;
    if (cfg.contains("architectures") && cfg["architectures"].is_array() && !cfg["architectures"].empty())
      arch = cfg["architectures"][0].get<std::string>();
    if (arch != "Ling3UBTreeModel" && arch != "Qwen3UBTreeModel")
      throw std::runtime_error("DFlash requires architecture Ling3UBTreeModel/Qwen3UBTreeModel (got '" + arch + "')");
    std::string contract;
    if (cfg.contains("dflash_contract")) contract = cfg["dflash_contract"].get<std::string>();
    if (dc.contains("contract")) {
      std::string c2 = dc["contract"].get<std::string>();
      if (!contract.empty() && c2 != contract)
        throw std::runtime_error("DFlash conflicting dflash_contract values");
      contract = c2;
    }
    if (contract != "flashflow_anchor_inclusive_v1")
      throw std::runtime_error("DFlash requires dflash_contract == flashflow_anchor_inclusive_v1 (got '" + contract + "')");

    // Geometry.
    hidden_ = dfdetail::cfg_u32(cfg.value("hidden_size", nlohmann::json()), "hidden_size");
    heads_ = dfdetail::cfg_u32(cfg.value("num_attention_heads", nlohmann::json()), "num_attention_heads");
    headDim_ = dfdetail::cfg_u32(cfg.value("head_dim", nlohmann::json()), "head_dim");
    ffn_ = dfdetail::cfg_u32(cfg.value("intermediate_size", nlohmann::json()), "intermediate_size");
    layers_ = dfdetail::cfg_u32(cfg.value("num_hidden_layers", nlohmann::json()), "num_hidden_layers");
    uint32_t kvHeads = dfdetail::cfg_u32(cfg.value("num_key_value_heads", nlohmann::json()), "num_key_value_heads");
    if (headDim_ != 128) throw std::runtime_error("DFlash requires head_dim == 128 (got " + std::to_string(headDim_) + ")");
    if (heads_ == 0) throw std::runtime_error("DFlash requires num_attention_heads > 0");
    if (hidden_ == 0 || hidden_ % 128u != 0u) throw std::runtime_error("DFlash requires hidden_size % 128 == 0");
    const uint32_t Q = heads_ * headDim_;
    if (ffn_ == 0 || ffn_ % 128u != 0u) throw std::runtime_error("DFlash requires intermediate_size % 128 == 0");
    if (layers_ != 5) throw std::runtime_error("DFlash requires exactly 5 draft layers (got " + std::to_string(layers_) + ")");
    if (kvHeads != heads_) throw std::runtime_error("DFlash requires MHA (num_key_value_heads == num_attention_heads)");
    if (expectHidden && hidden_ != expectHidden)
      throw std::runtime_error("DFlash hidden_size " + std::to_string(hidden_) +
                               " != target hidden " + std::to_string(expectHidden));
    if (expectHeads && heads_ != expectHeads)
      throw std::runtime_error("DFlash heads " + std::to_string(heads_) +
                               " != target heads " + std::to_string(expectHeads));

    // Numeric contract fields.
    uint32_t maskId = 0;
    bool haveMask = false;
    if (cfg.contains("mask_token_id")) { maskId = dfdetail::cfg_u32(cfg["mask_token_id"], "mask_token_id"); haveMask = true; }
    if (dc.contains("mask_token_id")) {
      uint32_t m2 = dfdetail::cfg_u32(dc["mask_token_id"], "dflash_config.mask_token_id");
      if (haveMask && m2 != maskId) throw std::runtime_error("DFlash conflicting mask_token_id values");
      maskId = m2; haveMask = true;
    }
    if (!haveMask || maskId != 156892u)
      throw std::runtime_error("DFlash requires mask_token_id == 156892 (got " + std::to_string(maskId) + ")");
    maskTokenId_ = maskId;

    uint32_t bs = 0;
    bool haveBs = false;
    if (cfg.contains("block_size")) { bs = dfdetail::cfg_u32(cfg["block_size"], "block_size"); haveBs = true; }
    if (dc.contains("block_size")) {
      uint32_t b2 = dfdetail::cfg_u32(dc["block_size"], "dflash_config.block_size");
      if (haveBs && b2 != bs) throw std::runtime_error("DFlash conflicting block_size values");
      bs = b2; haveBs = true;
    }
    if (!haveBs || bs != 16u) throw std::runtime_error("DFlash requires block_size == 16 (got " + std::to_string(bs) + ")");
    blockSize_ = bs;

    const nlohmann::json &tl = dfdetail::cfg_get(cfg, dc, "target_layer_ids");
    if (!tl.is_array() || tl.size() != 5)
      throw std::runtime_error("DFlash requires target_layer_ids with 5 entries");
    targetLayerIds_.clear();
    for (auto &v : tl) targetLayerIds_.push_back(dfdetail::cfg_u32(v, "target_layer_ids[]"));
    const std::vector<uint32_t> expectLayers{4, 8, 12, 16, 22};
    if (targetLayerIds_ != expectLayers)
      throw std::runtime_error("DFlash requires target_layer_ids == [4,8,12,16,22]");
    uint32_t nTarget = 0;
    if (cfg.contains("num_target_layers")) nTarget = dfdetail::cfg_u32(cfg["num_target_layers"], "num_target_layers");
    else if (dc.contains("num_target_layers")) nTarget = dfdetail::cfg_u32(dc["num_target_layers"], "dflash_config.num_target_layers");
    else throw std::runtime_error("DFlash requires num_target_layers");
    if (nTarget != 24u) throw std::runtime_error("DFlash requires num_target_layers == 24");
    if (!cfg.value("use_qk_norm", false)) throw std::runtime_error("DFlash requires use_qk_norm == true");
    if (cfg.value("tie_word_embeddings", true)) throw std::runtime_error("DFlash requires tie_word_embeddings == false");
    if (cfg.contains("attention_bias") && cfg["attention_bias"].get<bool>())
      throw std::runtime_error("DFlash requires attention_bias == false");
    if (cfg.contains("hidden_act") && cfg["hidden_act"].get<std::string>() != "silu")
      throw std::runtime_error("DFlash requires hidden_act == silu");
    if (cfg.contains("partial_rotary_factor") && std::fabs(cfg["partial_rotary_factor"].get<float>() - 1.0f) > 1e-6f)
      throw std::runtime_error("DFlash requires partial_rotary_factor == 1.0");
    eps_ = cfg.value("rms_norm_eps", 0.0f);
    if (!(eps_ > 0.0f) || std::fabs(eps_ - 1e-6f) > 1e-9f)
      throw std::runtime_error("DFlash requires rms_norm_eps == 1e-6");
    theta_ = cfg.value("rope_theta", 0.0f);
    if (std::fabs(theta_ - 6000000.0f) > 1.0f)
      throw std::runtime_error("DFlash requires rope_theta == 6000000");
    if (cfg.contains("rope_parameters") && cfg["rope_parameters"].is_object()) {
      auto &rp = cfg["rope_parameters"];
      if (rp.contains("rope_type") && rp["rope_type"].get<std::string>() != "default")
        throw std::runtime_error("DFlash requires rope_type == default");
      if (rp.contains("partial_rotary_factor") && std::fabs(rp["partial_rotary_factor"].get<float>() - 1.0f) > 1e-6f)
        throw std::runtime_error("DFlash requires partial_rotary_factor == 1.0");
    }

    // Safetensors validation.
    dfdetail::MappedSafetensors st;
    dfdetail::parse_safetensors_bf16(stPath, st);
    std::set<std::string> expected;
    expected.insert("fc.weight");
    expected.insert("hidden_norm.weight");
    expected.insert("norm.weight");
    for (uint32_t l = 0; l < layers_; ++l) {
      std::string p = "layers." + std::to_string(l) + ".";
      for (const char *n : {"input_layernorm.weight", "post_attention_layernorm.weight",
                            "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                            "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                            "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                            "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"})
        expected.insert(p + n);
    }
    ignoredSelectorTensors_ = 0;
    for (const auto &[name, _] : st.ptr) {
      if (expected.count(name)) continue;
      if (name.rfind("ubtree_selector.", 0) == 0) {
        ++ignoredSelectorTensors_;
        continue;
      }
      throw std::runtime_error("DFlash unexpected tensor in checkpoint: " + name);
    }
    for (const auto &name : expected)
      if (!st.ptr.count(name)) throw std::runtime_error("DFlash missing required tensor: " + name);

    const uint32_t H = hidden_;
    fc_ = dfdetail::quantize_i8(
        dfdetail::read_bf16_as_f32(st, "fc.weight", H, 5u * H, true), H, 5u * H);
    hiddenNormHost_ = dfdetail::read_bf16_raw(st, "hidden_norm.weight", H);
    finalNormHost_ = dfdetail::read_bf16_raw(st, "norm.weight", H);

    for (uint32_t l = 0; l < layers_; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      auto &L = layersHost_[l];
      L.inNorm = dfdetail::read_bf16_raw(st, p + "input_layernorm.weight", H);
      L.postNorm = dfdetail::read_bf16_raw(st, p + "post_attention_layernorm.weight", H);
      L.qNorm = dfdetail::read_bf16_raw(st, p + "self_attn.q_norm.weight", 128u);
      L.kNorm = dfdetail::read_bf16_raw(st, p + "self_attn.k_norm.weight", 128u);
      auto q = dfdetail::read_bf16_as_f32(st, p + "self_attn.q_proj.weight", Q, H, true);
      auto k = dfdetail::read_bf16_as_f32(st, p + "self_attn.k_proj.weight", Q, H, true);
      auto v = dfdetail::read_bf16_as_f32(st, p + "self_attn.v_proj.weight", Q, H, true);
      std::vector<float> qkv;
      qkv.reserve(size_t(3u * Q) * H);
      qkv.insert(qkv.end(), q.begin(), q.end());
      qkv.insert(qkv.end(), k.begin(), k.end());
      qkv.insert(qkv.end(), v.begin(), v.end());
      L.qkv = dfdetail::quantize_i8(qkv, 3u * Q, H);

      L.o = dfdetail::quantize_i8(dfdetail::read_bf16_as_f32(st, p + "self_attn.o_proj.weight", H, Q, true), H, Q);
      auto g = dfdetail::read_bf16_as_f32(st, p + "mlp.gate_proj.weight", ffn_, H, true);
      auto u = dfdetail::read_bf16_as_f32(st, p + "mlp.up_proj.weight", ffn_, H, true);
      std::vector<float> gu;
      gu.reserve(size_t(2u * ffn_) * H);
      gu.insert(gu.end(), g.begin(), g.end());
      gu.insert(gu.end(), u.begin(), u.end());
      L.gateUp = dfdetail::quantize_i8(gu, 2u * ffn_, H);
      L.down = dfdetail::quantize_i8(dfdetail::read_bf16_as_f32(st, p + "mlp.down_proj.weight", H, ffn_, true), H, ffn_);
    }
    quantWeightBytes_ = uint64_t(fc_.codes.size() + fc_.scales.size() * 2);
    for (uint32_t l = 0; l < layers_; ++l) {
      const auto &L = layersHost_[l];
      quantWeightBytes_ += uint64_t(L.qkv.codes.size() + L.qkv.scales.size() * 2 + L.o.codes.size() +
                                    L.o.scales.size() * 2 + L.gateUp.codes.size() + L.gateUp.scales.size() * 2 +
                                    L.down.codes.size() + L.down.scales.size() * 2);
    }
  }

  // ---- GPU state ----
  struct GWeight { uint64_t codes = 0, scales = 0; uint32_t n = 0, k = 0; };
  struct GLayer {
    uint64_t inNormW = 0, postNormW = 0, qNormW = 0, kNormW = 0;
    GWeight qkv, o, gateUp, down;
  };
  struct Pending { uint64_t off; const void *data; std::size_t len; };

  uint32_t capacity_ = 0, maxT_ = 0, hiddenG_ = 0, headsG_ = 0, ffnG_ = 0, kvDim_ = 0, layersG_ = 0;
  float epsG_ = 1e-6f, thetaG_ = 6000000.0f;
  uint64_t layerKvStride_ = 0;
  vk::Buffer wbuf_, scratch_, kv_, embedHost_, idsHost_;
  std::map<std::string, vk::Pipeline> pipe_;
  std::map<std::string, uint64_t> sOff_;
  uint64_t fcCodes_ = 0, fcScales_ = 0, hiddenNormW_ = 0, finalNormW_ = 0;
  GLayer glayers_[5];
  bool gpuReady_ = false;

  uint32_t max_t() const { return maxT_; }
  uint32_t hidden() const { return hidden_; }
  uint32_t heads() const { return heads_; }
  uint64_t final_hidden_addr() const { return scratch_.address + sOff_.at("final"); }
  uint64_t scratch_addr(const char *n) const { return scratch_.address + sOff_.at(n); }
  uint64_t kv_layer_base(uint32_t l) const { return kv_.address + uint64_t(l) * layerKvStride_; }
  uint64_t kv_bytes() const { return uint64_t(layers_) * layerKvStride_; }
  uint64_t weight_bytes() const { return wbuf_.size; }
  uint64_t scratch_bytes() const { return scratch_.size; }
  const uint32_t *ids_host() const { return static_cast<const uint32_t *>(idsHost_.map); }

  void init_gpu(vk::Gpu &gpu, const std::filesystem::path &spv, uint32_t capacity, uint32_t maxT) {
    capacity_ = capacity;
    maxT_ = std::max<uint32_t>(maxT, 16u);
    hiddenG_ = hidden_;
    headsG_ = heads_;
    ffnG_ = ffn_;
    kvDim_ = heads_ * headDim_;
    layersG_ = layers_;
    epsG_ = eps_;
    thetaG_ = theta_;

    auto mk = [&](const char *name, uint32_t push, std::vector<uint32_t> spec = {}) {
      return gpu.pipeline(spv / (std::string(name) + ".spv"), push, std::move(spec));
    };
    pipe_["rmsnorm"] = mk("rmsnorm", sizeof(dfdetail::NormPush), {0u, 0u, 0u});
    pipe_["combine"] = mk("combine", sizeof(dfdetail::CombinePush));
    pipe_["combine_norm"] = mk("combine_norm", sizeof(dfdetail::CombineNormPush), {0u});
    pipe_["gemv_i8"] = mk("gemv_i8", sizeof(dfdetail::GemvI8Push));
    pipe_["df_gather"] = mk("ling_dflash_gather_rdna2", sizeof(dfdetail::GatherPush));
    pipe_["df_qkv_rope"] = mk("ling_dflash_qkv_rope_rdna2", sizeof(dfdetail::QkvRopePush));
    pipe_["df_attn"] = mk("ling_dflash_attn_rdna2", sizeof(dfdetail::AttnPush));
    pipe_["df_argmax"] = mk("ling_dflash_argmax_rdna2", sizeof(dfdetail::ArgmaxPush));

    auto qspec = [](uint32_t K, uint32_t sw) -> std::vector<uint32_t> {
      if (K % 512u == 0u) return {K / 16u, sw, 0u, 512u, 1u};
      if (K % 128u == 0u) {
        uint32_t local = K / 4u;
        if (local > 1024u) throw std::runtime_error("DFlash quant K too large for HAD128 fallback");
        return {local, sw, 0u, 128u, 1u};
      }
      throw std::runtime_error("DFlash K must be a multiple of 128: " + std::to_string(K));
    };
    const uint32_t Qd = heads_ * headDim_;
    std::set<uint32_t> ks{hidden_, ffn_, 5u * hidden_, Qd};
    for (uint32_t K : ks) {
      pipe_["q_" + std::to_string(K)] = mk("quant", sizeof(dfdetail::QuantPush), qspec(K, 0u));
      pipe_["qsw_" + std::to_string(K)] = mk("quant", sizeof(dfdetail::QuantPush), qspec(K, 1u));
      pipe_["gemm_" + std::to_string(K)] =
          mk("gemm_i8_rdna2", sizeof(dfdetail::GemmPush), {4u, 0u, 512u + K});
    }

    // Pack GPU weights + BF16 norms into one arena.
    uint64_t at = 0;
    std::vector<Pending> pend;
    auto place = [&](std::size_t bytes) -> uint64_t {
      uint64_t off = at;
      at += (uint64_t(bytes) + 255ull) & ~255ull;
      return off;
    };
    auto addW = [&](const dfdetail::HWeight &hw, GWeight &gw) {
      gw.n = hw.n;
      gw.k = hw.k;
      gw.codes = place(hw.codes.size());
      pend.push_back({gw.codes, hw.codes.data(), hw.codes.size()});
      gw.scales = place(hw.scales.size() * 2u);
      pend.push_back({gw.scales, hw.scales.data(), hw.scales.size() * 2u});
    };
    auto addV = [&](const std::vector<uint16_t> &v, uint64_t &addr) {
      addr = place(v.size() * 2u);
      pend.push_back({addr, v.data(), v.size() * 2u});
    };
    GWeight fcG;
    addW(fc_, fcG);
    fcCodes_ = fcG.codes;
    fcScales_ = fcG.scales;
    addV(hiddenNormHost_, hiddenNormW_);
    addV(finalNormHost_, finalNormW_);
    for (uint32_t l = 0; l < layers_; ++l) {
      const auto &HL = layersHost_[l];
      auto &GL = glayers_[l];
      addV(HL.inNorm, GL.inNormW);
      addV(HL.postNorm, GL.postNormW);
      addV(HL.qNorm, GL.qNormW);
      addV(HL.kNorm, GL.kNormW);
      addW(HL.qkv, GL.qkv);
      addW(HL.o, GL.o);
      addW(HL.gateUp, GL.gateUp);
      addW(HL.down, GL.down);
    }
    wbuf_ = gpu.alloc(at, "ling dflash weights");
    for (const auto &p : pend) gpu.upload_stage(wbuf_, p.off, p.data, p.len);
    gpu.upload_flush();
    uint64_t wbase = wbuf_.address;
    fcCodes_ += wbase;
    fcScales_ += wbase;
    hiddenNormW_ += wbase;
    finalNormW_ += wbase;
    for (uint32_t l = 0; l < layers_; ++l) {
      auto &GL = glayers_[l];
      GL.inNormW += wbase;
      GL.postNormW += wbase;
      GL.qNormW += wbase;
      GL.kNormW += wbase;
      GL.qkv.codes += wbase; GL.qkv.scales += wbase;
      GL.o.codes += wbase; GL.o.scales += wbase;
      GL.gateUp.codes += wbase; GL.gateUp.scales += wbase;
      GL.down.codes += wbase; GL.down.scales += wbase;
    }

    // Scratch regions.
    uint64_t sat = 0;
    auto reg = [&](const char *name, uint64_t bytes) {
      sOff_[name] = sat;
      sat += (bytes + 255ull) & ~255ull;
    };
    const uint32_t T = maxT_;
    const uint32_t H = hidden_;
    const uint32_t F = ffn_;
    const uint32_t Q = heads_ * headDim_;
    reg("x", uint64_t(T) * H * 4u);
    reg("xn", uint64_t(T) * H * 4u);
    reg("tmp", uint64_t(T) * H * 4u);
    reg("qkv", uint64_t(T) * 3u * Q * 4u);
    reg("qbuf", 16ull * Q * 4u);
    reg("attn", uint64_t(T) * Q * 4u);
    reg("gu", uint64_t(T) * 2u * F * 4u);
    reg("fcIn", uint64_t(T) * 5u * H * 4u);
    uint32_t maxK = std::max({5u * H, Q, H, F});
    reg("a8", uint64_t(T) * (512u + maxK));
    reg("final", 16ull * H * 4u);
    scratch_ = gpu.alloc(sat, "ling dflash scratch");

    layerKvStride_ = 2ull * capacity_ * kvDim_ * 2u;
    kv_ = gpu.alloc(uint64_t(layers_) * layerKvStride_, "ling dflash kv");
    embedHost_ = gpu.alloc_host(size_t(T) * H * 4u, "ling dflash embed host");
    idsHost_ = gpu.alloc_host(16u * 4u, "ling dflash ids host");
    gpuReady_ = true;
  }

  // ---- GPU recording helpers (caller owns gpu.begin()/submit_wait) ----
  void linear(vk::Gpu &gpu, const GWeight &w, uint64_t inAddr, uint32_t T, uint64_t outAddr,
              bool swiglu = false) {
    const uint32_t K = w.k, N = w.n;
    const uint32_t rec = 512u + K;
    const uint64_t a8 = scratch_.address + sOff_.at("a8");
    const std::string qname = (swiglu ? "qsw_" : "q_") + std::to_string(K);
    dfdetail::QuantPush q{inAddr, 0, 0, 0, 0, 0, a8, K, swiglu ? 2u * K : K, 0, 1, rec, 0.0f, 0.0f};
    gpu.dispatch(pipe_.at(qname), q, T);
    gpu.barrier();
    if (T == 1u) {
      dfdetail::GemvI8Push g{w.codes, a8, w.scales, outAddr, 0, K, N, rec, 0};
      gpu.dispatch(pipe_.at("gemv_i8"), g, (N + 3u) / 4u);
    } else {
      dfdetail::GemmPush g{w.codes, a8, w.scales, outAddr, 0, 0, 0, 0, K, N, 0, 0, T, N, 0, 0, 0};
      gpu.dispatch(pipe_.at("gemm_" + std::to_string(K)), g, (N + 127u) / 128u, (T + 63u) / 64u);
    }
    gpu.barrier();
  }

  void store_context(vk::Gpu &gpu, uint64_t tapAddr, uint32_t tapT, uint32_t T, uint32_t pos0) {
    if (!gpuReady_ || T == 0) return;
    const uint32_t H = hidden_;
    uint64_t x = scratch_.address + sOff_.at("x");
    uint64_t xn = scratch_.address + sOff_.at("xn");
    uint64_t qkv = scratch_.address + sOff_.at("qkv");
    dfdetail::GatherPush gp{tapAddr, scratch_.address + sOff_.at("fcIn"), T, tapT, H};
    gpu.dispatch(pipe_.at("df_gather"), gp, T);
    gpu.barrier();
    GWeight fcw{fcCodes_, fcScales_, hidden_, 5u * hidden_};
    linear(gpu, fcw, scratch_.address + sOff_.at("fcIn"), T, xn);
    dfdetail::NormPush np{xn, hiddenNormW_, x, 0, H, 0u, epsG_};
    gpu.dispatch(pipe_.at("rmsnorm"), np, T);
    gpu.barrier();
    for (uint32_t l = 0; l < layers_; ++l) {
      linear(gpu, glayers_[l].qkv, x, T, qkv);
      uint64_t kb = kv_layer_base(l);
      uint64_t vb = kb + uint64_t(capacity_) * kvDim_ * 2u;
      dfdetail::QkvRopePush qp{qkv, 0, kb, vb, glayers_[l].qNormW, glayers_[l].kNormW,
                               headsG_, T, pos0, thetaG_, epsG_};
      gpu.dispatch(pipe_.at("df_qkv_rope"), qp, T, headsG_);
      gpu.barrier();
    }
  }

  void forward_backbone_host(vk::Gpu &gpu, const float *embeds, uint32_t T, uint32_t prefixLen) {
    if (!gpuReady_) throw std::runtime_error("LingDFlash GPU not initialized");
    if (T == 0 || T > 16u) throw std::runtime_error("LingDFlash block T out of range");
    const uint32_t H = hidden_;
    std::memcpy(embedHost_.map, embeds, size_t(T) * H * 4u);
    uint64_t x = scratch_.address + sOff_.at("x");
    uint64_t xn = scratch_.address + sOff_.at("xn");
    uint64_t tmp = scratch_.address + sOff_.at("tmp");
    uint64_t qkv = scratch_.address + sOff_.at("qkv");
    uint64_t qbuf = scratch_.address + sOff_.at("qbuf");
    uint64_t attn = scratch_.address + sOff_.at("attn");
    uint64_t gu = scratch_.address + sOff_.at("gu");
    uint64_t final = final_hidden_addr();
    gpu.copy(embedHost_, 0, scratch_, sOff_.at("x"), size_t(T) * H * 4u);
    gpu.barrier();
    for (uint32_t l = 0; l < layers_; ++l) {
      const auto &GL = glayers_[l];
      dfdetail::NormPush n1{x, GL.inNormW, xn, 0, H, 0u, epsG_};
      gpu.dispatch(pipe_.at("rmsnorm"), n1, T);
      gpu.barrier();
      linear(gpu, GL.qkv, xn, T, qkv);
      uint64_t kb = kv_layer_base(l);
      uint64_t vb = kb + uint64_t(capacity_) * kvDim_ * 2u;
      dfdetail::QkvRopePush qp{qkv, qbuf, kb, vb, GL.qNormW, GL.kNormW,
                               headsG_, T, prefixLen, thetaG_, epsG_};
      gpu.dispatch(pipe_.at("df_qkv_rope"), qp, T, headsG_);
      gpu.barrier();
      dfdetail::AttnPush ap{qbuf, kb, vb, attn, headsG_, T, prefixLen, 1.0f / std::sqrt(128.0f)};
      gpu.dispatch(pipe_.at("df_attn"), ap, headsG_, T);
      gpu.barrier();
      linear(gpu, GL.o, attn, T, tmp);
      dfdetail::CombineNormPush cn{x, tmp, GL.postNormW, xn, H, 0u, epsG_};
      gpu.dispatch(pipe_.at("combine_norm"), cn, T);
      gpu.barrier();
      linear(gpu, GL.gateUp, xn, T, gu);
      linear(gpu, GL.down, gu, T, tmp, true);
      dfdetail::CombinePush cb{x, tmp, 0, T * H, 0u};
      gpu.dispatch(pipe_.at("combine"), cb, (T * H + 255u) / 256u);
      gpu.barrier();
    }
    dfdetail::NormPush nf{x, finalNormW_, final, 0, H, 0u, epsG_};
    gpu.dispatch(pipe_.at("rmsnorm"), nf, T);
    gpu.barrier();
  }

  void argmax_rows(vk::Gpu &gpu, uint64_t logitsAddr, uint32_t rows, uint32_t vocab,
                   uint32_t rowStride) {
    dfdetail::ArgmaxPush ap{logitsAddr, idsHost_.address, vocab, rows, rowStride};
    gpu.dispatch(pipe_.at("df_argmax"), ap, rows);
    gpu.barrier();
  }

  // Host test helpers.
  void download_final_hidden(vk::Gpu &gpu, std::vector<float> &out, uint32_t T) const {
    out.resize(size_t(T) * hidden_);
    gpu.download(scratch_, sOff_.at("final"), out.data(), out.size() * 4u);
  }
  void download_kv_layer(vk::Gpu &gpu, uint32_t layer, std::vector<uint16_t> &k,
                         std::vector<uint16_t> &v, uint32_t npos) const {
    k.resize(size_t(npos) * kvDim_);
    v.resize(size_t(npos) * kvDim_);
    uint64_t kb = uint64_t(layer) * layerKvStride_;
    uint64_t vb = kb + uint64_t(capacity_) * kvDim_ * 2u;
    gpu.download(kv_, kb, k.data(), k.size() * 2u);
    gpu.download(kv_, vb, v.data(), v.size() * 2u);
  }
  void store_context_host(vk::Gpu &gpu, const std::vector<float> &taps, uint32_t T, uint32_t pos0) {
    vk::Buffer tmp = gpu.alloc(taps.size() * 4u, "ling dflash test taps");
    gpu.upload(tmp, 0, taps.data(), taps.size() * 4u);
    gpu.begin();
    store_context(gpu, tmp.address, T, T, pos0);
    gpu.submit_wait();
    gpu.free(tmp);
  }
  void release(vk::Gpu &gpu) {
    if (wbuf_.buffer) gpu.free(wbuf_);
    if (scratch_.buffer) gpu.free(scratch_);
    if (kv_.buffer) gpu.free(kv_);
    if (embedHost_.buffer) gpu.free(embedHost_);
    if (idsHost_.buffer) gpu.free(idsHost_);
    wbuf_ = scratch_ = kv_ = embedHost_ = idsHost_ = vk::Buffer{};
    gpuReady_ = false;
  }
};

} // namespace eng
