// Host-only unit test for Inkling-2-Mini EXL3 loader and mul1 codebook validation.
// Compiled directly against build/checkpoint.o build/exl3_loader.o (no GPU needed).
#include "../src/checkpoint.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

inline float bf16_to_f32(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

void check(bool cond, const std::string &msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

void expect_throw(const std::string &dir, const std::string &substr, const std::string &label) {
  try {
    sq::Checkpoint ck(dir);
    std::fprintf(stderr, "FAIL (%s): expected exception containing '%s', but load succeeded\n",
                 label.c_str(), substr.c_str());
    std::exit(1);
  } catch (const std::exception &e) {
    std::string what = e.what();
    if (what.find(substr) == std::string::npos) {
      std::fprintf(stderr, "FAIL (%s): exception '%s' did not contain '%s'\n",
                   label.c_str(), what.c_str(), substr.c_str());
      std::exit(1);
    }
    std::printf("PASS (%s): rejected as expected: %s\n", label.c_str(), what.c_str());
  }
}

std::vector<float> read_f32_bin(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  check(f.good(), "open " + path);
  std::size_t sz = std::size_t(f.tellg());
  f.seekg(0);
  std::vector<float> out(sz / 4);
  f.read(reinterpret_cast<char *>(out.data()), std::streamsize(sz));
  return out;
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <good_dir> <ref_dir> [bad_mcg_cfg] [bad_mcg_tensor] [bad_2bit] [bad_nonuniform] [bad_head6]\n", argv[0]);
    return 2;
  }
  const std::string goodDir = argv[1];
  const std::string refDir = argv[2];

  sq::Checkpoint ck(goodDir);
  const auto &c = ck.config();
  check(ck.is_exl3(), "is_exl3()");
  check(!ck.has_mtp(), "has_mtp() must be false per D6");
  check(c.modelType == "inkling2_loop_text", "modelType");
  check(c.hidden == 256, "hidden == 256");
  check(c.layers == 2, "layers == 2");
  check(c.heads == 24 && c.kvHeads == 8 && c.headDim == 128, "heads/kvHeads/headDim");
  check(c.dRel == 16 && c.relExtent == 16 && c.swaWindow == 16, "dRel/relExtent/swaWindow");
  check(c.isSwa.size() == 2 && c.isSwa[0] && !c.isSwa[1], "isSwa pattern");
  check(c.loopStart == 1 && c.loopEnd == 2 && c.loopPasses == 2 && c.loopGateRank == 32, "loop_config");
  check(c.experts == 4 && c.topK == 2 && c.expertFf == 128, "MoE config");
  check(c.vocab == 192 && c.unpaddedVocab == 180, "vocab/unpaddedVocab");
  check(std::fabs(c.situBeta - 4.0f) < 1e-6f && std::fabs(c.situLinearBeta - 25.0f) < 1e-6f, "situ softcaps");
  check(std::fabs(c.routeScale - 8.0f) < 1e-6f && std::fabs(c.logitSoftcap - 30.0f) < 1e-6f, "routeScale/logitSoftcap");

  // Verify lm_head (5-bit native EXL3, 128-padded N=256 > vocab=192)
  const auto &hw = ck.weight("lm_head");
  check(hw.codec == sq::Codec::EXL3 && hw.exl3Bits == 5 && hw.n == 256 && hw.k == 256, "lm_head 5-bit EXL3 padded N");

  // Verify routed experts (3-bit uniform scatter EXL3)
  for (uint32_t l = 0; l < 2; ++l) {
    for (const char *s : {"gate", "up", "down"}) {
      const auto &ew = ck.weight("text.layers." + std::to_string(l) + ".moe.experts.0." + s);
      check(ew.codec == sq::Codec::EXL3 && ew.exl3Bits == 3, "expert 3-bit EXL3");
      const auto *sc = ck.scatter(ew.core);
      check(sc != nullptr && sc->size() == 4, "expert scatter size == 4");
    }
  }

  // Verify 7-bit dense attention projections CPU-decoded to INT8 and match Python mul1 reference
  {
    const auto &qw = ck.weight("text.layers.0.attention.q");
    check(qw.codec == sq::Codec::I8 && qw.n == 3072 && qw.k == 256, "layer0 attention.q I8 shape");
    check(qw.segments.size() == 1 && qw.inputScale.empty(), "layer0 attention.q segments/unit inputScale");
    auto refQ = read_f32_bin(refDir + "/layer0_q.f32");
    auto codeB = ck.tensor(qw.core);
    auto scaleB = ck.tensor(qw.outputScale);
    const int8_t *codes = reinterpret_cast<const int8_t *>(codeB.data);
    const uint16_t *scales = reinterpret_cast<const uint16_t *>(scaleB.data);
    double num = 0.0, den = 0.0;
    for (uint32_t r = 0; r < qw.n; ++r) {
      float sc = bf16_to_f32(scales[r]);
      for (uint32_t k = 0; k < qw.k; ++k) {
        float dec = float(codes[size_t(r) * qw.k + k]) * sc;
        float ref = refQ[size_t(r) * qw.k + k];
        double d = double(dec) - double(ref);
        num += d * d;
        den += double(ref) * double(ref);
      }
    }
    double relL2 = std::sqrt(num / std::max(den, 1e-12));
    std::printf("PASS (7-bit EXL3 -> INT8 decode): layer0 attention.q relL2=%.6f\n", relL2);
    check(relL2 < 0.015, "7-bit EXL3 -> INT8 decode relL2 < 0.015");
  }

  // Verify embed_exl3 matches Python mul1 ngram_codec reference
  {
    auto refEmb = read_f32_bin(refDir + "/embed_tok3.f32");
    std::vector<float> got(c.hidden, 0.0f);
    check(ck.embed_exl3(3, got.data()), "embed_exl3(3)");
    float maxDiff = 0.0f;
    for (uint32_t i = 0; i < c.hidden; ++i)
      maxDiff = std::max(maxDiff, std::fabs(got[i] - refEmb[i]));
    std::printf("PASS (EXL3 embed_exl3): token=3 maxDiff=%.7f\n", maxDiff);
    check(maxDiff < 1e-4f, "embed_exl3 maxDiff < 1e-4");
  }

  // Verify attn_rel_bias transpose [d_rel, extent] -> [extent, d_rel]
  {
    auto refRb = read_f32_bin(refDir + "/layer0_rel_bias_T.f32");
    auto gotRb = ck.f32_vector("blk.0.attn_rel_bias.weight");
    check(gotRb.size() == refRb.size(), "rel_bias size");
    float maxDiff = 0.0f;
    for (std::size_t i = 0; i < refRb.size(); ++i)
      maxDiff = std::max(maxDiff, std::fabs(gotRb[i] - refRb[i]));
    std::printf("PASS (rel_bias transpose): maxDiff=%.7f\n", maxDiff);
    check(maxDiff < 1e-6f, "rel_bias transpose exact");
  }

  // Verify dynamic k_sconv flip+transpose [4, kvDim] -> [kvDim, 4]
  {
    auto refKc = read_f32_bin(refDir + "/layer1_k_conv_FT.f32");
    auto gotKc = ck.f32_vector("blk.1.attn_k_conv.weight");
    check(gotKc.size() == refKc.size(), "layer1 k_conv size");
    float maxDiff = 0.0f;
    for (std::size_t i = 0; i < refKc.size(); ++i)
      maxDiff = std::max(maxDiff, std::fabs(gotKc[i] - refKc[i]));
    std::printf("PASS (dynamic sconv flip+transpose): maxDiff=%.7f\n", maxDiff);
    check(maxDiff < 1e-6f, "dynamic sconv flip+transpose exact");
  }

  // Verify loop_msg_query assembly [mq[0], mq_kv[0], mq_kv[1], mq[1]]
  {
    auto refMq = read_f32_bin(refDir + "/layer1_loop_msg_q.f32");
    auto gotMq = ck.f32_vector("blk.1.loop_msg_query.weight");
    check(gotMq.size() == refMq.size(), "loop_msg_query size");
    float maxDiff = 0.0f;
    for (std::size_t i = 0; i < refMq.size(); ++i)
      maxDiff = std::max(maxDiff, std::fabs(gotMq[i] - refMq[i]));
    std::printf("PASS (loop_msg_query assembly): maxDiff=%.7f\n", maxDiff);
    check(maxDiff < 1e-6f, "loop_msg_query exact");
  }

  // Verify vision and MTP tensors ignored (D6)
  check(!ck.has_tensor("model.visual.patch_embed.weight"), "vision tensor ignored");
  check(!ck.has_tensor("layers.0.self_attn.q_proj.trellis"), "MTP tensor ignored");
  std::printf("PASS (D6 ignore): model.visual.* and MTP tensors excluded\n");

  // Negative validation tests
  if (argc > 3) expect_throw(argv[3], "mcg", "reject mcg in config.json");
  if (argc > 4) expect_throw(argv[4], "mcg", "reject *.mcg tensor");
  if (argc > 5) expect_throw(argv[5], "3- or 4-bit", "reject 2-bit expert");
  if (argc > 6) expect_throw(argv[6], "non-uniform", "reject non-uniform expert bits");
  if (argc > 7) expect_throw(argv[7], "must be 3, 4, or 5", "reject 6-bit lm_head");

  std::printf("ALL C++ INKLING EXL3 LOADER CHECKS PASSED!\n");
  return 0;
}
