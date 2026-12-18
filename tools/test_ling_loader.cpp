// Host-only C++ unit test for Ling-3.0-tiny (bailing_hybrid) EXL3 mul1 Checkpoint loader.
// Compiled standalone against build/checkpoint.o + build/exl3_loader.o (zero Makefile edits).
#include "../src/checkpoint.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

static bool expect_throw(const std::filesystem::path &dir, const std::string &substr, const char *label) {
  try {
    sq::Checkpoint ck(dir);
    std::fprintf(stderr, "FAIL [%s]: expected exception containing '%s', but load succeeded\n",
                 label, substr.c_str());
    return false;
  } catch (const std::exception &e) {
    std::string msg = e.what();
    if (msg.find(substr) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s]: exception '%s' did not contain '%s'\n",
                   label, msg.c_str(), substr.c_str());
      return false;
    }
    std::printf("PASS [%s]: rejected as expected (%s)\n", label, msg.c_str());
    return true;
  }
}

int main(int argc, char **argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s <good_dir> <bad_mcg_cfg> <bad_mcg_tensor> <bad_no_mul1> <bad_nonunif> <bad_head6>\n", argv[0]);
    return 2;
  }
  bool ok = true;

  // 1. Positive load test
  try {
    sq::Checkpoint ck(argv[1]);
    const auto &c = ck.config();
    if (c.modelType != "bailing_hybrid" || c.layers != 4 || c.hidden != 256 ||
        c.heads != 2 || c.headDim != 128 || c.kvLoraRank != 512 || c.qLoraRank != 256 ||
        c.qkNopeHeadDim != 128 || c.qkRopeHeadDim != 64 || c.vHeadDim != 128 ||
        c.firstKDenseReplace != 1 || c.experts != 8 || c.topK != 2 || c.vocab != 256) {
      std::fprintf(stderr, "FAIL [good_load]: config mismatch\n");
      return 1;
    }
    if (c.fullAttention.size() != 4 || c.fullAttention[0] || c.fullAttention[1] ||
        c.fullAttention[2] || !c.fullAttention[3]) {
      std::fprintf(stderr, "FAIL [good_load]: layer_types schedule mismatch\n");
      return 1;
    }
    const auto &hw = ck.weight("text.output_head");
    if (hw.codec != sq::Codec::EXL3 || hw.exl3Bits != 4u || hw.n != 256 || hw.k != 256) {
      std::fprintf(stderr, "FAIL [good_load]: lm_head weight mismatch\n");
      return 1;
    }
    const auto &eg = ck.weight("text.layers.1.moe.experts.0.gate");
    if (eg.codec != sq::Codec::EXL3 || eg.exl3Bits != 4u || eg.n != 8u * 256u || eg.k != 256u) {
      std::fprintf(stderr, "FAIL [good_load]: routed expert weight mismatch\n");
      return 1;
    }
    const auto &kva = ck.weight("text.layers.3.mla.kv_a");
    if (kva.codec != sq::Codec::I8 || kva.n != 640u || kva.k != 256u) {
      std::fprintf(stderr, "FAIL [good_load]: mla.kv_a padded shape mismatch (%llu x %llu)\n",
                   (unsigned long long)kva.n, (unsigned long long)kva.k);
      return 1;
    }
    const auto &wuk = ck.weight("text.layers.3.mla.w_uk_t");
    const auto &wuv = ck.weight("text.layers.3.mla.w_uv");
    if (wuk.n != 2u * 512u || wuk.k != 128u || wuv.n != 2u * 128u || wuv.k != 512u) {
      std::fprintf(stderr, "FAIL [good_load]: mla W_UK_T/W_UV shape mismatch\n");
      return 1;
    }
    // Verify on-the-fly raw BF16 embedding decode
    std::vector<float> emb(c.hidden, 0.0f);
    if (!ck.embed_exl3(3u, emb.data())) {
      std::fprintf(stderr, "FAIL [good_load]: embed_exl3 returned false\n");
      return 1;
    }
    // Expected synthetic embedding: row 3 col j = (3 + 1) * 0.01 + j * 0.001
    float maxErr = 0.0f;
    for (uint32_t j = 0; j < c.hidden; ++j) {
      float expv = 4.0f * 0.01f + float(j) * 0.001f;
      maxErr = std::max(maxErr, std::fabs(emb[j] - expv));
    }
    if (maxErr > 2e-3f) {
      std::fprintf(stderr, "FAIL [good_load]: embed_exl3 maxErr=%.6f > 2e-3\n", maxErr);
      return 1;
    }
    std::printf("PASS [good_load]: loaded 4-layer bailing_hybrid mul1 fixture (embed maxErr=%.6f)\n", maxErr);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL [good_load]: unexpected exception: %s\n", e.what());
    return 1;
  }

  // 2. Negative validation tests
  ok &= expect_throw(argv[2], "mul1", "reject_mcg_config");
  ok &= expect_throw(argv[3], "mcg", "reject_mcg_tensor");
  ok &= expect_throw(argv[4], "mul1", "reject_missing_mul1");
  ok &= expect_throw(argv[5], "non-uniform", "reject_nonuniform_experts");
  ok &= expect_throw(argv[6], "lm_head bitrate", "reject_6bit_lm_head");

  return ok ? 0 : 1;
}
