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

static bool bytes_equal_nonconstant(const sq::Bytes &a, const sq::Bytes &b, const char *label) {
  if (a.size != b.size || a.size == 0) {
    std::fprintf(stderr, "FAIL [%s]: size mismatch (%zu vs %zu)\n", label, a.size, b.size);
    return false;
  }
  if (std::memcmp(a.data, b.data, a.size) != 0) {
    std::fprintf(stderr, "FAIL [%s]: byte mismatch across %zu bytes\n", label, a.size);
    return false;
  }
  bool allSame = true;
  for (size_t i = 1; i < a.size; ++i) {
    if (a.data[i] != a.data[0]) { allSame = false; break; }
  }
  if (allSame) {
    std::fprintf(stderr, "FAIL [%s]: tensor bytes are trivially constant\n", label);
    return false;
  }
  return true;
}

int main(int argc, char **argv) {
  if (argc < 10) {
    std::fprintf(stderr,
                 "usage: %s <good_sep> <good_fused> <good_single> <good_padded_head> "
                 "<bad_mcg_cfg> <bad_mcg_tensor> <bad_no_mul1> <bad_nonunif> <bad_head6>\n",
                 argv[0]);
    return 2;
  }
  bool ok = true;
  // Keep the pre-P3 legacy assertions on the INT8 dense path.
  setenv("ENGINE_LING_DENSE_I8", "1", 1);

  // 1. Positive load + fused KDA (F-01/F-02) + single-shard (F-03) equivalence tests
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

    // 1b. Fused KDA (F-01 + F-02) exact byte-for-byte equivalence against separate layout
    sq::Checkpoint ckFused(argv[2]);
    sq::Checkpoint ckSingle(argv[3]);
    for (uint32_t L = 0; L < 3u; ++L) {
      const std::string p = "text.layers." + std::to_string(L) + ".";
      const auto &qwS = ck.weight(p + "kda.qkv");
      const auto &qwF = ckFused.weight(p + "kda.qkv");
      const auto &qw1 = ckSingle.weight(p + "kda.qkv");
      if (qwF.codec != sq::Codec::I8 || qwF.n != 768u || qwF.k != 256u ||
          qw1.codec != sq::Codec::I8 || qw1.n != 768u || qw1.k != 256u ||
          qwS.n != 768u || qwS.k != 256u) {
        std::fprintf(stderr, "FAIL [fused_kda]: layer %u kda.qkv metadata mismatch\n", L);
        return 1;
      }
      if (!bytes_equal_nonconstant(ck.tensor(p + "kda.qkv.weight"), ckFused.tensor(p + "kda.qkv.weight"), "fused_qkv_weight") ||
          !bytes_equal_nonconstant(ck.tensor(p + "kda.qkv.scale_out"), ckFused.tensor(p + "kda.qkv.scale_out"), "fused_qkv_scale") ||
          !bytes_equal_nonconstant(ck.tensor(p + "kda.conv"), ckFused.tensor(p + "kda.conv"), "fused_conv") ||
          !bytes_equal_nonconstant(ck.tensor(p + "kda.qkv.weight"), ckSingle.tensor(p + "kda.qkv.weight"), "single_qkv_weight") ||
          !bytes_equal_nonconstant(ck.tensor(p + "kda.qkv.scale_out"), ckSingle.tensor(p + "kda.qkv.scale_out"), "single_qkv_scale") ||
          !bytes_equal_nonconstant(ck.tensor(p + "kda.conv"), ckSingle.tensor(p + "kda.conv"), "single_conv")) {
        return 1;
      }
    }
    std::printf("PASS [fused_kda]: ExLlamaV3 fused qkv_proj + conv1d [C,1,4] bit-identical to separate layout across layers 0..2\n");
    std::printf("PASS [single_shard]: single-shard model.safetensors (no index) bit-identical to indexed multi-shard\n");

    // 1c. Padded lm_head N check (vocab=200, trellis padded N=256)
    sq::Checkpoint ckPad(argv[4]);
    const auto &cp = ckPad.config();
    const auto &hwp = ckPad.weight("text.output_head");
    if (cp.vocab != 200u || hwp.n != 256u || hwp.k != 256u || hwp.exl3Bits != 4u) {
      std::fprintf(stderr, "FAIL [padded_lm_head]: expected vocab=200, head.n=256, head.k=256 (got vocab=%u, n=%llu, k=%llu)\n",
                   cp.vocab, (unsigned long long)hwp.n, (unsigned long long)hwp.k);
      return 1;
    }
    std::printf("PASS [padded_lm_head]: vocab=%u with padded lm_head trellis N=%llu preserved\n",
                cp.vocab, (unsigned long long)hwp.n);

    // 1d. P3-T1 native dense EXL3 registration (default), split gate/up, min-N fallback
    unsetenv("ENGINE_LING_DENSE_I8");
    {
      sq::Checkpoint cn(argv[2]);
      auto need = [&](bool cond, const char *what) {
        if (!cond) std::fprintf(stderr, "FAIL [native_dense]: %s\n", what);
        return cond;
      };
      const auto &qkv = cn.weight("text.layers.0.kda.qkv");
      const auto &qa = cn.weight("text.layers.3.mla.q_a");
      const auto &qb = cn.weight("text.layers.3.mla.q_b");
      const auto &dn = cn.weight("text.layers.3.mla.dense");
      const auto &kva = cn.weight("text.layers.3.mla.kv_a");
      ok &= need(qkv.codec == sq::Codec::EXL3 && qkv.exl3Bits == 4u && qkv.n == 768u && qkv.k == 256u,
                 "fused kda.qkv should be native EXL3 768x256");
      ok &= need(qa.codec == sq::Codec::EXL3 && qa.n == 256u && qa.k == 256u,
                 "mla.q_a should be native EXL3 256x256");
      ok &= need(qb.codec == sq::Codec::EXL3 && qb.n == 384u && qb.k == 256u,
                 "mla.q_b should be native EXL3 384x256");
      ok &= need(dn.codec == sq::Codec::EXL3 && dn.n == 256u && dn.k == 256u,
                 "mla.dense should be native EXL3 256x256");
      ok &= need(kva.codec == sq::Codec::I8 && kva.n == 640u,
                 "mla.kv_a (.weight 576) must stay INT8 padded to 640");
      ok &= need(qa.core == "text.layers.3.mla.q_a.trellis" &&
                     qa.suh == "text.layers.3.mla.q_a.suh" && qa.svh == "text.layers.3.mla.q_a.svh",
                 "native dense weight must point at zero-copy trellis/suh/svh tensors");
      ok &= need(cn.has_weight("text.layers.0.mlp.gate") && cn.has_weight("text.layers.0.mlp.up") &&
                     !cn.has_weight("text.layers.0.mlp.gate_up"),
                 "layer-0 MLP must register split gate/up (no fused gate_up)");
      ok &= need(cn.has_weight("text.layers.1.moe.shared.gate") &&
                     cn.has_weight("text.layers.1.moe.shared.up") &&
                     !cn.has_weight("text.layers.1.moe.shared.gate_up"),
                 "shared expert must register split gate/up (no fused gate_up)");
      if (ok) std::printf("PASS [native_dense]: zero-copy EXL3 dense + split gate/up, kv_a INT8 fallback\n");

      setenv("ENGINE_LING_DENSE_EXL3_MIN_N", "100000", 1);
      sq::Checkpoint cm(argv[2]);
      ok &= need(cm.weight("text.layers.3.mla.q_a").codec == sq::Codec::I8,
                 "ENGINE_LING_DENSE_EXL3_MIN_N must fall back to INT8");
      unsetenv("ENGINE_LING_DENSE_EXL3_MIN_N");
      if (ok) std::printf("PASS [native_dense_min_n]: MIN_N fallback to INT8\n");
    }
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL [good_load]: unexpected exception: %s\n", e.what());
    return 1;
  }

  // 2. Negative validation tests
  ok &= expect_throw(argv[5], "mul1", "reject_mcg_config");
  ok &= expect_throw(argv[6], "mcg", "reject_mcg_tensor");
  ok &= expect_throw(argv[7], "mul1", "reject_missing_mul1");
  ok &= expect_throw(argv[8], "non-uniform", "reject_nonuniform_experts");
  ok &= expect_throw(argv[9], "lm_head bitrate", "reject_6bit_lm_head");

  return ok ? 0 : 1;
}
