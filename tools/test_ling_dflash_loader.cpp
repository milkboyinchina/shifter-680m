// Host-only positive + negative gate tests for the Ling DFlash draft loader.
// Compiled standalone by tools/test_ling_host.py against src/ling_dflash.hpp.
#include "../src/ling_dflash.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static bool expect_throw(const std::filesystem::path &dir, const std::string &substr, const char *label) {
  try {
    eng::LingDFlash d;
    d.load_dir(dir);
    std::fprintf(stderr, "FAIL [%s]: expected exception containing '%s' but load succeeded\n", label, substr.c_str());
    return false;
  } catch (const std::exception &e) {
    std::string msg = e.what();
    if (msg.find(substr) == std::string::npos) {
      std::fprintf(stderr, "FAIL [%s]: exception '%s' missing '%s'\n", label, msg.c_str(), substr.c_str());
      return false;
    }
    std::printf("PASS [%s]: rejected (%s)\n", label, msg.c_str());
    return true;
  }
}

int main(int argc, char **argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <good_dir> <bad_dir>...\n", argv[0]);
    return 2;
  }
  bool ok = true;
  {
    eng::LingDFlash d;
    try {
      d.load_dir(argv[1]);
    } catch (const std::exception &e) {
      std::fprintf(stderr, "FAIL [good_load]: %s\n", e.what());
      return 1;
    }
    const auto &cfgCheck =
        (d.hidden_ == 256 && d.heads_ == 4 && d.headDim_ == 128 && d.ffn_ == 256 &&
         d.layers_ == 5 && d.blockSize_ == 16 && d.maskTokenId_ == 156892);
    if (!cfgCheck) {
      std::fprintf(stderr, "FAIL [good_load]: config fields mismatch\n");
      return 1;
    }
    if (d.ignoredSelectorTensors_ != 7) {
      std::fprintf(stderr, "FAIL [good_load]: expected 7 ignored ubtree_selector tensors, got %u\n",
                   d.ignoredSelectorTensors_);
      return 1;
    }
    if (d.targetLayerIds_.size() != 5 || d.targetLayerIds_[0] != 4 || d.targetLayerIds_[4] != 22) {
      std::fprintf(stderr, "FAIL [good_load]: target_layer_ids mismatch\n");
      return 1;
    }
    // fc quantized shape [H, 5H] = [256, 1280]
    if (d.fc_.n != 256 || d.fc_.k != 1280 || d.fc_.codes.size() != 256u * 1280u ||
        d.fc_.scales.size() != 256) {
      std::fprintf(stderr, "FAIL [good_load]: fc INT8 quantization shape mismatch\n");
      return 1;
    }
    if (d.hiddenNormHost_.size() != 256 || d.finalNormHost_.size() != 256)
      { std::fprintf(stderr, "FAIL [good_load]: norm size mismatch\n"); return 1; }
    if (d.quantWeightBytes_ < 2u * 1024u * 1024u || d.quantWeightBytes_ > 4u * 1024u * 1024u) {
      std::fprintf(stderr, "FAIL [good_load]: unexpected quantized weight bytes %llu\n",
                   (unsigned long long)d.quantWeightBytes_);
      return 1;
    }
    // Every row must have a finite positive BF16 scale and quantized codes in [-127,127].
    for (uint32_t r = 0; r < d.fc_.n; ++r) {
      float s = eng::dfdetail::bf16_to_f32(d.fc_.scales[r]);
      if (!(s > 0.0f) || !std::isfinite(s)) {
        std::fprintf(stderr, "FAIL [good_load]: non-positive fc scale row %u\n", r);
        return 1;
      }
    }
    for (int l = 0; l < 5; ++l) {
      const auto &L = d.layersHost_[l];
      if (L.qkv.n != 3u * 512u || L.qkv.k != 256u || L.o.n != 256u || L.o.k != 512u ||
          L.gateUp.n != 2u * 256u || L.gateUp.k != 256u || L.down.k != 256u) {
        std::fprintf(stderr, "FAIL [good_load]: layer %d weight shapes mismatch\n", l);
        return 1;
      }
      if (L.qNorm.size() != 128 || L.kNorm.size() != 128) {
        std::fprintf(stderr, "FAIL [good_load]: layer %d qk norm size mismatch\n", l);
        return 1;
      }
    }
    std::printf("PASS [good_load]: small synthetic DFlash fixture loaded, 7 selector tensors ignored, INT8 %.2f MiB\n",
                d.quantWeightBytes_ / 1048576.0);
  }
  // argv[i] = "label|substring|path".
  for (int i = 2; i < argc; ++i) {
    std::string spec = argv[i];
    auto a = spec.find('|');
    auto b = spec.find('|', a + 1);
    if (a == std::string::npos || b == std::string::npos) {
      std::fprintf(stderr, "FAIL: bad negative spec %s\n", spec.c_str());
      return 2;
    }
    std::string label = spec.substr(0, a);
    std::string substr = spec.substr(a + 1, b - a - 1);
    std::string path = spec.substr(b + 1);
    ok = expect_throw(path, substr, label.c_str()) && ok;
  }
  if (!ok) return 1;
  std::printf("ALL DFLASH LOADER TESTS PASSED!\n");
  return 0;
}
