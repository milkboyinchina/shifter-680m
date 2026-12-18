// Host-only CPU oracle for the Ling DFlash 5-layer draft forward.
// Uses the production loader + CPU INT8 quantization from src/ling_dflash.hpp
// and mirrors the RDNA2-safe shader arithmetic (quant.comp A8 activation
// quantization + int8 dot + outlier correction + FP16 draft KV + NeoX half-split
// RoPE + non-causal [context, anchor, mask*K] attention) so the full 5-layer
// forward can be checked against the independent Python reference on a host
// without a wave32 (RDNA2/RDNA3) Vulkan device.
#include "../src/ling_dflash.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

float half_to_f32(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t out;
  if (exp == 0u) {
    if (mant == 0u) out = sign;
    else {
      float v = float(mant) * std::ldexp(1.0f, -24);
      if (sign) v = -v;
      std::memcpy(&out, &v, 4);
    }
  } else if (exp == 31u) {
    out = sign | 0x7F800000u | (mant << 13);
  } else {
    out = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &out, 4);
  return f;
}

uint16_t f32_to_half(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return uint16_t(sign);
    mant |= 0x800000u;
    uint32_t shift = uint32_t(14 - exp);
    uint32_t m = mant >> shift;
    uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m & 1u))) ++m;
    return uint16_t(sign | m);
  }
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  uint32_t m = mant >> 13;
  uint32_t rem = mant & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
    ++m;
    if (m == 0x400u) { m = 0; ++exp; if (exp >= 31) return uint16_t(sign | 0x7C00u); }
  }
  return uint16_t(sign | (uint32_t(exp) << 10) | m);
}

void quant_a8(const float *x, uint32_t K, std::vector<int8_t> &q, float &scale,
              std::vector<uint32_t> &oi, std::vector<float> &ov) {
  double e = 0.0;
  for (uint32_t i = 0; i < K; ++i) e += double(x[i]) * x[i];
  float lthr = 6.0f * std::sqrt(float(e) / float(K));
  uint32_t n = 0;
  float lscl = 1e-30f;
  for (int it = 0; it < 32; ++it) {
    uint32_t cnt = 0;
    float peak = 0.0f;
    for (uint32_t i = 0; i < K; ++i) {
      float a = std::fabs(x[i]);
      if (a > lthr) ++cnt;
      else peak = std::max(peak, a);
    }
    lscl = std::max(peak / 127.0f, 1e-30f);
    n = cnt;
    if (n <= 32) break;
    lthr *= 2.0f;
  }
  scale = lscl;
  q.resize(K);
  oi.clear();
  ov.clear();
  for (uint32_t i = 0; i < K; ++i) {
    if (std::fabs(x[i]) > lthr) {
      q[i] = 0;
      oi.push_back(i);
      ov.push_back(x[i]);
    } else {
      long v = std::lrintf(x[i] / lscl);
      if (v > 127) v = 127;
      if (v < -127) v = -127;
      q[i] = int8_t(v);
    }
  }
}

void linear_i8(const eng::dfdetail::HWeight &w, const float *X, uint32_t T, uint32_t xStride,
               std::vector<float> &Y) {
  const uint32_t K = w.k, N = w.n;
  Y.assign(size_t(T) * N, 0.0f);
  std::vector<int8_t> q;
  std::vector<uint32_t> oi;
  std::vector<float> ov;
  const int8_t *wi = reinterpret_cast<const int8_t *>(w.codes.data());
  for (uint32_t t = 0; t < T; ++t) {
    const float *row = X + size_t(t) * xStride;
    float sc = 1.0f;
    quant_a8(row, K, q, sc, oi, ov);
    for (uint32_t n = 0; n < N; ++n) {
      const int8_t *wr = wi + size_t(n) * K;
      int32_t acc = 0;
      for (uint32_t k = 0; k < K; ++k) acc += int32_t(wr[k]) * int32_t(q[k]);
      float val = float(acc) * sc;
      for (size_t j = 0; j < oi.size(); ++j) val += float(wr[oi[j]]) * ov[j];
      val *= eng::dfdetail::bf16_to_f32(w.scales[n]);
      Y[size_t(t) * N + n] = val;
    }
  }
}

void rmsnorm_rows(const float *X, const std::vector<uint16_t> &w, uint32_t T, uint32_t n,
                  float eps, std::vector<float> &Y) {
  Y.resize(size_t(T) * n);
  for (uint32_t t = 0; t < T; ++t) {
    double s = 0.0;
    for (uint32_t i = 0; i < n; ++i) s += double(X[size_t(t) * n + i]) * X[size_t(t) * n + i];
    float inv = 1.0f / std::sqrt(float(s / double(n)) + eps);
    for (uint32_t i = 0; i < n; ++i)
      Y[size_t(t) * n + i] = X[size_t(t) * n + i] * inv * eng::dfdetail::bf16_to_f32(w[i]);
  }
}

void rope_head(std::vector<float> &heads, uint32_t T, uint32_t H, uint32_t headsN,
               uint32_t pos0, float theta) {
  const uint32_t hd = 128;
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t h = 0; h < headsN; ++h) {
      float *v = &heads[(size_t(t) * H) + size_t(h) * hd];
      float cp[128];
      for (uint32_t d = 0; d < hd; ++d) cp[d] = v[d];
      for (uint32_t d = 0; d < 64; ++d) {
        float ang = float(pos0 + t) * std::pow(theta, -float(2u * d) / 128.0f);
        float c = std::cos(ang), s = std::sin(ang);
        v[d] = cp[d] * c - cp[d + 64] * s;
        v[d + 64] = cp[d + 64] * c + cp[d] * s;
      }
    }
}

std::vector<float> qheadnorm(const std::vector<float> &x, uint32_t T, uint32_t H,
                             uint32_t headsN, const std::vector<uint16_t> &normW) {
  std::vector<float> out(x.size());
  const uint32_t hd = 128;
  for (uint32_t t = 0; t < T; ++t)
    for (uint32_t h = 0; h < headsN; ++h) {
      double s = 0.0;
      const float *src = &x[size_t(t) * H + size_t(h) * hd];
      for (uint32_t d = 0; d < hd; ++d) s += double(src[d]) * src[d];
      float inv = 1.0f / std::sqrt(float(s / double(hd)) + 1e-6f);
      for (uint32_t d = 0; d < hd; ++d)
        out[size_t(t) * H + size_t(h) * hd + d] =
            src[d] * inv * eng::dfdetail::bf16_to_f32(normW[d]);
    }
  return out;
}

} // namespace

int main(int argc, char **argv) try {
  if (argc != 4) {
    std::fprintf(stderr, "usage: %s <draft_dir> <inputs.bin> <outputs.bin>\n", argv[0]);
    return 2;
  }
  eng::LingDFlash d;
  d.load_dir(argv[1]);
  std::ifstream in(argv[2], std::ios::binary);
  if (!in) throw std::runtime_error("cannot open inputs");
  auto rd = [&](void *p, size_t n) {
    in.read(reinterpret_cast<char *>(p), std::streamsize(n));
    if (!in) throw std::runtime_error("truncated inputs");
  };
  uint32_t Tctx = 0, K = 0;
  rd(&Tctx, 4);
  rd(&K, 4);
  const uint32_t H = d.hidden_;
  const uint32_t headsN = d.heads_, hd = 128, F = d.ffn_;
  const uint32_t Q = headsN * hd;
  const uint32_t T = K + 1, L = d.layers_;
  std::vector<float> taps(size_t(L) * Tctx * H);
  rd(taps.data(), taps.size() * 4);
  std::vector<float> emb(size_t(T) * H);
  rd(emb.data(), emb.size() * 4);
  std::vector<float> logits(2 * 20);
  rd(logits.data(), logits.size() * 4);

  // Context features: tap layout [L][Tctx][H] -> concat [Tctx][L*H] -> fc -> hidden_norm.
  std::vector<float> fcat(size_t(Tctx) * L * H);
  for (uint32_t t = 0; t < Tctx; ++t)
    for (uint32_t l = 0; l < L; ++l)
      std::memcpy(&fcat[size_t(t) * L * H + size_t(l) * H],
                  &taps[size_t(l) * Tctx * H + size_t(t) * H], H * 4u);
  std::vector<float> fk, ctx;
  linear_i8(d.fc_, fcat.data(), Tctx, L * H, fk);
  rmsnorm_rows(fk.data(), d.hiddenNormHost_, Tctx, H, d.eps_, ctx);

  std::vector<std::vector<uint16_t>> ctxK(L), ctxV(L);
  for (uint32_t l = 0; l < L; ++l) {
    const auto &HL = d.layersHost_[l];
    // Packed qkv rows are [Q(Qd) | K(Qd) | V(Qd)]; K/V rows are Q..3Q (Q = heads*128).
    std::vector<float> qkv;
    linear_i8(HL.qkv, ctx.data(), Tctx, H, qkv);
    std::vector<float> kraw(size_t(Tctx) * Q), vraw(size_t(Tctx) * Q);
    for (uint32_t t = 0; t < Tctx; ++t) {
      std::memcpy(&kraw[size_t(t) * Q], &qkv[size_t(t) * 3u * Q + Q], Q * 4u);
      std::memcpy(&vraw[size_t(t) * Q], &qkv[size_t(t) * 3u * Q + 2u * Q], Q * 4u);
    }
    auto kn = qheadnorm(kraw, Tctx, Q, headsN, HL.kNorm);
    rope_head(kn, Tctx, Q, headsN, 0u, d.theta_);
    ctxK[l].resize(size_t(Tctx) * Q);
    ctxV[l].resize(size_t(Tctx) * Q);
    for (size_t i = 0; i < ctxK[l].size(); ++i) {
      ctxK[l][i] = f32_to_half(kn[i]);
      ctxV[l][i] = f32_to_half(vraw[i]);
    }
  }

  // 5-layer draft block backbone.
  std::vector<float> x = emb;
  for (uint32_t l = 0; l < L; ++l) {
    const auto &HL = d.layersHost_[l];
    std::vector<float> xn, qkv, qn, kn, att, o, tmp, gu, act, down, h2, g, u;
    rmsnorm_rows(x.data(), HL.inNorm, T, H, d.eps_, xn);
    linear_i8(HL.qkv, xn.data(), T, H, qkv);
    std::vector<float> qraw(size_t(T) * Q), kraw(size_t(T) * Q), vraw(size_t(T) * Q);
    for (uint32_t t = 0; t < T; ++t) {
      std::memcpy(&qraw[size_t(t) * Q], &qkv[size_t(t) * 3u * Q], Q * 4u);
      std::memcpy(&kraw[size_t(t) * Q], &qkv[size_t(t) * 3u * Q + Q], Q * 4u);
      std::memcpy(&vraw[size_t(t) * Q], &qkv[size_t(t) * 3u * Q + 2u * Q], Q * 4u);
    }
    qn = qheadnorm(qraw, T, Q, headsN, HL.qNorm);
    kn = qheadnorm(kraw, T, Q, headsN, HL.kNorm);
    rope_head(qn, T, Q, headsN, Tctx, d.theta_);
    rope_head(kn, T, Q, headsN, Tctx, d.theta_);
    // Block K/V written FP16 into the draft KV cache, then attention reads context + block.
    std::vector<uint16_t> bk(size_t(T) * Q), bv(size_t(T) * Q);
    for (size_t i = 0; i < qn.size(); ++i) {
      bk[i] = f32_to_half(kn[i]);
      bv[i] = f32_to_half(vraw[i]);
    }
    att.assign(size_t(T) * Q, 0.0f);
    const size_t nPos = size_t(Tctx) + T;
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t h = 0; h < headsN; ++h) {
        const float *q = &qn[size_t(t) * Q + size_t(h) * hd];
        std::vector<float> sc(nPos);
        float mx = -1e30f;
        for (size_t pos = 0; pos < nPos; ++pos) {
          const uint16_t *kp = pos < Tctx ? &ctxK[l][pos * Q + size_t(h) * hd]
                                          : &bk[(pos - Tctx) * Q + size_t(h) * hd];
          float s = 0.0f;
          for (uint32_t dd = 0; dd < hd; ++dd) s += q[dd] * half_to_f32(kp[dd]);
          s *= 1.0f / std::sqrt(128.0f);
          sc[pos] = s;
          mx = std::max(mx, s);
        }
        float lsum = 0.0f;
        std::vector<float> acc(hd, 0.0f);
        for (size_t pos = 0; pos < nPos; ++pos) {
          float w = std::exp(sc[pos] - mx);
          lsum += w;
          const uint16_t *vp = pos < Tctx ? &ctxV[l][pos * Q + size_t(h) * hd]
                                          : &bv[(pos - Tctx) * Q + size_t(h) * hd];
          for (uint32_t dd = 0; dd < hd; ++dd) acc[dd] += w * half_to_f32(vp[dd]);
        }
        for (uint32_t dd = 0; dd < hd; ++dd)
          att[size_t(t) * Q + size_t(h) * hd + dd] = acc[dd] / lsum;
      }
    }
    linear_i8(HL.o, att.data(), T, Q, o);
    for (size_t i = 0; i < x.size(); ++i) x[i] += o[i];
    rmsnorm_rows(x.data(), HL.postNorm, T, H, d.eps_, h2);
    linear_i8(HL.gateUp, h2.data(), T, H, gu);
    act.resize(size_t(T) * F);
    for (uint32_t t = 0; t < T; ++t) {
      for (uint32_t i = 0; i < F; ++i) {
        float gv = gu[size_t(t) * 2u * F + i];
        float uv = gu[size_t(t) * 2u * F + F + i];
        float sg = gv / (1.0f + std::exp(-gv));
        act[size_t(t) * F + i] = sg * uv;
      }
    }
    linear_i8(HL.down, act.data(), T, F, down);
    for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
  }
  std::vector<float> hid;
  rmsnorm_rows(x.data(), d.finalNormHost_, T, H, d.eps_, hid);

  // Argmax test (vocab=17, stride=20, tie -> lower index).
  uint32_t ids[2] = {0, 0};
  for (uint32_t r = 0; r < 2; ++r) {
    float best = -3.402823466e38f;
    uint32_t bi = 0;
    for (uint32_t i = 0; i < 17; ++i) {
      float v = logits[size_t(r) * 20 + i];
      if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    ids[r] = bi;
  }

  std::ofstream out(argv[3], std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot open outputs");
  for (uint32_t l = 0; l < L; ++l) {
    out.write(reinterpret_cast<const char *>(ctxK[l].data()), std::streamsize(ctxK[l].size() * 2u));
    out.write(reinterpret_cast<const char *>(ctxV[l].data()), std::streamsize(ctxV[l].size() * 2u));
  }
  out.write(reinterpret_cast<const char *>(hid.data()), std::streamsize(hid.size() * 4u));
  out.write(reinterpret_cast<const char *>(ids), 8);
  out.flush();
  if (!out) throw std::runtime_error("write failed");
  std::printf("DFLASH_CPU_OK\n");
  return 0;
} catch (const std::exception &e) {
  std::fprintf(stderr, "DFLASH_CPU_ERROR: %s\n", e.what());
  return 1;
}
