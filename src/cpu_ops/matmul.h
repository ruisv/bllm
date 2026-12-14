// f32 matrix product for the CPU kernels in plugin.cc: C[m,n] = A[m,k] * B[k,n].
//
// Rows are strided (in bytes), elements inside a row are contiguous — the layout hbDNN
// hands a CPU kernel. No SDK headers, so tests/test_cpu_ops.cc can build it alone.
#pragma once

#include <arm_neon.h>

#include <cstddef>
#include <type_traits>

namespace bllm {
namespace cpu_ops {

inline const float* rowAt(const float* p, size_t stride, size_t i) {
  return reinterpret_cast<const float*>(reinterpret_cast<const char*>(p) + i * stride);
}
inline float* rowAt(float* p, size_t stride, size_t i) {
  return reinterpret_cast<float*>(reinterpret_cast<char*>(p) + i * stride);
}

// One block of the product: ROWS rows by VECS * 4 columns. The accumulators stay in
// registers for the whole of k (4 x 16 uses 16 of the 32, plus the B row and A elements).
template <int ROWS, int VECS>
inline void matmulBlock(const float* a, size_t sa, const float* b, size_t sb, float* c, size_t sc,
                        size_t k) {
  float32x4_t acc[ROWS][VECS];
  for (auto& row : acc)
    for (auto& v : row) v = vdupq_n_f32(0.0f);

  size_t p = 0;
  for (; p + 4 <= k; p += 4) {
    float32x4_t av[ROWS];
    for (int i = 0; i < ROWS; ++i) av[i] = vld1q_f32(rowAt(a, sa, i) + p);
    const auto step = [&](size_t q, auto lane) {
      float32x4_t bv[VECS];
      for (int j = 0; j < VECS; ++j) bv[j] = vld1q_f32(rowAt(b, sb, q) + 4 * j);
      for (int i = 0; i < ROWS; ++i)
        for (int j = 0; j < VECS; ++j)
          acc[i][j] = vfmaq_laneq_f32(acc[i][j], bv[j], av[i], decltype(lane)::value);
    };
    step(p + 0, std::integral_constant<int, 0>{});
    step(p + 1, std::integral_constant<int, 1>{});
    step(p + 2, std::integral_constant<int, 2>{});
    step(p + 3, std::integral_constant<int, 3>{});
  }
  for (; p < k; ++p) {
    const float* bp = rowAt(b, sb, p);
    for (int i = 0; i < ROWS; ++i)
      for (int j = 0; j < VECS; ++j)
        acc[i][j] = vfmaq_n_f32(acc[i][j], vld1q_f32(bp + 4 * j), rowAt(a, sa, i)[p]);
  }
  for (int i = 0; i < ROWS; ++i)
    for (int j = 0; j < VECS; ++j) vst1q_f32(rowAt(c, sc, i) + 4 * j, acc[i][j]);
}

template <int VECS>
inline void matmulColumns(const float* a, size_t sa, const float* b, size_t sb, float* c,
                          size_t sc, size_t m, size_t k) {
  size_t i = 0;
  for (; i + 4 <= m; i += 4) matmulBlock<4, VECS>(rowAt(a, sa, i), sa, b, sb, rowAt(c, sc, i), sc, k);
  for (; i < m; ++i) matmulBlock<1, VECS>(rowAt(a, sa, i), sa, b, sb, rowAt(c, sc, i), sc, k);
}

inline void matmul(const float* a, size_t sa, const float* b, size_t sb, float* c, size_t sc,
                   size_t m, size_t k, size_t n) {
  size_t j = 0;
  for (; j + 16 <= n; j += 16) matmulColumns<4>(a, sa, b + j, sb, c + j, sc, m, k);
  for (; j + 4 <= n; j += 4) matmulColumns<1>(a, sa, b + j, sb, c + j, sc, m, k);
  for (; j < n; ++j)
    for (size_t i = 0; i < m; ++i) {
      float acc = 0.0f;
      for (size_t p = 0; p < k; ++p) acc += rowAt(a, sa, i)[p] * rowAt(b, sb, p)[j];
      rowAt(c, sc, i)[j] = acc;
    }
}

}  // namespace cpu_ops
}  // namespace bllm
