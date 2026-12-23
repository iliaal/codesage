/* sqlite-vec with one more entry point: the distances its KNN scan computes,
 * from the same function and compiler flags, for vectors already in memory. */
#include "sqlite-vec.c"

void codesage_l2_distances(const float *rows, size_t count, size_t dims,
                           const float *query, float *out) {
  for (size_t i = 0; i < count; i++) {
    out[i] = distance_l2_sqr_float(rows + i * dims, query, &dims);
  }
}
