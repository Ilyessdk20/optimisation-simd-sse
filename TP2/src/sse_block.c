
// VERSION 4 (BONUS) : MULTIPLICATION VECTORIELLE PAR BLOCS

// Combine vectorisation SSE et tiling (découpage en blocs)
// Améliore la localité cache L1/L2 en travaillant sur des sous-blocs carrés

#include <stddef.h>
#include <xmmintrin.h>  // SSE intrinsics

#define BLOCK_SIZE 64

void sse_block_mul(float *A, float *B, float *res, size_t dim) {
  // Initialisation
  for (size_t i = 0; i < dim * dim; i++) {
    res[i] = 0.0f;
  }
  
  // Boucles par blocs carrés
  for (size_t kk = 0; kk < dim; kk += BLOCK_SIZE) {
    for (size_t ii = 0; ii < dim; ii += BLOCK_SIZE) {
      for (size_t jj = 0; jj < dim; jj += BLOCK_SIZE) {
        
        // Multiplication d'un bloc avec vectorisation SSE
        for (size_t k = kk; k < kk + BLOCK_SIZE && k < dim; k++) {
          for (size_t i = ii; i < ii + BLOCK_SIZE && i < dim; i++) {
            __m128 a_ik = _mm_set1_ps(A[i * dim + k]);
            
            for (size_t j = jj; j < jj + BLOCK_SIZE && j < dim; j += 4) {
              __m128 b = _mm_load_ps(&B[k * dim + j]);
              __m128 c = _mm_load_ps(&res[i * dim + j]);
              c = _mm_add_ps(c, _mm_mul_ps(a_ik, b));
              _mm_store_ps(&res[i * dim + j], c);
            }
          }
        }
      }
    }
  }
}
