// ============================================================================
// VERSION 3 : MULTIPLICATION VECTORIELLE SSE
// ============================================================================
// Utilise les intrinsics SSE pour traiter 4 floats simultanément
// Supporte les blocs de taille 4, 8 et 16
// Intrinsics utilisés : _mm_load_ps, _mm_store_ps, _mm_set1_ps, 
//                       _mm_add_ps, _mm_mul_ps

#include <stddef.h>
#include <xmmintrin.h>  // SSE intrinsics

void sse_mul(float *A, float *B, float *res, size_t dim, int block_size) {
  // Initialisation
  for (size_t i = 0; i < dim * dim; i++) {
    res[i] = 0.0f;
  }
  
  for (size_t k = 0; k < dim; k++) {
    for (size_t i = 0; i < dim; i++) {
      // _mm_set1_ps : charge A[i,k] dans les 4 positions du registre
      __m128 a_ik = _mm_set1_ps(A[i * dim + k]);
      
      for (size_t j = 0; j < dim; j += block_size) {
        // Bloc de 4 floats
        if (block_size >= 4) {
          __m128 b1 = _mm_load_ps(&B[k * dim + j]);       // Charge 4 floats de B
          __m128 c1 = _mm_load_ps(&res[i * dim + j]);     // Charge 4 floats de C
          c1 = _mm_add_ps(c1, _mm_mul_ps(a_ik, b1));      // C += A * B (4 ops)
          _mm_store_ps(&res[i * dim + j], c1);            // Stocke le résultat
        }
        
        // Bloc de 8 floats (2 registres)
        if (block_size >= 8) {
          __m128 b2 = _mm_load_ps(&B[k * dim + j + 4]);
          __m128 c2 = _mm_load_ps(&res[i * dim + j + 4]);
          c2 = _mm_add_ps(c2, _mm_mul_ps(a_ik, b2));
          _mm_store_ps(&res[i * dim + j + 4], c2);
        }
        
        // Bloc de 16 floats (4 registres)
        if (block_size >= 16) {
          __m128 b3 = _mm_load_ps(&B[k * dim + j + 8]);
          __m128 c3 = _mm_load_ps(&res[i * dim + j + 8]);
          c3 = _mm_add_ps(c3, _mm_mul_ps(a_ik, b3));
          _mm_store_ps(&res[i * dim + j + 8], c3);
          
          __m128 b4 = _mm_load_ps(&B[k * dim + j + 12]);
          __m128 c4 = _mm_load_ps(&res[i * dim + j + 12]);
          c4 = _mm_add_ps(c4, _mm_mul_ps(a_ik, b4));
          _mm_store_ps(&res[i * dim + j + 12], c4);
        }
      }
    }
  }
}
