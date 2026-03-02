
// VERSION 1 : MULTIPLICATION NAIVE

// Algorithme classique : C[i,j] = somme(A[i,k] * B[k,j])
// Accède à B par colonne (non optimal pour le cache)

#include <stddef.h>

void naive_mul(float *A, float *B, float *res, size_t dim) {
  for (size_t i = 0; i < dim; i++) {
    for (size_t j = 0; j < dim; j++) {
      float sum = 0.0f;
      for (size_t k = 0; k < dim; k++) {
        sum += A[i * dim + k] * B[k * dim + j];
      }
      res[i * dim + j] = sum;
    }
  }
}
