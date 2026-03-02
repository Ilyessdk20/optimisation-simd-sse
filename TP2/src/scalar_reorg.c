
// VERSION 2 : MULTIPLICATION SCALAIRE REORGANISEE

// Réorganise les boucles (k-i-j) pour accéder à B par lignes
// Améliore la localité spatiale et prépare la vectorisation

#include <stddef.h>

void scalar_reorg_mul(float *A, float *B, float *res, size_t dim) {
  // Initialisation de la matrice résultat à 0
  for (size_t i = 0; i < dim * dim; i++) {
    res[i] = 0.0f;
  }
  
  // Boucles réorganisées : k, i, j
  for (size_t k = 0; k < dim; k++) {
    for (size_t i = 0; i < dim; i++) {
      float a_ik = A[i * dim + k];
      for (size_t j = 0; j < dim; j++) {
        res[i * dim + j] += a_ik * B[k * dim + j];
      }
    }
  }
}
