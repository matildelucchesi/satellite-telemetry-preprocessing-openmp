// Switch for the "with vs without vectorization" experiment.
//
// With -fopenmp, a "#pragma omp simd" loop is vectorized even when automatic vectorization is
// turned off with -fno-tree-vectorize. So every explicit SIMD request in the code goes through
// these macros, and the comparison build (CMake option -DENABLE_SIMD=OFF) defines DISABLE_SIMD:
// the macros become empty and no loop is vectorized at all.
//
//   OMP_SIMD                      -> #pragma omp simd
//   OMP_SIMD_REDUCTION(+ : s)     -> #pragma omp simd reduction(+ : s)
//   OMP_SIMD_WITH(clauses)        -> #pragma omp simd clauses   (several clauses in one directive)
#pragma once

#define SIMD_PRAGMA_STRING(x) #x

#ifdef DISABLE_SIMD
#define OMP_SIMD
#define OMP_SIMD_REDUCTION(...)
#define OMP_SIMD_WITH(...)
#else
#define OMP_SIMD _Pragma("omp simd")
#define OMP_SIMD_REDUCTION(...) _Pragma(SIMD_PRAGMA_STRING(omp simd reduction(__VA_ARGS__)))
#define OMP_SIMD_WITH(...) _Pragma(SIMD_PRAGMA_STRING(omp simd __VA_ARGS__))
#endif
