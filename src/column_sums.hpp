// Reduction strategies compared on one kernel: the per-column sum  out[j] = sum over i of X(i, j).
//
// This is pass 1 of the column statistics, isolated so that the only thing that changes between
// variants is how the threads combine their partial results. (Min and max follow the same
// pattern, but OpenMP has no plain atomic min/max, so the comparison is done on sums.)
//
// Every function overwrites out[0..D-1]. Rows are shared among threads with
// omp for schedule(runtime) (choose with OMP_SCHEDULE).
#pragma once

#include "matrix.hpp"

// Sequential reference.
void colsum_seq(const Matrix& X, double* out);

// OpenMP array reduction: reduction(+ : out[:D]). The runtime gives each thread a private copy
// and combines the copies at the end (the version used by stats_two_pass_corrected_par).
void colsum_reduction(const Matrix& X, double* out);

// Manual reduction: each thread sums into its own local array, then adds it to the shared
// result inside a critical section (one thread at a time, D additions each).
void colsum_local_critical(const Matrix& X, double* out);

// Same local arrays, but combined with one atomic addition per element (no lock; threads can
// add to different columns at the same time).
void colsum_local_atomic(const Matrix& X, double* out);

// Lock granularity: the same local arrays, combined with explicit OpenMP locks (omp_lock_t).
//   lock_coarse  ONE lock protects the whole result: a thread adds its D values while holding it
//                (same behaviour as the critical section above, written with a lock)
//   lock_fine    one lock PER COLUMN: a thread locks only the column it is adding to, so threads
//                can combine different columns at the same time. Each thread starts from a
//                different column (rotated by thread number) so they do not queue on column 0.
//   lock_every   one lock per column, taken for EVERY addition in the main loop (fine-grained and
//                frequent: N * D lock/unlock pairs, like atomic_every but with locks)
// Each lock sits in its own 64-byte cache line, so false sharing between locks does not mix
// with the cost of locking.
void colsum_lock_coarse(const Matrix& X, double* out);
void colsum_lock_fine(const Matrix& X, double* out);
void colsum_lock_every(const Matrix& X, double* out);

// Deliberately slow: every single addition in the main loop is atomic on the shared result.
// N * D atomic operations on D shared values -> heavy contention.
void colsum_atomic_every(const Matrix& X, double* out);

// Partial sums kept in ONE shared array, written directly in the main loop, with three layouts:
//   interleaved  partial[j * T + t]   accumulators of different threads side by side
//                                     -> every cache line is shared: worst false sharing
//   packed       partial[t * D + j]   one block of D per thread, blocks back to back
//                                     -> only the cache line at each block boundary is shared
//   padded       partial[t * S + j]   S = D rounded up to a multiple of 8 doubles (64 bytes),
//                                     array aligned to 64 bytes -> no line is shared
// The blocks are added together at the end.
void colsum_shared_interleaved(const Matrix& X, double* out);
void colsum_shared_packed(const Matrix& X, double* out);
void colsum_shared_padded(const Matrix& X, double* out);
