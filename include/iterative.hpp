// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Iterative linear solvers (Conjugate Gradient, Jacobi-preconditioned CG) and
// residual diagnostics. This file is an extension to the upstream Cramer
// library and is not part of the original code base.

#pragma once

#include <complex>
#include <cstddef>
#include <string>
#include <vector>

#include "matrix.hpp"
#include "sparse_matrix.hpp"
#include "vector.hpp"

namespace indocal {

/** Underlying real type: T for float/double, U for std::complex<U>. */
template <typename T>
struct real_type {
    using type = T;
};
template <typename U>
struct real_type<std::complex<U>> {
    using type = U;
};
template <typename T>
using real_type_t = typename real_type<T>::type;

/**
 * @brief Outcome of an iterative solve.
 */
enum class SolverStatus {
    Converged,      /**< The residual criterion was met. */
    MaxIterations,  /**< The iteration limit was reached first. */
    Breakdown       /**< A non-finite value appeared, or p^T A p <= 0 (A is not
                       symmetric positive definite). */
};

/**
 * @brief Human-readable name of a SolverStatus.
 */
std::string to_string(SolverStatus status);

/**
 * @brief Options shared by cg_solve() and pcg_solve().
 *
 * Convergence criterion (Euclidean norms):
 *
 *     ||b - A x_k||_2  <=  tolerance * ||b||_2
 *
 * The criterion is always confirmed against the explicitly recomputed residual
 * b - A x_k, not only the cheap recurrence residual, because the two drift
 * apart in finite precision.
 */
template <typename T>
struct IterativeOptions {
    /** Relative residual tolerance; must be finite and > 0. The default is
     *  sqrt(machine epsilon) of T. */
    real_type_t<T> tolerance;

    /** Iteration limit. 0 selects the default of max(10 * n, 100). */
    std::size_t max_iterations = 0;

    /** Starting vector. Empty (size 0) means the zero vector; otherwise it
     *  must have size n. */
    Vector<T> initial_guess;

    /** Record ||r_k||_2 for every iteration in IterativeResult::history. */
    bool record_history = true;

    /** Verify (to a tight tolerance) that A is symmetric before iterating.
     *  Costs O(n^2), i.e. about one matrix-vector product. */
    bool check_symmetry = true;

    IterativeOptions();
};

/**
 * @brief Result and diagnostics of an iterative solve.
 */
template <typename T>
struct IterativeResult {
    Vector<T> x;                 /**< Computed solution (best iterate). */
    SolverStatus status = SolverStatus::MaxIterations; /**< Why the solver stopped. */
    std::size_t iterations = 0;  /**< Iterations performed. */
    real_type_t<T> absolute_residual = 0; /**< ||b - A x||_2 (explicitly recomputed). */
    real_type_t<T> relative_residual = 0; /**< ||b - A x||_2 / ||b||_2; equals the
                                      absolute residual when ||b|| == 0. */
    std::vector<real_type_t<T>> history; /**< ||r_k||_2 for k = 0..iterations (the
                                      last entry is the true residual). */

    bool converged() const { return status == SolverStatus::Converged; }
};

/**
 * @brief Jacobi (diagonal) preconditioner M = diag(A).
 *
 * Applying it computes z = M^{-1} r, i.e. z_i = r_i / A_ii. For a symmetric
 * positive-definite A every diagonal entry is strictly positive, so entries
 * that are zero, negative or non-finite are rejected.
 */
template <typename T>
class JacobiPreconditioner {
   public:
    /**
     * @param A Square matrix whose diagonal is used.
     * @throws std::invalid_argument If A is not square, is empty, or has a
     * diagonal entry that is not finite and strictly positive.
     */
    explicit JacobiPreconditioner(const Matrix<T>& A);

    /** Same for a sparse matrix; a diagonal entry that is not stored counts as
     *  zero and is rejected. */
    explicit JacobiPreconditioner(const SparseMatrix<T>& A);

    /** Dimension n of the (square) matrix this was built from. */
    std::size_t size() const { return inv_diag.size(); }

    /** The reciprocals 1 / A_ii. */
    const std::vector<real_type_t<T>>& inverse_diagonal() const { return inv_diag; }

    /** z = M^{-1} r; z is resized if needed. */
    void apply(const std::vector<T>& r, std::vector<T>& z) const;

   private:
    void init(const std::vector<T>& diagonal);
    std::vector<real_type_t<T>> inv_diag;
};

/**
 * @brief Conjugate Gradient for A x = b, A symmetric positive definite.
 *
 * Mathematical assumptions: A must be symmetric (real types) or Hermitian
 * (std::complex types) and positive definite. Symmetry/Hermitian-ness is
 * checked (see IterativeOptions::check_symmetry); positive definiteness cannot
 * be checked cheaply and is detected only through breakdown
 * (Re p^H A p <= 0), which is not guaranteed for an indefinite A.
 * float, double, std::complex<float> and std::complex<double> are supported;
 * norms and inner products use the conjugate (p^H q = sum conj(p_i) q_i).
 *
 * A zero right-hand side returns x = 0 immediately with status Converged.
 *
 * @throws std::invalid_argument If A is not square, dimensions disagree, A is
 * not symmetric (when checked), or the options are invalid.
 */
template <typename T>
IterativeResult<T> cg_solve(const Matrix<T>& A, const Vector<T>& b,
                            const IterativeOptions<T>& options =
                                IterativeOptions<T>());

/**
 * @brief Preconditioned CG with a Jacobi preconditioner.
 *
 * Same assumptions and behaviour as cg_solve(); the preconditioner must have
 * been built from a matrix of the same dimension.
 *
 * @throws std::invalid_argument As cg_solve(), or if M.size() != n.
 */
template <typename T>
IterativeResult<T> pcg_solve(const Matrix<T>& A, const Vector<T>& b,
                             const JacobiPreconditioner<T>& M,
                             const IterativeOptions<T>& options =
                                 IterativeOptions<T>());

/**
 * @brief CG for a sparse matrix (CSR). Identical algorithm, options, result
 * and error behaviour as the dense overload; each iteration costs O(nnz)
 * instead of O(n^2), and no dense copy is made.
 */
template <typename T>
IterativeResult<T> cg_solve(const SparseMatrix<T>& A, const Vector<T>& b,
                            const IterativeOptions<T>& options =
                                IterativeOptions<T>());

/** Jacobi-preconditioned CG for a sparse matrix (CSR). */
template <typename T>
IterativeResult<T> pcg_solve(const SparseMatrix<T>& A, const Vector<T>& b,
                             const JacobiPreconditioner<T>& M,
                             const IterativeOptions<T>& options =
                                 IterativeOptions<T>());

/** Absolute residual ||b - A x||_2 for a sparse A. */
template <typename T>
real_type_t<T> residual_norm(const SparseMatrix<T>& A, const Vector<T>& x,
                             const Vector<T>& b);

/** Relative residual for a sparse A (see the dense overload). */
template <typename T>
real_type_t<T> relative_residual_norm(const SparseMatrix<T>& A,
                                      const Vector<T>& x, const Vector<T>& b);

/**
 * @brief Absolute residual ||b - A x||_2.
 * @throws std::invalid_argument On dimension mismatch.
 */
template <typename T>
real_type_t<T> residual_norm(const Matrix<T>& A, const Vector<T>& x, const Vector<T>& b);

/**
 * @brief Relative residual ||b - A x||_2 / ||b||_2.
 *
 * If ||b||_2 is zero or smaller than the smallest normal number of T the
 * ratio is meaningless, so the absolute residual is returned instead.
 * @throws std::invalid_argument On dimension mismatch.
 */
template <typename T>
real_type_t<T> relative_residual_norm(const Matrix<T>& A, const Vector<T>& x,
                                      const Vector<T>& b);

}  // namespace indocal
