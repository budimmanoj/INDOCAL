// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Iterative linear solvers (CG / Jacobi-PCG). Extension to upstream Cramer.

#include "iterative.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace indocal {

namespace {

template <typename T>
using Raw = std::vector<T>;

template <typename T>
struct is_complex_t : std::false_type {};
template <typename U>
struct is_complex_t<std::complex<U>> : std::true_type {};

// Accumulator type for inner products (double precision for float input).
template <typename T>
using Acc = typename std::conditional<is_complex_t<T>::value,
                                      std::complex<double>, double>::type;

template <typename T>
T conj_of(const T& v) {
    if constexpr (is_complex_t<T>::value) {
        return std::conj(v);
    } else {
        return v;
    }
}

template <typename T>
bool finite_value(const T& v) {
    if constexpr (is_complex_t<T>::value) {
        return std::isfinite(v.real()) && std::isfinite(v.imag());
    } else {
        return std::isfinite(v);
    }
}

template <typename T>
double real_part(const T& v) {
    if constexpr (is_complex_t<T>::value) {
        return static_cast<double>(v.real());
    } else {
        return static_cast<double>(v);
    }
}

// Iteration kernels work on plain std::vector<T> so that the inner loops do
// not go through the out-of-line Vector::operator[]. The matrix is read
// through Matrix::operator() (its storage is private), without copying it.

// out = A * in
template <typename T>
void matvec(const Matrix<T>& A, const Raw<T>& in, Raw<T>& out) {
    const std::size_t n = A.get_rows();
    for (std::size_t i = 0; i < n; ++i) {
        T sum = T(0);
        for (std::size_t j = 0; j < n; ++j) {
            sum += A(i, j) * in[j];
        }
        out[i] = sum;
    }
}

template <typename T>
void matvec(const SparseMatrix<T>& A, const Raw<T>& in, Raw<T>& out) {
    A.multiply(in, out);
}

// Uniform accessors so that run_cg works for dense and sparse matrices.
template <typename T>
std::size_t rows_of(const Matrix<T>& A) { return A.get_rows(); }
template <typename T>
std::size_t rows_of(const SparseMatrix<T>& A) { return A.rows(); }
template <typename T>
bool square_of(const Matrix<T>& A) { return A.is_square(); }
template <typename T>
bool square_of(const SparseMatrix<T>& A) { return A.is_square(); }

// Conjugated inner product sum conj(a_i) * b_i, accumulated in double.
template <typename T>
Acc<T> dotc(const Raw<T>& a, const Raw<T>& b) {
    Acc<T> s = Acc<T>(0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += static_cast<Acc<T>>(conj_of(a[i])) * static_cast<Acc<T>>(b[i]);
    }
    return s;
}

template <typename T>
real_type_t<T> norm2(const Raw<T>& a) {
    return static_cast<real_type_t<T>>(std::sqrt(real_part(dotc(a, a))));
}

template <typename T>
Raw<T> to_raw(const Vector<T>& v) {
    Raw<T> r(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) r[i] = v[i];
    return r;
}

template <typename T>
Vector<T> to_vector(const Raw<T>& r) {
    Vector<T> v(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) v[i] = r[i];
    return v;
}

// ||b|| below the smallest normal number is treated as zero, because a
// relative residual with such a denominator carries no information.
template <typename R>
bool is_negligible(R norm) {
    return !(norm >= std::numeric_limits<R>::min());
}

template <typename T>
void require_symmetric(const Matrix<T>& A) {
    const std::size_t n = A.get_rows();
    using R = real_type_t<T>;
    const R eps = R(64) * std::numeric_limits<R>::epsilon();
    for (std::size_t i = 0; i < n; ++i) {
        if (!finite_value(A(i, i))) {
            throw std::invalid_argument("Matrix has a non-finite diagonal entry.");
        }
        if (!(std::abs(A(i, i) - conj_of(A(i, i))) <= eps * std::abs(A(i, i)))) {
            throw std::invalid_argument(
                "Matrix must be symmetric/Hermitian: complex diagonal entry.");
        }
        for (std::size_t j = i + 1; j < n; ++j) {
            const T a = A(i, j);
            const T c = conj_of(A(j, i));  // Hermitian: A_ij == conj(A_ji)
            if (!(std::abs(a - c) <= eps * std::max(std::abs(a), std::abs(c)))) {
                throw std::invalid_argument(
                    "Matrix must be symmetric (Hermitian for complex types) "
                    "for the Conjugate Gradient method.");
            }
        }
    }
}

// Sparse symmetric/Hermitian check: every stored entry (i, j) must equal
// conj(A(j, i)), where a missing (j, i) counts as zero. O(nnz log(row length)).
template <typename T>
void require_symmetric(const SparseMatrix<T>& A) {
    using R = real_type_t<T>;
    const R eps = R(64) * std::numeric_limits<R>::epsilon();
    const auto& rp = A.row_pointers();
    const auto& ci = A.column_indices();
    const auto& v = A.stored_values();
    for (std::size_t i = 0; i < A.rows(); ++i) {
        for (std::size_t k = rp[i]; k < rp[i + 1]; ++k) {
            const std::size_t j = ci[k];
            const T a = v[k];
            if (!finite_value(a)) {
                throw std::invalid_argument("Matrix has a non-finite entry.");
            }
            const T c = conj_of(A.at(j, i));
            if (!(std::abs(a - c) <= eps * std::max(std::abs(a), std::abs(c)))) {
                throw std::invalid_argument(
                    "Matrix must be symmetric (Hermitian for complex types) "
                    "for the Conjugate Gradient method.");
            }
        }
    }
}

template <typename T, typename MatrixT>
IterativeResult<T> run_cg(const MatrixT& A, const Vector<T>& b,
                          const JacobiPreconditioner<T>* M,
                          const IterativeOptions<T>& opt) {
    using R = real_type_t<T>;
    static_assert(std::is_floating_point<R>::value,
                  "CG supports float/double and their std::complex forms.");

    if (!square_of(A)) {
        throw std::invalid_argument("Matrix must be square.");
    }
    const std::size_t n = rows_of(A);
    if (n == 0) {
        throw std::invalid_argument("Matrix must not be empty.");
    }
    if (b.size() != n) {
        throw std::invalid_argument(
            "Matrix and right-hand side dimensions must agree.");
    }
    if (!(std::isfinite(opt.tolerance) && opt.tolerance > R(0))) {
        throw std::invalid_argument("Tolerance must be finite and positive.");
    }
    if (opt.initial_guess.size() != 0 && opt.initial_guess.size() != n) {
        throw std::invalid_argument("Initial guess must have size n (or be empty).");
    }
    if (M != nullptr && M->size() != n) {
        throw std::invalid_argument("Preconditioner dimension must equal n.");
    }
    if (opt.check_symmetry) {
        require_symmetric(A);
    }

    const std::size_t max_iter =
        opt.max_iterations != 0 ? opt.max_iterations
                                : std::max<std::size_t>(10 * n, 100);

    IterativeResult<T> res;
    const Raw<T> rhs = to_raw(b);
    const R bnorm = norm2(rhs);

    // Zero (or negligible) right-hand side: the solution is x = 0.
    if (is_negligible(bnorm) && std::isfinite(bnorm)) {
        res.x = Vector<T>(n, T(0));
        res.status = SolverStatus::Converged;
        res.absolute_residual = bnorm;
        res.relative_residual = bnorm;
        if (opt.record_history) res.history.push_back(bnorm);
        return res;
    }

    Raw<T> x(n, T(0)), r(n), z(n), p(n), Ap(n);
    if (opt.initial_guess.size() == n) x = to_raw(opt.initial_guess);

    auto true_residual = [&]() {
        matvec(A, x, Ap);
        for (std::size_t i = 0; i < n; ++i) r[i] = rhs[i] - Ap[i];
        return norm2(r);
    };
    auto precondition = [&]() {
        if (M != nullptr) {
            M->apply(r, z);
        } else {
            z = r;
        }
    };

    const R target = opt.tolerance * bnorm;
    R rnorm = true_residual();
    bool r_is_true = true;
    double rz = 0.0;
    std::size_t iters = 0;
    SolverStatus status = SolverStatus::MaxIterations;
    if (opt.record_history) res.history.push_back(rnorm);

    auto restart = [&]() {
        precondition();
        p = z;
        rz = real_part(dotc(r, z));
    };
    restart();

    if (!std::isfinite(rnorm) || !std::isfinite(bnorm)) {
        status = SolverStatus::Breakdown;
    } else {
        while (true) {
            if (rnorm <= target) {
                if (r_is_true) {
                    status = SolverStatus::Converged;
                    break;
                }
                // The recurrence residual claims convergence; confirm it
                // against b - A x, which does not accumulate rounding drift.
                rnorm = true_residual();
                r_is_true = true;
                if (opt.record_history) res.history.back() = rnorm;
                if (rnorm <= target) {
                    status = SolverStatus::Converged;
                    break;
                }
                restart();  // drift detected: continue from the true residual
            }
            if (iters >= max_iter) {
                status = SolverStatus::MaxIterations;
                break;
            }

            matvec(A, p, Ap);
            const double pAp = real_part(dotc(p, Ap));
            if (!(pAp > 0.0) || !std::isfinite(pAp)) {
                status = SolverStatus::Breakdown;  // A not SPD (or NaN/Inf)
                break;
            }
            const R alpha = static_cast<R>(rz / pAp);
            for (std::size_t i = 0; i < n; ++i) {
                x[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
            }
            rnorm = norm2(r);
            r_is_true = false;
            ++iters;
            if (opt.record_history) res.history.push_back(rnorm);
            if (!std::isfinite(rnorm)) {
                status = SolverStatus::Breakdown;
                break;
            }

            precondition();
            const double rz_new = real_part(dotc(r, z));
            if (!(rz_new >= 0.0) || !std::isfinite(rz_new)) {
                status = SolverStatus::Breakdown;
                break;
            }
            const R beta = static_cast<R>(rz_new / rz);
            for (std::size_t i = 0; i < n; ++i) p[i] = z[i] + beta * p[i];
            rz = rz_new;
        }

        if (!r_is_true) {  // report the true residual for MaxIter/Breakdown
            rnorm = true_residual();
            if (opt.record_history) res.history.back() = rnorm;
        }
    }

    res.x = to_vector(x);
    res.status = status;
    res.iterations = iters;
    res.absolute_residual = rnorm;
    res.relative_residual = rnorm / bnorm;
    return res;
}

}  // namespace

std::string to_string(SolverStatus status) {
    switch (status) {
        case SolverStatus::Converged:
            return "converged";
        case SolverStatus::MaxIterations:
            return "max_iterations";
        case SolverStatus::Breakdown:
            return "breakdown";
    }
    return "unknown";
}

template <typename T>
IterativeOptions<T>::IterativeOptions()
    : tolerance(std::sqrt(std::numeric_limits<real_type_t<T>>::epsilon())) {}

template <typename T>
JacobiPreconditioner<T>::JacobiPreconditioner(const Matrix<T>& A) {
    if (!A.is_square()) {
        throw std::invalid_argument(
            "Jacobi preconditioner requires a square matrix.");
    }
    std::vector<T> diag(A.get_rows());
    for (std::size_t i = 0; i < diag.size(); ++i) diag[i] = A(i, i);
    init(diag);
}

template <typename T>
JacobiPreconditioner<T>::JacobiPreconditioner(const SparseMatrix<T>& A) {
    if (!A.is_square()) {
        throw std::invalid_argument(
            "Jacobi preconditioner requires a square matrix.");
    }
    init(A.diagonal());
}

template <typename T>
void JacobiPreconditioner<T>::init(const std::vector<T>& diag) {
    const std::size_t n = diag.size();
    if (n == 0) {
        throw std::invalid_argument(
            "Jacobi preconditioner requires a non-empty matrix.");
    }
    inv_diag.resize(n);
    using R = real_type_t<T>;
    for (std::size_t i = 0; i < n; ++i) {
        const T d = diag[i];
        const R dr = static_cast<R>(real_part(d));
        const bool real_ok =
            std::abs(d - conj_of(d)) <= R(64) * std::numeric_limits<R>::epsilon() * std::abs(d);
        if (!(finite_value(d) && real_ok && dr > R(0))) {
            throw std::invalid_argument(
                "Jacobi preconditioner requires strictly positive, real, "
                "finite diagonal entries (diagonal entry " +
                std::to_string(i) + " is not).");
        }
        inv_diag[i] = R(1) / dr;
    }
}

template <typename T>
void JacobiPreconditioner<T>::apply(const std::vector<T>& r,
                                    std::vector<T>& z) const {
    if (r.size() != inv_diag.size()) {
        throw std::invalid_argument("Vector size does not match preconditioner.");
    }
    z.resize(r.size());
    for (std::size_t i = 0; i < r.size(); ++i) z[i] = inv_diag[i] * r[i];
}

template <typename T>
IterativeResult<T> cg_solve(const Matrix<T>& A, const Vector<T>& b,
                            const IterativeOptions<T>& options) {
    return run_cg<T, Matrix<T>>(A, b, nullptr, options);
}

template <typename T>
IterativeResult<T> pcg_solve(const Matrix<T>& A, const Vector<T>& b,
                             const JacobiPreconditioner<T>& M,
                             const IterativeOptions<T>& options) {
    return run_cg<T, Matrix<T>>(A, b, &M, options);
}

template <typename T>
IterativeResult<T> cg_solve(const SparseMatrix<T>& A, const Vector<T>& b,
                            const IterativeOptions<T>& options) {
    return run_cg<T, SparseMatrix<T>>(A, b, nullptr, options);
}

template <typename T>
IterativeResult<T> pcg_solve(const SparseMatrix<T>& A, const Vector<T>& b,
                             const JacobiPreconditioner<T>& M,
                             const IterativeOptions<T>& options) {
    return run_cg<T, SparseMatrix<T>>(A, b, &M, options);
}

template <typename T>
real_type_t<T> residual_norm(const SparseMatrix<T>& A, const Vector<T>& x,
                             const Vector<T>& b) {
    if (A.cols() != x.size() || A.rows() != b.size()) {
        throw std::invalid_argument(
            "Dimensions of A, x and b are inconsistent.");
    }
    Raw<T> ax;
    A.multiply(to_raw(x), ax);
    const Raw<T> br = to_raw(b);
    for (std::size_t i = 0; i < ax.size(); ++i) ax[i] = br[i] - ax[i];
    return norm2(ax);
}

template <typename T>
real_type_t<T> relative_residual_norm(const SparseMatrix<T>& A,
                                      const Vector<T>& x, const Vector<T>& b) {
    const real_type_t<T> abs_res = residual_norm(A, x, b);
    const real_type_t<T> bnorm = norm2(to_raw(b));
    if (is_negligible(bnorm)) return abs_res;
    return abs_res / bnorm;
}

template <typename T>
real_type_t<T> residual_norm(const Matrix<T>& A, const Vector<T>& x,
                             const Vector<T>& b) {
    if (A.get_cols() != x.size() || A.get_rows() != b.size()) {
        throw std::invalid_argument(
            "Dimensions of A, x and b are inconsistent.");
    }
    Raw<T> xr = to_raw(x), br = to_raw(b), ax(b.size());
    for (std::size_t i = 0; i < A.get_rows(); ++i) {
        T sum = T(0);
        for (std::size_t j = 0; j < A.get_cols(); ++j) sum += A(i, j) * xr[j];
        ax[i] = br[i] - sum;
    }
    return norm2(ax);
}

template <typename T>
real_type_t<T> relative_residual_norm(const Matrix<T>& A, const Vector<T>& x,
                                      const Vector<T>& b) {
    const real_type_t<T> abs_res = residual_norm(A, x, b);
    const real_type_t<T> bnorm = norm2(to_raw(b));
    if (is_negligible(bnorm)) return abs_res;
    return abs_res / bnorm;
}

#define INDOCAL_INSTANTIATE_ITERATIVE(T)                                       \
    template struct IterativeOptions<T>;                                      \
    template struct IterativeResult<T>;                                       \
    template class JacobiPreconditioner<T>;                                   \
    template IterativeResult<T> cg_solve<T>(const Matrix<T>&, const Vector<T>&, \
                                            const IterativeOptions<T>&);      \
    template IterativeResult<T> pcg_solve<T>(                                 \
        const Matrix<T>&, const Vector<T>&, const JacobiPreconditioner<T>&,   \
        const IterativeOptions<T>&);                                          \
    template IterativeResult<T> cg_solve<T>(                                  \
        const SparseMatrix<T>&, const Vector<T>&, const IterativeOptions<T>&); \
    template IterativeResult<T> pcg_solve<T>(                                 \
        const SparseMatrix<T>&, const Vector<T>&,                             \
        const JacobiPreconditioner<T>&, const IterativeOptions<T>&);          \
    template real_type_t<T> residual_norm<T>(                                 \
        const SparseMatrix<T>&, const Vector<T>&, const Vector<T>&);          \
    template real_type_t<T> relative_residual_norm<T>(                        \
        const SparseMatrix<T>&, const Vector<T>&, const Vector<T>&);          \
    template real_type_t<T> residual_norm<T>(const Matrix<T>&,                \
                                             const Vector<T>&,                \
                                             const Vector<T>&);               \
    template real_type_t<T> relative_residual_norm<T>(                        \
        const Matrix<T>&, const Vector<T>&, const Vector<T>&);

INDOCAL_INSTANTIATE_ITERATIVE(float)
INDOCAL_INSTANTIATE_ITERATIVE(double)
INDOCAL_INSTANTIATE_ITERATIVE(std::complex<float>)
INDOCAL_INSTANTIATE_ITERATIVE(std::complex<double>)

#undef INDOCAL_INSTANTIATE_ITERATIVE

}  // namespace indocal
