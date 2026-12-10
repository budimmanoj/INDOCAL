// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Deterministic symmetric positive-definite test systems. Every generator is
// a closed-form formula (no random numbers) so that validation/validate_cg.m
// reproduces exactly the same matrices. Header-only; test/benchmark use only.

#pragma once

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <random>

#include "matrix.hpp"
#include "sparse_matrix.hpp"
#include "vector.hpp"

namespace indocal {
namespace testing_support {

/** 1-D Laplacian tridiag(-1, 2, -1). SPD, cond ~ 4 n^2 / pi^2. */
template <typename T>
Matrix<T> laplacian_1d(std::size_t n) {
    Matrix<T> A(n, n, T(0));
    for (std::size_t i = 0; i < n; ++i) {
        A(i, i) = T(2);
        if (i > 0) A(i, i - 1) = T(-1);
        if (i + 1 < n) A(i, i + 1) = T(-1);
    }
    return A;
}

/** Dense strictly diagonally dominant: A_ij = 1/(1+|i-j|), A_ii = 1 + sum_j!=i
 *  A_ij. Symmetric, positive definite (Gershgorin), well conditioned. */
template <typename T>
Matrix<T> diag_dominant(std::size_t n) {
    Matrix<T> A(n, n, T(0));
    for (std::size_t i = 0; i < n; ++i) {
        double row = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const double d = (i > j) ? double(i - j) : double(j - i);
            const double v = 1.0 / (1.0 + d);
            A(i, j) = static_cast<T>(v);
            row += v;
        }
        A(i, i) = static_cast<T>(1.0 + row);
    }
    return A;
}

/** D * diag_dominant * D with D_i = 10^(span * i / (n-1)). Still SPD, but the
 *  rows have wildly different scales: the classic case for Jacobi. */
template <typename T>
Matrix<T> badly_scaled(std::size_t n, double span = 3.0) {
    Matrix<T> A = diag_dominant<T>(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double di = std::pow(10.0, n > 1 ? span * i / (n - 1) : 0.0);
        for (std::size_t j = 0; j < n; ++j) {
            const double dj = std::pow(10.0, n > 1 ? span * j / (n - 1) : 0.0);
            A(i, j) = static_cast<T>(static_cast<double>(A(i, j)) * di * dj);
        }
    }
    return A;
}

/** Hilbert matrix H_ij = 1/(i+j+1): SPD but extremely ill conditioned. */
template <typename T>
Matrix<T> hilbert(std::size_t n) {
    Matrix<T> A(n, n, T(0));
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            A(i, j) = static_cast<T>(1.0 / double(i + j + 1));
    return A;
}

/** Dense random SPD matrix B^T B + n I with a seeded mt19937 (C++ only). */
template <typename T>
Matrix<T> random_spd(std::size_t n, std::uint32_t seed) {
    std::mt19937 gen(seed);
    Matrix<T> B(n, n);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < n; ++j)
            B(i, j) = static_cast<T>(
                (double(gen()) / 4294967295.0) * 2.0 - 1.0);
    Matrix<T> A = B.transpose() * B;
    for (std::size_t i = 0; i < n; ++i) A(i, i) += static_cast<T>(n);
    return A;
}

/** Known solution x_i = sin(0.1 (i+1)) + 0.5 (never the zero vector). */
template <typename T>
Vector<T> known_solution(std::size_t n) {
    Vector<T> x(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = static_cast<T>(std::sin(0.1 * double(i + 1)) + 0.5);
    return x;
}

/** Max-norm of x - y. */
template <typename T>
T max_abs_diff(const Vector<T>& x, const Vector<T>& y) {
    T m = T(0);
    for (std::size_t i = 0; i < x.size(); ++i)
        m = std::max(m, std::abs(x[i] - y[i]));
    return m;
}

}  // namespace testing_support
}  // namespace indocal

namespace indocal {
namespace testing_support {

/** Complex Hermitian positive-definite matrix: diag_dominant (real part) plus
 *  an imaginary skew part i*s_ij (s_ij = -s_ji), kept small so strict diagonal
 *  dominance, and hence positive definiteness, still holds. */
template <typename R>
Matrix<std::complex<R>> hermitian_pd(std::size_t n) {
    Matrix<R> real = diag_dominant<R>(n);
    Matrix<std::complex<R>> A(n, n, std::complex<R>(0));
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            R im = 0;
            if (i < j) im = static_cast<R>(0.5 / (1.0 + double(j - i)));
            if (i > j) im = -static_cast<R>(0.5 / (1.0 + double(i - j)));
            A(i, j) = std::complex<R>(real(i, j), im);
        }
    }
    return A;
}

template <typename R>
Vector<std::complex<R>> known_complex_solution(std::size_t n) {
    Vector<std::complex<R>> x(n);
    for (std::size_t i = 0; i < n; ++i)
        x[i] = std::complex<R>(static_cast<R>(std::sin(0.1 * double(i + 1)) + 0.5),
                               static_cast<R>(std::cos(0.2 * double(i + 1))));
    return x;
}

}  // namespace testing_support
}  // namespace indocal

namespace indocal {
namespace testing_support {

/** 2-D Poisson matrix on an m x m grid (5-point stencil): n = m^2 unknowns,
 *  4 on the diagonal, -1 for each grid neighbour, ~5 nonzeros per row. SPD,
 *  cond ~ 4 m^2 / pi^2. Equals kron(I, T) + kron(T, I), T = tridiag(-1,2,-1). */
template <typename T>
SparseMatrix<T> laplacian_2d_sparse(std::size_t m) {
    std::vector<Triplet<T>> t;
    t.reserve(5 * m * m);
    for (std::size_t gy = 0; gy < m; ++gy) {
        for (std::size_t gx = 0; gx < m; ++gx) {
            const std::size_t i = gy * m + gx;
            t.push_back({i, i, T(4)});
            if (gx > 0) t.push_back({i, i - 1, T(-1)});
            if (gx + 1 < m) t.push_back({i, i + 1, T(-1)});
            if (gy > 0) t.push_back({i, i - m, T(-1)});
            if (gy + 1 < m) t.push_back({i, i + m, T(-1)});
        }
    }
    return SparseMatrix<T>(m * m, m * m, std::move(t));
}

/** D * A * D with D_i = 10^(span * i / (n-1)): SPD, wildly scaled rows. */
template <typename T>
SparseMatrix<T> scale_rows_cols(const SparseMatrix<T>& A, double span = 3.0) {
    const std::size_t n = A.rows();
    auto d = [&](std::size_t i) {
        return std::pow(10.0, n > 1 ? span * double(i) / double(n - 1) : 0.0);
    };
    std::vector<Triplet<T>> t;
    t.reserve(A.nnz());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = A.row_pointers()[i]; k < A.row_pointers()[i + 1];
             ++k) {
            const std::size_t j = A.column_indices()[k];
            t.push_back({i, j, static_cast<T>(static_cast<double>(
                                   A.stored_values()[k]) * d(i) * d(j))});
        }
    return SparseMatrix<T>(n, n, std::move(t));
}

}  // namespace testing_support
}  // namespace indocal
