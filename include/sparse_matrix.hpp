// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Compressed sparse row (CSR) matrix for the iterative solvers. New in Indocal;
// it does not modify or depend on the dense Matrix storage.

#pragma once

#include <algorithm>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "matrix.hpp"
#include "vector.hpp"

namespace indocal {

/**
 * @brief A (row, column, value) entry used to build a SparseMatrix.
 */
template <typename T>
struct Triplet {
    std::size_t row;
    std::size_t col;
    T value;
};

/**
 * @brief Sparse matrix in compressed sparse row (CSR) format.
 *
 * Storage is O(nnz + rows). Within each row the column indices are strictly
 * increasing, so element lookup is a binary search and a matrix-vector product
 * is one pass over the stored entries.
 *
 * @tparam T float, double, std::complex<float> or std::complex<double>.
 */
template <typename T>
class SparseMatrix {
    static_assert(
        std::is_floating_point<T>::value ||
            std::is_same<T, std::complex<float>>::value ||
            std::is_same<T, std::complex<double>>::value,
        "SparseMatrix only supports floating-point and complex number types");

   public:
    /** Creates an empty 0 x 0 matrix. */
    SparseMatrix() : n_rows(0), n_cols(0), row_ptr(1, 0) {}

    /**
     * @brief Builds a matrix from triplets. Entries with the same (row, col)
     * are summed (as in MATLAB's sparse()); explicit zeros are kept.
     * @throws std::invalid_argument If an index is out of range.
     */
    SparseMatrix(std::size_t rows, std::size_t cols,
                 std::vector<Triplet<T>> triplets)
        : n_rows(rows), n_cols(cols), row_ptr(rows + 1, 0) {
        for (const auto& t : triplets) {
            if (t.row >= rows || t.col >= cols) {
                throw std::invalid_argument(
                    "Triplet index out of range for the matrix dimensions.");
            }
        }
        std::sort(triplets.begin(), triplets.end(),
                  [](const Triplet<T>& a, const Triplet<T>& b) {
                      return a.row != b.row ? a.row < b.row : a.col < b.col;
                  });
        for (std::size_t k = 0; k < triplets.size(); ++k) {
            const auto& t = triplets[k];
            if (k > 0 && triplets[k - 1].row == t.row &&
                triplets[k - 1].col == t.col) {
                values.back() += t.value;  // duplicate: accumulate
            } else {
                col_idx.push_back(t.col);
                values.push_back(t.value);
                ++row_ptr[t.row + 1];
            }
        }
        for (std::size_t i = 0; i < rows; ++i) row_ptr[i + 1] += row_ptr[i];
    }

    /**
     * @brief Converts a dense Matrix, storing entries with |a_ij| > drop_tol.
     */
    static SparseMatrix from_dense(const Matrix<T>& dense,
                                   double drop_tol = 0.0) {
        std::vector<Triplet<T>> t;
        for (std::size_t i = 0; i < dense.get_rows(); ++i) {
            for (std::size_t j = 0; j < dense.get_cols(); ++j) {
                if (static_cast<double>(std::abs(dense(i, j))) > drop_tol) {
                    t.push_back({i, j, dense(i, j)});
                }
            }
        }
        return SparseMatrix(dense.get_rows(), dense.get_cols(), std::move(t));
    }

    std::size_t rows() const { return n_rows; }
    std::size_t cols() const { return n_cols; }
    std::size_t nnz() const { return values.size(); }
    bool is_square() const { return n_rows == n_cols; }

    /** Element (i, j), zero if not stored. @throws std::out_of_range */
    T at(std::size_t i, std::size_t j) const {
        if (i >= n_rows || j >= n_cols) {
            throw std::out_of_range("SparseMatrix index out of range.");
        }
        const auto first = col_idx.begin() + row_ptr[i];
        const auto last = col_idx.begin() + row_ptr[i + 1];
        const auto it = std::lower_bound(first, last, j);
        if (it != last && *it == j) return values[it - col_idx.begin()];
        return T(0);
    }

    /** The diagonal as a dense std::vector (zero where not stored). */
    std::vector<T> diagonal() const {
        const std::size_t m = std::min(n_rows, n_cols);
        std::vector<T> d(m, T(0));
        for (std::size_t i = 0; i < m; ++i) d[i] = at(i, i);
        return d;
    }

    /** out = A * in, without allocating (out is resized if needed). */
    void multiply(const std::vector<T>& in, std::vector<T>& out) const {
        if (in.size() != n_cols) {
            throw std::invalid_argument(
                "Matrix and vector dimensions do not match for "
                "multiplication");
        }
        out.resize(n_rows);
        for (std::size_t i = 0; i < n_rows; ++i) {
            T sum = T(0);
            for (std::size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k) {
                sum += values[k] * in[col_idx[k]];
            }
            out[i] = sum;
        }
    }

    /** A * v for an indocal::Vector. */
    Vector<T> multiply_vector(const Vector<T>& v) const {
        std::vector<T> in(v.size()), out;
        for (std::size_t i = 0; i < v.size(); ++i) in[i] = v[i];
        multiply(in, out);
        Vector<T> r(n_rows);
        for (std::size_t i = 0; i < n_rows; ++i) r[i] = out[i];
        return r;
    }

    /** Dense copy (for tests and small problems only: O(rows * cols)). */
    Matrix<T> to_dense() const {
        Matrix<T> d(n_rows, n_cols, T(0));
        for (std::size_t i = 0; i < n_rows; ++i)
            for (std::size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
                d(i, col_idx[k]) = values[k];
        return d;
    }

    /** Raw CSR arrays (read-only). */
    const std::vector<std::size_t>& row_pointers() const { return row_ptr; }
    const std::vector<std::size_t>& column_indices() const { return col_idx; }
    const std::vector<T>& stored_values() const { return values; }

   private:
    std::size_t n_rows;
    std::size_t n_cols;
    std::vector<std::size_t> row_ptr;  // size rows + 1
    std::vector<std::size_t> col_idx;  // size nnz, increasing within a row
    std::vector<T> values;             // size nnz
};

}  // namespace indocal
