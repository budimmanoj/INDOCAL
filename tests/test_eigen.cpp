// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Eigen-decomposition of real symmetric matrices.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <vector>

#include "matrix.hpp"

using indocal::Matrix;

TEST(SymmetricEigenTest, KnownTwoByTwoEigenvalues) {
    const Matrix<double> A(2, 2, {3, 1, 1, 2});
    const auto values = A.eigenvalues();
    ASSERT_EQ(values.size(), 2u);

    std::vector<double> lambda;
    for (const auto& v : values) {
        EXPECT_EQ(v.imag(), 0.0);
        lambda.push_back(v.real());
    }
    std::sort(lambda.begin(), lambda.end(), std::greater<double>());

    EXPECT_NEAR(lambda[0], (5.0 + std::sqrt(5.0)) / 2.0, 1e-12);  // 3.618...
    EXPECT_NEAR(lambda[1], (5.0 - std::sqrt(5.0)) / 2.0, 1e-12);  // 1.382...
}

// A dense 12 x 12 symmetric matrix: column j of eigenvectors() must satisfy
// A v = lambda v for eigenvalues()[j].
TEST(SymmetricEigenTest, LargerMatrixSatisfiesDefinition) {
    const std::size_t n = 12;
    Matrix<double> A(n, n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = i; j < n; ++j) {
            A(i, j) = A(j, i) =
                std::sin(1.0 + 7.0 * static_cast<double>(i) +
                         3.0 * static_cast<double>(j));
        }
    }

    const auto lambda = A.eigenvalues();
    const Matrix<double> V = A.eigenvectors();
    ASSERT_EQ(lambda.size(), n);

    for (std::size_t j = 0; j < n; ++j) {
        for (std::size_t i = 0; i < n; ++i) {
            double Av = 0.0;
            for (std::size_t k = 0; k < n; ++k) Av += A(i, k) * V(k, j);
            EXPECT_NEAR(Av, lambda[j].real() * V(i, j), 1e-10)
                << "row " << i << ", eigenpair " << j;
        }
    }

    // Orthonormal columns rule out zero or repeated eigenvectors, which would
    // satisfy A v = lambda v without being a decomposition.
    for (std::size_t a = 0; a < n; ++a) {
        for (std::size_t b = 0; b < n; ++b) {
            double dot = 0.0;
            for (std::size_t k = 0; k < n; ++k) dot += V(k, a) * V(k, b);
            EXPECT_NEAR(dot, a == b ? 1.0 : 0.0, 1e-10);
        }
    }
}
