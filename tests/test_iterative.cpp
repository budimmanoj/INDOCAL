// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)

#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "iterative.hpp"
#include "matrix.hpp"
#include "support/spd_generators.hpp"
#include "vector.hpp"

using namespace indocal;
using namespace indocal::testing_support;

namespace {

// Relative 2-norm error ||x - y|| / ||y||.
double rel_error(const Vector<double>& x, const Vector<double>& y) {
    return (x - y).norm() / y.norm();
}

}  // namespace

TEST(IterativeTest, SmallKnownSystem) {
    // Classic textbook SPD system; exact solution is [1/11, 7/11].
    Matrix<double> A(2, 2, {4.0, 1.0, 1.0, 3.0});
    Vector<double> b(std::vector<double>{1.0, 2.0});
    auto res = cg_solve(A, b);
    ASSERT_TRUE(res.converged());
    EXPECT_NEAR(res.x[0], 1.0 / 11.0, 1e-7);
    EXPECT_NEAR(res.x[1], 7.0 / 11.0, 1e-7);
    // In exact arithmetic CG finishes in at most n = 2 steps.
    EXPECT_LE(res.iterations, 3u);
    EXPECT_EQ(res.history.size(), res.iterations + 1);
}

TEST(IterativeTest, KnownSolutionLargerSystems) {
    const std::size_t n = 200;
    for (int family = 0; family < 3; ++family) {
        Matrix<double> A = family == 0   ? diag_dominant<double>(n)
                           : family == 1 ? laplacian_1d<double>(n)
                                         : random_spd<double>(n, 42u);
        Vector<double> x_true = known_solution<double>(n);
        Vector<double> b = A.multiply_vector(x_true);
        IterativeOptions<double> opt;
        opt.tolerance = 1e-12;
        opt.max_iterations = 5000;
        auto res = cg_solve(A, b, opt);
        ASSERT_TRUE(res.converged()) << "family " << family;
        EXPECT_LE(res.relative_residual, 1e-12);
        // Forward error is bounded by cond(A) * relative residual; the
        // Laplacian (cond ~ 1.6e4) is the loosest case.
        EXPECT_LT(rel_error(res.x, x_true), 1e-7) << "family " << family;
        // Reported residual must agree with an independent computation.
        EXPECT_NEAR(res.relative_residual, relative_residual_norm(A, res.x, b),
                    1e-15);
    }
}

TEST(IterativeTest, ToleranceControlsAccuracy) {
    const std::size_t n = 100;
    Matrix<double> A = laplacian_1d<double>(n);
    Vector<double> b = A.multiply_vector(known_solution<double>(n));
    std::size_t prev_iters = 0;
    for (double tol : {1e-2, 1e-5, 1e-8, 1e-11}) {
        IterativeOptions<double> opt;
        opt.tolerance = tol;
        auto res = cg_solve(A, b, opt);
        ASSERT_TRUE(res.converged());
        EXPECT_LE(res.relative_residual, tol);
        EXPECT_GE(res.iterations, prev_iters);  // tighter => not fewer steps
        prev_iters = res.iterations;
    }
}

TEST(IterativeTest, MaxIterationsLimitAndNonConvergence) {
    const std::size_t n = 200;
    Matrix<double> A = laplacian_1d<double>(n);
    Vector<double> b = A.multiply_vector(known_solution<double>(n));
    IterativeOptions<double> opt;
    opt.tolerance = 1e-12;
    opt.max_iterations = 5;
    auto res = cg_solve(A, b, opt);
    EXPECT_EQ(res.status, SolverStatus::MaxIterations);
    EXPECT_FALSE(res.converged());
    EXPECT_EQ(res.iterations, 5u);
    EXPECT_EQ(res.history.size(), 6u);
    EXPECT_GT(res.relative_residual, 1e-12);
    // Still returns the best iterate, whose residual is below ||b||.
    EXPECT_LT(res.relative_residual, 1.0);
    EXPECT_NEAR(res.relative_residual, relative_residual_norm(A, res.x, b),
                1e-14);
}

TEST(IterativeTest, ZeroRightHandSide) {
    Matrix<double> A = diag_dominant<double>(10);
    Vector<double> b(10, 0.0);
    auto res = cg_solve(A, b);
    EXPECT_TRUE(res.converged());
    EXPECT_EQ(res.iterations, 0u);
    EXPECT_EQ(res.absolute_residual, 0.0);
    for (std::size_t i = 0; i < 10; ++i) EXPECT_EQ(res.x[i], 0.0);
    JacobiPreconditioner<double> M(A);
    auto res2 = pcg_solve(A, b, M);
    EXPECT_TRUE(res2.converged());
    EXPECT_EQ(res2.iterations, 0u);
}

TEST(IterativeTest, InitialGuessIsUsed) {
    const std::size_t n = 50;
    Matrix<double> A = diag_dominant<double>(n);
    Vector<double> x_true = known_solution<double>(n);
    Vector<double> b = A.multiply_vector(x_true);
    IterativeOptions<double> opt;
    opt.initial_guess = x_true;  // exact start: nothing left to do
    auto res = cg_solve(A, b, opt);
    EXPECT_TRUE(res.converged());
    EXPECT_EQ(res.iterations, 0u);
    opt.initial_guess = Vector<double>(n - 1, 0.0);
    EXPECT_THROW(cg_solve(A, b, opt), std::invalid_argument);
}

TEST(IterativeTest, InvalidInputsThrow) {
    Matrix<double> A = diag_dominant<double>(4);
    Vector<double> b(4, 1.0);
    EXPECT_THROW(cg_solve(A, Vector<double>(3, 1.0)), std::invalid_argument);
    EXPECT_THROW(cg_solve(Matrix<double>(3, 4, 1.0), Vector<double>(3, 1.0)),
                 std::invalid_argument);
    EXPECT_THROW(cg_solve(Matrix<double>(), Vector<double>()),
                 std::invalid_argument);
    IterativeOptions<double> opt;
    opt.tolerance = 0.0;
    EXPECT_THROW(cg_solve(A, b, opt), std::invalid_argument);
    opt.tolerance = -1e-6;
    EXPECT_THROW(cg_solve(A, b, opt), std::invalid_argument);
    opt.tolerance = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(cg_solve(A, b, opt), std::invalid_argument);
    // Non-symmetric matrix is rejected (checked by default)...
    Matrix<double> N(2, 2, {2.0, 1.0, 0.0, 2.0});
    EXPECT_THROW(cg_solve(N, Vector<double>(2, 1.0)), std::invalid_argument);
    EXPECT_THROW(residual_norm(A, Vector<double>(3, 1.0), b),
                 std::invalid_argument);
}

TEST(IterativeTest, IndefiniteMatrixReportsBreakdown) {
    // Symmetric but indefinite (eigenvalues 3 and -1); first step has
    // p^T A p = -2 < 0.
    Matrix<double> A(2, 2, {1.0, 2.0, 2.0, 1.0});
    Vector<double> b(std::vector<double>{1.0, -1.0});
    auto res = cg_solve(A, b);
    EXPECT_EQ(res.status, SolverStatus::Breakdown);
    EXPECT_EQ(to_string(res.status), "breakdown");
}

TEST(IterativeTest, NonFiniteInputReportsBreakdown) {
    Matrix<double> A = diag_dominant<double>(3);
    Vector<double> b(std::vector<double>{
        1.0, std::numeric_limits<double>::quiet_NaN(), 1.0});
    auto res = cg_solve(A, b);
    EXPECT_EQ(res.status, SolverStatus::Breakdown);
}

TEST(IterativeTest, IllConditionedHilbert) {
    // cond(H_8) ~ 1.5e10: the residual can be made tiny, the forward error
    // cannot (error <~ cond * eps).
    const std::size_t n = 8;
    Matrix<double> A = hilbert<double>(n);
    Vector<double> x_true = known_solution<double>(n);
    Vector<double> b = A.multiply_vector(x_true);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-13;
    opt.max_iterations = 2000;
    auto res = cg_solve(A, b, opt);
    ASSERT_TRUE(res.converged());
    EXPECT_LE(res.relative_residual, 1e-13);
    EXPECT_LT(rel_error(res.x, x_true), 1e-2);  // loose by design
}

TEST(IterativeTest, AgreesWithDirectSolver) {
    const std::size_t n = 60;
    Matrix<double> A = diag_dominant<double>(n);
    Vector<double> b = A.multiply_vector(known_solution<double>(n));
    IterativeOptions<double> opt;
    opt.tolerance = 1e-13;
    auto cg = cg_solve(A, b, opt);
    ASSERT_TRUE(cg.converged());
    Vector<double> direct = A.solve(b);
    EXPECT_LT(rel_error(cg.x, direct), 1e-10);
}

TEST(IterativeTest, FloatInstantiation) {
    const std::size_t n = 50;
    Matrix<float> A = diag_dominant<float>(n);
    Vector<float> x_true = known_solution<float>(n);
    Vector<float> b = A.multiply_vector(x_true);
    IterativeOptions<float> opt;  // default tolerance sqrt(eps_float)
    auto res = cg_solve(A, b, opt);
    ASSERT_TRUE(res.converged());
    EXPECT_LT(max_abs_diff(res.x, x_true), 1e-3f);
}

// ---------------------------------------------------------------- Jacobi/PCG

TEST(JacobiTest, BuildsInverseDiagonal) {
    Matrix<double> A(2, 2, {4.0, 1.0, 1.0, 8.0});
    JacobiPreconditioner<double> M(A);
    ASSERT_EQ(M.size(), 2u);
    EXPECT_DOUBLE_EQ(M.inverse_diagonal()[0], 0.25);
    EXPECT_DOUBLE_EQ(M.inverse_diagonal()[1], 0.125);
    std::vector<double> z;
    M.apply({4.0, 8.0}, z);
    EXPECT_DOUBLE_EQ(z[0], 1.0);
    EXPECT_DOUBLE_EQ(z[1], 1.0);
    EXPECT_THROW(M.apply({1.0}, z), std::invalid_argument);
}

TEST(JacobiTest, RejectsUnsuitableMatrices) {
    EXPECT_THROW(JacobiPreconditioner<double>(Matrix<double>(2, 3, 1.0)),
                 std::invalid_argument);
    EXPECT_THROW(JacobiPreconditioner<double>(Matrix<double>()),
                 std::invalid_argument);
    EXPECT_THROW(JacobiPreconditioner<double>(
                     Matrix<double>(2, 2, {0.0, 1.0, 1.0, 2.0})),
                 std::invalid_argument);  // zero diagonal
    EXPECT_THROW(JacobiPreconditioner<double>(
                     Matrix<double>(2, 2, {-1.0, 0.0, 0.0, 2.0})),
                 std::invalid_argument);  // negative diagonal
    EXPECT_THROW(
        JacobiPreconditioner<double>(Matrix<double>(
            2, 2, {std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0, 2.0})),
        std::invalid_argument);
    EXPECT_THROW(
        JacobiPreconditioner<double>(Matrix<double>(
            2, 2, {std::numeric_limits<double>::infinity(), 0.0, 0.0, 2.0})),
        std::invalid_argument);
}

TEST(PcgTest, PreconditionerSizeMismatchThrows) {
    Matrix<double> A = diag_dominant<double>(5);
    JacobiPreconditioner<double> M(diag_dominant<double>(4));
    EXPECT_THROW(pcg_solve(A, Vector<double>(5, 1.0), M),
                 std::invalid_argument);
}

TEST(PcgTest, SolvesAndMatchesKnownSolution) {
    for (int family = 0; family < 2; ++family) {
        const std::size_t n = 150;
        Matrix<double> A =
            family == 0 ? diag_dominant<double>(n) : badly_scaled<double>(n);
        Vector<double> x_true = known_solution<double>(n);
        Vector<double> b = A.multiply_vector(x_true);
        JacobiPreconditioner<double> M(A);
        IterativeOptions<double> opt;
        opt.tolerance = 1e-12;
        auto res = pcg_solve(A, b, M, opt);
        ASSERT_TRUE(res.converged()) << "family " << family;
        EXPECT_LE(res.relative_residual, 1e-12);
        EXPECT_LT(rel_error(res.x, x_true), 1e-6) << "family " << family;
    }
}

TEST(PcgTest, HelpsOnBadlyScaledSystem) {
    const std::size_t n = 100;
    Matrix<double> A = badly_scaled<double>(n);
    Vector<double> b = A.multiply_vector(known_solution<double>(n));
    JacobiPreconditioner<double> M(A);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 20000;
    auto cg = cg_solve(A, b, opt);
    auto pcg = pcg_solve(A, b, M, opt);
    ASSERT_TRUE(pcg.converged());
    // Row scaling by 10^3 on both sides makes diagonal scaling very effective.
    EXPECT_LT(pcg.iterations, cg.iterations);
}

TEST(PcgTest, EqualsCgWhenDiagonalIsConstant) {
    // Constant diagonal => M = 2 I, a pure scaling: the iterates are the same
    // so Jacobi cannot reduce the iteration count (up to rounding).
    const std::size_t n = 100;
    Matrix<double> A = laplacian_1d<double>(n);
    Vector<double> b = A.multiply_vector(known_solution<double>(n));
    JacobiPreconditioner<double> M(A);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    auto cg = cg_solve(A, b, opt);
    auto pcg = pcg_solve(A, b, M, opt);
    ASSERT_TRUE(cg.converged());
    ASSERT_TRUE(pcg.converged());
    EXPECT_NEAR(double(pcg.iterations), double(cg.iterations), 1.0);
}

// --------------------------------------------------------------- diagnostics

TEST(DiagnosticsTest, ResidualNorms) {
    Matrix<double> A(2, 2, {2.0, 0.0, 0.0, 2.0});
    Vector<double> x(std::vector<double>{1.0, 1.0});
    Vector<double> b(std::vector<double>{5.0, 2.0});  // b - Ax = [3, 0]
    EXPECT_NEAR(residual_norm(A, x, b), 3.0, 1e-15);
    EXPECT_NEAR(relative_residual_norm(A, x, b), 3.0 / std::sqrt(29.0), 1e-15);
}

TEST(DiagnosticsTest, ZeroAndTinyRightHandSideFallBackToAbsolute) {
    Matrix<double> A(2, 2, {1.0, 0.0, 0.0, 1.0});
    Vector<double> x(std::vector<double>{1.0, 0.0});
    Vector<double> zero(2, 0.0);
    // ||b|| = 0: relative residual would be 0/0 or inf; absolute is returned.
    EXPECT_NEAR(relative_residual_norm(A, x, zero), 1.0, 1e-15);
    Vector<double> tiny(2, 1e-310);  // subnormal
    EXPECT_NEAR(relative_residual_norm(A, x, tiny), residual_norm(A, x, tiny),
                1e-15);
}

// ------------------------------------------------------------ complex types

TEST(ComplexIterativeTest, HermitianSystemKnownSolution) {
    using C = std::complex<double>;
    const std::size_t n = 80;
    Matrix<C> A = hermitian_pd<double>(n);
    Vector<C> x_true = known_complex_solution<double>(n);
    Vector<C> b = A.multiply_vector(x_true);
    IterativeOptions<C> opt;
    opt.tolerance = 1e-12;
    auto cg = cg_solve(A, b, opt);
    ASSERT_TRUE(cg.converged());
    EXPECT_LE(cg.relative_residual, 1e-12);
    double err = 0, ref = 0;
    for (std::size_t i = 0; i < n; ++i) {
        err += std::norm(cg.x[i] - x_true[i]);
        ref += std::norm(x_true[i]);
    }
    EXPECT_LT(std::sqrt(err / ref), 1e-9);
    EXPECT_NEAR(cg.relative_residual, relative_residual_norm(A, cg.x, b), 1e-14);

    JacobiPreconditioner<C> M(A);
    auto pcg = pcg_solve(A, b, M, opt);
    ASSERT_TRUE(pcg.converged());
    EXPECT_LE(pcg.relative_residual, 1e-12);
}

TEST(ComplexIterativeTest, ComplexFloatAndRejections) {
    using C = std::complex<float>;
    Matrix<C> A = hermitian_pd<float>(20);
    Vector<C> b = A.multiply_vector(known_complex_solution<float>(20));
    EXPECT_TRUE(cg_solve(A, b).converged());
    // Symmetric but not Hermitian (A_01 == A_10 == i) must be rejected.
    Matrix<C> S(2, 2, {C(2, 0), C(0, 1), C(0, 1), C(2, 0)});
    EXPECT_THROW(cg_solve(S, Vector<C>(2, C(1, 0))), std::invalid_argument);
    // Complex diagonal entry: not Hermitian, and not usable for Jacobi.
    Matrix<C> D(2, 2, {C(2, 1), C(0, 0), C(0, 0), C(2, 0)});
    EXPECT_THROW(JacobiPreconditioner<C>{D}, std::invalid_argument);
    // Zero right-hand side still short-circuits.
    auto z = cg_solve(A, Vector<C>(20, C(0, 0)));
    EXPECT_TRUE(z.converged());
    EXPECT_EQ(z.iterations, 0u);
}

// ------------------------------------------------------------ sparse (CSR)

TEST(SparseMatrixTest, BuildsFromTripletsAndSumsDuplicates) {
    std::vector<Triplet<double>> t = {
        {1, 1, 2.0}, {0, 0, 1.0}, {1, 1, 3.0}, {0, 2, 4.0}, {2, 1, -1.0}};
    SparseMatrix<double> A(3, 3, t);
    EXPECT_EQ(A.rows(), 3u);
    EXPECT_EQ(A.cols(), 3u);
    EXPECT_EQ(A.nnz(), 4u);  // the duplicate (1,1) entries were merged
    EXPECT_DOUBLE_EQ(A.at(1, 1), 5.0);
    EXPECT_DOUBLE_EQ(A.at(0, 2), 4.0);
    EXPECT_DOUBLE_EQ(A.at(2, 2), 0.0);  // not stored
    const auto d = A.diagonal();
    EXPECT_DOUBLE_EQ(d[0], 1.0);
    EXPECT_DOUBLE_EQ(d[1], 5.0);
    EXPECT_DOUBLE_EQ(d[2], 0.0);
    // Columns are strictly increasing inside each row.
    const auto& rp = A.row_pointers();
    const auto& ci = A.column_indices();
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t k = rp[i] + 1; k < rp[i + 1]; ++k)
            EXPECT_LT(ci[k - 1], ci[k]);
}

TEST(SparseMatrixTest, RejectsBadIndices) {
    EXPECT_THROW(SparseMatrix<double>(2, 2, {{2, 0, 1.0}}),
                 std::invalid_argument);
    EXPECT_THROW(SparseMatrix<double>(2, 2, {{0, 2, 1.0}}),
                 std::invalid_argument);
    SparseMatrix<double> A(2, 2, {{0, 0, 1.0}});
    EXPECT_THROW(A.at(2, 0), std::out_of_range);
    std::vector<double> out;
    EXPECT_THROW(A.multiply(std::vector<double>(3, 1.0), out),
                 std::invalid_argument);
}

TEST(SparseMatrixTest, MatchesDenseMultiplyAndRoundTrips) {
    const std::size_t n = 30;
    Matrix<double> D = laplacian_1d<double>(n);
    SparseMatrix<double> S = SparseMatrix<double>::from_dense(D);
    EXPECT_EQ(S.nnz(), 3 * n - 2);
    Vector<double> x = known_solution<double>(n);
    Vector<double> yd = D.multiply_vector(x);
    Vector<double> ys = S.multiply_vector(x);
    EXPECT_LT(max_abs_diff(yd, ys), 1e-14);
    EXPECT_TRUE(S.to_dense() == D);
}

TEST(SparseIterativeTest, MatchesDenseCg) {
    // Same algorithm on the same matrix: iteration counts and solutions agree.
    const std::size_t n = 100;
    Matrix<double> D = diag_dominant<double>(n);
    SparseMatrix<double> S = SparseMatrix<double>::from_dense(D);
    Vector<double> b = D.multiply_vector(known_solution<double>(n));
    IterativeOptions<double> opt;
    opt.tolerance = 1e-12;
    auto dense = cg_solve(D, b, opt);
    auto sparse = cg_solve(S, b, opt);
    ASSERT_TRUE(sparse.converged());
    EXPECT_EQ(sparse.iterations, dense.iterations);
    EXPECT_LT(max_abs_diff(sparse.x, dense.x), 1e-12);
    EXPECT_NEAR(sparse.relative_residual, relative_residual_norm(S, sparse.x, b),
                1e-15);
}

TEST(SparseIterativeTest, Poisson2DKnownSolution) {
    const std::size_t m = 40, n = m * m;  // 1600 unknowns, ~7800 nonzeros
    SparseMatrix<double> A = laplacian_2d_sparse<double>(m);
    EXPECT_LT(A.nnz(), 5 * n);
    Vector<double> x_true = known_solution<double>(n);
    Vector<double> b = A.multiply_vector(x_true);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-12;
    auto cg = cg_solve(A, b, opt);
    ASSERT_TRUE(cg.converged());
    EXPECT_LE(cg.relative_residual, 1e-12);
    EXPECT_LT(rel_error(cg.x, x_true), 1e-9);
}

TEST(SparseIterativeTest, AgreesWithDenseDirectSolver) {
    const std::size_t m = 15, n = m * m;  // small: the dense LU is O(n^3)
    SparseMatrix<double> A = laplacian_2d_sparse<double>(m);
    Vector<double> b = A.multiply_vector(known_solution<double>(n));
    IterativeOptions<double> opt;
    opt.tolerance = 1e-13;
    auto cg = cg_solve(A, b, opt);
    ASSERT_TRUE(cg.converged());
    Vector<double> direct = A.to_dense().solve(b);
    EXPECT_LT(rel_error(cg.x, direct), 1e-9);
}

TEST(SparseIterativeTest, LargeSystemThatCouldNotBeStoredDense) {
    // n = 40,000 (200 x 200 grid): a dense matrix would need 12.8 GB.
    const std::size_t m = 200, n = m * m;
    SparseMatrix<double> A = laplacian_2d_sparse<double>(m);
    Vector<double> x_true = known_solution<double>(n);
    Vector<double> b = A.multiply_vector(x_true);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.record_history = false;
    auto cg = cg_solve(A, b, opt);
    ASSERT_TRUE(cg.converged());
    EXPECT_LE(cg.relative_residual, 1e-10);
    EXPECT_LT(rel_error(cg.x, x_true), 1e-6);
}

TEST(SparseIterativeTest, JacobiHelpsOnScaledSparseSystem) {
    const std::size_t m = 20, n = m * m;
    SparseMatrix<double> A = scale_rows_cols(laplacian_2d_sparse<double>(m));
    Vector<double> x_true = known_solution<double>(n);
    Vector<double> b = A.multiply_vector(x_true);
    JacobiPreconditioner<double> M(A);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 50000;
    auto cg = cg_solve(A, b, opt);
    auto pcg = pcg_solve(A, b, M, opt);
    ASSERT_TRUE(pcg.converged());
    EXPECT_LT(pcg.iterations, cg.iterations);
    EXPECT_LT(rel_error(pcg.x, x_true), 1e-5);
}

TEST(SparseIterativeTest, EdgeCasesAndInvalidInput) {
    SparseMatrix<double> A = laplacian_2d_sparse<double>(5);
    Vector<double> zero(25, 0.0);
    auto z = cg_solve(A, zero);
    EXPECT_TRUE(z.converged());
    EXPECT_EQ(z.iterations, 0u);
    EXPECT_THROW(cg_solve(A, Vector<double>(24, 1.0)), std::invalid_argument);
    EXPECT_THROW(cg_solve(SparseMatrix<double>(), Vector<double>()),
                 std::invalid_argument);
    EXPECT_THROW(
        cg_solve(SparseMatrix<double>(2, 3, {{0, 0, 1.0}}), Vector<double>(2, 1.0)),
        std::invalid_argument);
    // Structurally non-symmetric: entry (0,1) stored but (1,0) missing.
    SparseMatrix<double> N(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 1, 2.0}});
    EXPECT_THROW(cg_solve(N, Vector<double>(2, 1.0)), std::invalid_argument);
    // Numerically non-symmetric.
    SparseMatrix<double> N2(
        2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 0, 0.5}, {1, 1, 2.0}});
    EXPECT_THROW(cg_solve(N2, Vector<double>(2, 1.0)), std::invalid_argument);
    // Missing diagonal entry cannot be used by Jacobi.
    SparseMatrix<double> M0(2, 2, {{0, 0, 2.0}, {0, 1, 1.0}, {1, 0, 1.0}});
    EXPECT_THROW(JacobiPreconditioner<double>{M0}, std::invalid_argument);
    // Max-iterations on sparse input.
    IterativeOptions<double> opt;
    opt.tolerance = 1e-14;
    opt.max_iterations = 3;
    SparseMatrix<double> L = laplacian_2d_sparse<double>(20);
    auto r = cg_solve(L, L.multiply_vector(known_solution<double>(400)), opt);
    EXPECT_EQ(r.status, SolverStatus::MaxIterations);
    EXPECT_EQ(r.iterations, 3u);
}

TEST(SparseIterativeTest, ComplexHermitianSparse) {
    using C = std::complex<double>;
    const std::size_t n = 40;
    SparseMatrix<C> A = SparseMatrix<C>::from_dense(hermitian_pd<double>(n));
    Vector<C> x_true = known_complex_solution<double>(n);
    Vector<C> b = A.multiply_vector(x_true);
    IterativeOptions<C> opt;
    opt.tolerance = 1e-12;
    auto res = cg_solve(A, b, opt);
    ASSERT_TRUE(res.converged());
    EXPECT_LE(res.relative_residual, 1e-12);
    JacobiPreconditioner<C> M(A);
    EXPECT_TRUE(pcg_solve(A, b, M, opt).converged());
}
