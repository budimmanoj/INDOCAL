// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Direct LU (Matrix::solve) vs CG vs Jacobi-PCG on SPD systems.
//
// Methodology
//  * Systems have a known solution: b = A * x_true, x_true_i = sin(0.1(i+1))+.5.
//  * The matrix is generated once per (family, n) outside the timed region.
//  * CG/PCG stop at relative residual 1e-10 (symmetry check disabled in the
//    timed region; it is O(n^2) and the matrices are known symmetric).
//    LU solves to ~machine precision, i.e. it is *more* accurate, and its
//    achieved relative residual is reported in the same column for comparison.
//  * Use --benchmark_repetitions=N for mean/median/stddev rows.
//  * Sparse benchmarks (families 2, 3) use the CSR SparseMatrix on 2-D Poisson
//    systems; BM_DenseCG2D runs the dense solver on the same systems.
//  * Matrix::solve performs an unpivoted LU factorization + substitution on
//    every call; it is O(n^3); n = 5000 is run with a single iteration per repetition.
//  * Counters (CSV columns): n, family (0 = diag_dominant, 1 = badly_scaled),
//    iters (0 for LU), rel_residual, converged. The 'label' column records the
//    compiler and build configuration.
//
// CSV: ./benchmark_solvers --benchmark_out=results.csv --benchmark_out_format=csv

#include <benchmark/benchmark.h>

#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <utility>

#include "iterative.hpp"
#include "matrix.hpp"
#include "support/spd_generators.hpp"

using namespace indocal;
using namespace indocal::testing_support;

#ifndef INDOCAL_BUILD_INFO
#define INDOCAL_BUILD_INFO "unknown-build-config"
#endif

namespace {

struct System {
    Matrix<double> A;
    Vector<double> b;
};

const System& get_system(int family, std::size_t n) {
    static std::map<std::pair<int, std::size_t>, std::unique_ptr<System>> cache;
    auto key = std::make_pair(family, n);
    auto it = cache.find(key);
    if (it == cache.end()) {
        Matrix<double> A =
            family == 0 ? diag_dominant<double>(n) : badly_scaled<double>(n);
        Vector<double> b = A.multiply_vector(known_solution<double>(n));
        it = cache.emplace(key, std::unique_ptr<System>(
                                    new System{std::move(A), std::move(b)}))
                 .first;
    }
    return *it->second;
}

// Sparse systems: 2-D Poisson on an m x m grid (family 2) and the same matrix
// badly scaled (family 3); n = m^2, about 5 nonzeros per row.
struct SparseSystem {
    SparseMatrix<double> A;
    Vector<double> b;
};

const SparseSystem& get_sparse_system(int family, std::size_t n) {
    static std::map<std::pair<int, std::size_t>, std::unique_ptr<SparseSystem>>
        cache;
    auto key = std::make_pair(family, n);
    auto it = cache.find(key);
    if (it == cache.end()) {
        const std::size_t m = static_cast<std::size_t>(std::lround(std::sqrt(double(n))));
        SparseMatrix<double> A = laplacian_2d_sparse<double>(m);
        if (family == 3) A = scale_rows_cols(A);
        Vector<double> b = A.multiply_vector(known_solution<double>(m * m));
        it = cache.emplace(key, std::unique_ptr<SparseSystem>(new SparseSystem{
                                    std::move(A), std::move(b)})).first;
    }
    return *it->second;
}

std::string label() {
    return std::string(INDOCAL_BUILD_INFO) + " | gcc/clang " + __VERSION__;
}

void report(benchmark::State& state, std::size_t n, int family, double iters,
            double rel_res, bool ok) {
    state.counters["n"] = static_cast<double>(n);
    state.counters["family"] = family;
    state.counters["iters"] = iters;
    state.counters["rel_residual"] = rel_res;
    state.counters["converged"] = ok ? 1 : 0;
    state.SetLabel(label());
}

void BM_LU(benchmark::State& state) {
    const int family = static_cast<int>(state.range(0));
    const std::size_t n = static_cast<std::size_t>(state.range(1));
    const System& s = get_system(family, n);
    Vector<double> x;
    for (auto _ : state) {
        x = s.A.solve(s.b);
        benchmark::DoNotOptimize(x);
    }
    report(state, n, family, 0, relative_residual_norm(s.A, x, s.b), true);
}

void BM_CG(benchmark::State& state) {
    const int family = static_cast<int>(state.range(0));
    const std::size_t n = static_cast<std::size_t>(state.range(1));
    const System& s = get_system(family, n);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 100000;
    opt.check_symmetry = false;
    opt.record_history = false;
    IterativeResult<double> res;
    for (auto _ : state) {
        res = cg_solve(s.A, s.b, opt);
        benchmark::DoNotOptimize(res);
    }
    report(state, n, family, static_cast<double>(res.iterations),
           res.relative_residual, res.converged());
}

void BM_PCG(benchmark::State& state) {
    const int family = static_cast<int>(state.range(0));
    const std::size_t n = static_cast<std::size_t>(state.range(1));
    const System& s = get_system(family, n);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 100000;
    opt.check_symmetry = false;
    opt.record_history = false;
    IterativeResult<double> res;
    for (auto _ : state) {
        // Building the preconditioner is part of the PCG cost.
        JacobiPreconditioner<double> M(s.A);
        res = pcg_solve(s.A, s.b, M, opt);
        benchmark::DoNotOptimize(res);
    }
    report(state, n, family, static_cast<double>(res.iterations),
           res.relative_residual, res.converged());
}

void run_sparse(benchmark::State& state, bool use_pcg) {
    const int family = static_cast<int>(state.range(0));
    const std::size_t n = static_cast<std::size_t>(state.range(1));
    const SparseSystem& s = get_sparse_system(family, n);
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 1000000;
    opt.check_symmetry = false;
    opt.record_history = false;
    IterativeResult<double> res;
    for (auto _ : state) {
        if (use_pcg) {
            JacobiPreconditioner<double> M(s.A);
            res = pcg_solve(s.A, s.b, M, opt);
        } else {
            res = cg_solve(s.A, s.b, opt);
        }
        benchmark::DoNotOptimize(res);
    }
    report(state, s.A.rows(), family, static_cast<double>(res.iterations),
           res.relative_residual, res.converged());
    state.counters["nnz"] = static_cast<double>(s.A.nnz());
}

void BM_SparseCG(benchmark::State& state) { run_sparse(state, false); }
void BM_SparsePCG(benchmark::State& state) { run_sparse(state, true); }

// Dense CG on the *same* 2-D Poisson system (dense copy of the CSR matrix),
// to compare dense and sparse storage fairly. Only small n fit in practice.
void BM_DenseCG2D(benchmark::State& state) {
    const int family = static_cast<int>(state.range(0));
    const std::size_t n = static_cast<std::size_t>(state.range(1));
    const SparseSystem& s = get_sparse_system(family, n);
    const Matrix<double> D = s.A.to_dense();
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 1000000;
    opt.check_symmetry = false;
    opt.record_history = false;
    IterativeResult<double> res;
    for (auto _ : state) {
        res = cg_solve(D, s.b, opt);
        benchmark::DoNotOptimize(res);
    }
    report(state, n, family, static_cast<double>(res.iterations),
           res.relative_residual, res.converged());
    state.counters["nnz"] = static_cast<double>(s.A.nnz());
}

}  // namespace

BENCHMARK(BM_LU)
    ->ArgsProduct({{0, 1}, {100, 500, 1000}})
    ->Unit(benchmark::kMillisecond);
// n = 5000: O(n^3) unpivoted LU on vector<vector>; ~4 min and ~1 GB per solve.
BENCHMARK(BM_LU)
    ->Args({0, 5000})
    ->Args({1, 5000})
    ->Iterations(1)
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_CG)
    ->ArgsProduct({{0, 1}, {100, 500, 1000, 5000}})
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_PCG)
    ->ArgsProduct({{0, 1}, {100, 500, 1000, 5000}})
    ->Unit(benchmark::kMillisecond);

// Sparse: n = m^2 for m = 10, 30, 100, 200, 316. The badly scaled family is
// limited to n <= 10000 (CG needs ~10^5 iterations there). Dense CG on the
// same systems only for n <= 900.
BENCHMARK(BM_SparseCG)
    ->ArgsProduct({{2}, {100, 900, 10000, 40000, 99856}})
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SparseCG)
    ->ArgsProduct({{3}, {100, 900, 10000}})
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SparsePCG)
    ->ArgsProduct({{2}, {100, 900, 10000, 40000, 99856}})
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_SparsePCG)
    ->ArgsProduct({{3}, {100, 900, 10000}})
    ->Unit(benchmark::kMillisecond);
BENCHMARK(BM_DenseCG2D)
    ->ArgsProduct({{2, 3}, {100, 900}})
    ->Unit(benchmark::kMillisecond);

BENCHMARK_MAIN();
