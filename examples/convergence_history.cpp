// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Writes the CG and Jacobi-PCG residual histories for the badly scaled 2-D
// Poisson system (m = 30, n = 900) as CSV, for scripts/plot_convergence.py.
// Usage: convergence_history <output.csv>

#include <cstdio>
#include <fstream>
#include <iomanip>

#include "iterative.hpp"
#include "support/spd_generators.hpp"

using namespace indocal;
using namespace indocal::testing_support;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <output.csv>\n", argv[0]);
        return 2;
    }

    const SparseMatrix<double> A =
        scale_rows_cols(laplacian_2d_sparse<double>(30));
    const Vector<double> b =
        A.multiply_vector(known_solution<double>(A.rows()));

    // Same stopping rule as benchmark_solvers.
    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 1000000;

    const IterativeResult<double> cg = cg_solve(A, b, opt);
    const JacobiPreconditioner<double> M(A);
    const IterativeResult<double> pcg = pcg_solve(A, b, M, opt);

    // history[0] is ||b - A*0|| = ||b||, so dividing by it gives the relative
    // residual.
    std::ofstream out(argv[1]);
    out << std::setprecision(17) << "method,iteration,relative_residual\n";
    const auto write = [&out](const char* method,
                              const IterativeResult<double>& r) {
        for (std::size_t k = 0; k < r.history.size(); ++k) {
            out << method << ',' << k << ',' << r.history[k] / r.history[0]
                << '\n';
        }
    };
    write("CG", cg);
    write("PCG", pcg);
    out.close();
    if (!out) {
        std::fprintf(stderr, "%s: error: cannot write '%s'\n", argv[0],
                     argv[1]);
        return 1;
    }

    std::printf("CG:  %zu iterations, %s, relative residual %.3e\n",
                static_cast<std::size_t>(cg.iterations), to_string(cg.status).c_str(),
                cg.relative_residual);
    std::printf("PCG: %zu iterations, %s, relative residual %.3e\n",
                static_cast<std::size_t>(pcg.iterations), to_string(pcg.status).c_str(),
                pcg.relative_residual);
    return 0;
}
