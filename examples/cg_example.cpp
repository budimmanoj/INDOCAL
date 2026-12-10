// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Example: solve an SPD system with CG and Jacobi-PCG and compare them.

#include <cstdio>

#include "indocal.hpp"
#include <cmath>
#include "iterative.hpp"

using namespace indocal;

int main() {
    // 1. A symmetric positive-definite matrix with badly scaled rows:
    //    A = D * T * D, T = tridiag(-1, 3, -1) (SPD), D = diag(1 .. 1000).
    const std::size_t n = 200;
    Matrix<double> A(n, n, 0.0);
    auto d = [&](std::size_t i) { return std::pow(10.0, 3.0 * i / (n - 1)); };
    for (std::size_t i = 0; i < n; ++i) {
        A(i, i) = 3.0 * d(i) * d(i);
        if (i > 0) A(i, i - 1) = -d(i) * d(i - 1);
        if (i + 1 < n) A(i, i + 1) = -d(i) * d(i + 1);
    }

    // 2. A right-hand side with a known solution x_true = (1, ..., 1).
    Vector<double> x_true(n, 1.0);
    Vector<double> b = A.multiply_vector(x_true);

    IterativeOptions<double> opt;
    opt.tolerance = 1e-10;
    opt.max_iterations = 5000;

    // 3. Plain CG.
    IterativeResult<double> cg = cg_solve(A, b, opt);

    // 4. Jacobi-preconditioned CG.
    JacobiPreconditioner<double> M(A);
    IterativeResult<double> pcg = pcg_solve(A, b, M, opt);

    // 5. Compare convergence and residuals.
    auto show = [&](const char* name, const IterativeResult<double>& r) {
        std::printf("%-4s status=%-14s iterations=%4zu rel.residual=%.3e "
                    "error=%.3e\n",
                    name, to_string(r.status).c_str(), r.iterations,
                    r.relative_residual, (r.x - x_true).norm() / x_true.norm());
    };
    show("CG", cg);
    show("PCG", pcg);
    return 0;
}
