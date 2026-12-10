// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Writes CG and Jacobi-PCG relative-residual histories for several SPD systems
// into one JSON file, taken from IterativeResult::history. Used by the project
// site (docs/site).
// Usage: export_histories <output.json>

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <string>

#include "iterative.hpp"
#include "support/spd_generators.hpp"

using namespace indocal;
using namespace indocal::testing_support;

namespace {

constexpr double kTolerance = 1e-10;  // same stopping rule as benchmark_solvers

void write_run(std::ofstream& out, const char* key,
               const IterativeResult<double>& r) {
    out << "\"" << key << "\": {\"iterations\": " << r.iterations
        << ", \"status\": \"" << to_string(r.status)
        << "\", \"relative_residual\": " << r.relative_residual
        << ", \"history\": [";
    // history[0] is ||b - A*0|| = ||b||.
    for (std::size_t k = 0; k < r.history.size(); ++k) {
        out << (k ? "," : "") << r.history[k] / r.history[0];
    }
    out << "]}";
}

template <typename MatrixType>
void write_case(std::ofstream& out, bool& first, const std::string& id,
                const std::string& label, const std::string& storage,
                const MatrixType& A, std::size_t n) {
    const Vector<double> b = A.multiply_vector(known_solution<double>(n));
    IterativeOptions<double> opt;
    opt.tolerance = kTolerance;
    opt.max_iterations = 1000000;
    const IterativeResult<double> cg = cg_solve(A, b, opt);
    const JacobiPreconditioner<double> M(A);
    const IterativeResult<double> pcg = pcg_solve(A, b, M, opt);

    out << (first ? "" : ",\n") << "  {\"id\": \"" << id << "\", \"label\": \""
        << label << "\", \"storage\": \"" << storage << "\", \"n\": " << n
        << ",\n   ";
    write_run(out, "cg", cg);
    out << ",\n   ";
    write_run(out, "pcg", pcg);
    out << "}";
    first = false;

    std::printf("%-22s n=%-5zu CG %6zu  PCG %4zu\n", id.c_str(), n,
                static_cast<std::size_t>(cg.iterations),
                static_cast<std::size_t>(pcg.iterations));
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <output.json>\n", argv[0]);
        return 2;
    }
    std::ofstream out(argv[1]);
    if (!out) {
        std::fprintf(stderr, "%s: error: cannot create '%s'\n", argv[0],
                     argv[1]);
        return 1;
    }
    out << std::scientific << std::setprecision(6);
    out << "{\"tolerance\": " << kTolerance << ",\n \"cases\": [\n";

    bool first = true;
    write_case(out, first, "laplacian_1d", "1-D Laplacian", "dense",
               laplacian_1d<double>(100), 100);
    write_case(out, first, "diag_dominant", "Diagonally dominant", "dense",
               diag_dominant<double>(200), 200);
    write_case(out, first, "badly_scaled_dense",
               "Badly scaled diagonally dominant", "dense",
               badly_scaled<double>(100), 100);
    write_case(out, first, "poisson_2d", "2-D Poisson (constant diagonal)",
               "sparse CSR", laplacian_2d_sparse<double>(30), 900);
    write_case(out, first, "poisson_2d_scaled", "Badly scaled 2-D Poisson",
               "sparse CSR",
               scale_rows_cols(laplacian_2d_sparse<double>(30)), 900);

    out << "\n ]}\n";
    out.close();
    if (!out) {
        std::fprintf(stderr, "%s: error: cannot write '%s'\n", argv[0],
                     argv[1]);
        return 1;
    }
    return 0;
}
