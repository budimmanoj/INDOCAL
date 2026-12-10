// SPDX-License-Identifier: GPL-3.0-or-later
// Author: budimmanoj (https://github.com/budimmanoj/INDOCAL)
//
// Writes CG / PCG solutions for the deterministic validation cases so that
// validation/validate_cg.m can compare them with MATLAB/Octave's A\b.
// Usage: export_validation_cases <output-directory>
// The directory is created if needed. Exit code: 0 on success, 1 if the
// directory or an output file cannot be created or written, 2 on bad usage.

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <system_error>

#include "iterative.hpp"
#include "support/spd_generators.hpp"

using namespace indocal;
using namespace indocal::testing_support;

// Opens an output file, or throws naming the path.
static std::ofstream open_output(const std::string& path) {
    std::ofstream f(path);
    if (!f) {
        throw std::runtime_error("cannot create output file '" + path + "'");
    }
    f << std::setprecision(17);
    return f;
}

// Flushes and closes, so that a failed write (e.g. disk full) is not silent.
static void close_output(std::ofstream& f, const std::string& path) {
    f.close();
    if (!f) {
        throw std::runtime_error("cannot write output file '" + path + "'");
    }
}

static void write_vec(const std::string& path, const Vector<double>& x) {
    std::ofstream f = open_output(path);
    for (std::size_t i = 0; i < x.size(); ++i) f << x[i] << "\n";
    close_output(f, path);
}

static void export_cases(const std::string& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec || !std::filesystem::is_directory(dir)) {
        throw std::runtime_error("cannot create output directory '" + dir +
                                 "'" + (ec ? ": " + ec.message() : ""));
    }

    const std::string summary_path = dir + "/summary.csv";
    std::ofstream summary = open_output(summary_path);
    summary << "case,method,iterations,status,relative_residual\n";

    // Runs CG and PCG on one system (dense or sparse) and records the results.
    auto run = [&](const std::string& name, const auto& A, std::size_t n) {
        Vector<double> b = A.multiply_vector(known_solution<double>(n));
        IterativeOptions<double> opt;
        opt.tolerance = 1e-12;
        opt.max_iterations = 50000;
        auto cg = cg_solve(A, b, opt);
        JacobiPreconditioner<double> M(A);
        auto pcg = pcg_solve(A, b, M, opt);
        write_vec(dir + "/" + name + "_cg.csv", cg.x);
        write_vec(dir + "/" + name + "_pcg.csv", pcg.x);
        summary << name << ",cg," << cg.iterations << ","
                << to_string(cg.status) << "," << cg.relative_residual << "\n";
        summary << name << ",pcg," << pcg.iterations << ","
                << to_string(pcg.status) << "," << pcg.relative_residual << "\n";
    };

    // Dense cases.
    run("laplacian_1d_100", laplacian_1d<double>(100), 100);
    run("diag_dominant_200", diag_dominant<double>(200), 200);
    run("badly_scaled_100", badly_scaled<double>(100), 100);
    // Sparse (CSR) cases: 2-D Poisson on an m x m grid, n = m^2.
    run("laplacian_2d_30", laplacian_2d_sparse<double>(30), 900);
    run("badly_scaled_2d_30",
        scale_rows_cols(laplacian_2d_sparse<double>(30)), 900);
    run("laplacian_2d_100", laplacian_2d_sparse<double>(100), 10000);
    close_output(summary, summary_path);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <output-dir>\n", argv[0]);
        return 2;
    }
    try {
        export_cases(argv[1]);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s: error: %s\n", argv[0], e.what());
        return 1;
    }
    return 0;
}
