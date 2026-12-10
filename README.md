# Indocal

![Build](https://github.com/budimmanoj/INDOCAL/actions/workflows/build.yml/badge.svg)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)

Indocal is a C++ numerical linear algebra project maintained by [budimmanoj](https://github.com/budimmanoj/INDOCAL). It is derived from [cramer](https://github.com/cm-jones/cramer) by Cody Michael Jones ([cm-jones](https://github.com/cm-jones)).


## Features

Vector operations:

- norm (length)
- inner (dot) and cross product
- projections, reflections, and rotations

Matrix operations:

- rank, trace, and determinant
- transpose, adjoint, and inverse (if it exists)
- LU, QR, and SVD decompositions
- eigenvalues and eigenvectors (reliable for real symmetric matrices only; see [upstream fixes](#upstream-fixes))

Iterative solvers and sparse matrices ([details](#extension-iterative-solvers-cg-and-jacobi-pcg)):

- Conjugate Gradient (CG) for symmetric or Hermitian positive definite systems
- Jacobi-preconditioned Conjugate Gradient (PCG)
- sparse matrices in compressed sparse row (CSR) format, usable with both solvers

## Requirements

- C++17 compiler (e.g., GCC 7.0+, Clang 5.0+)
- CMake 3.12+
- Google Test 1.10.0+ for [unit testing](#unit-testing)
- Google Benchmark 1.6.1+ for [benchmarking](#benchmarking)

Optional:

- clang-format 10.0+ for code formatting
- clang-tidy 10.0+ for static analysis

## Build and Install

1. Clone the repository:
   ```
   git clone https://github.com/budimmanoj/INDOCAL.git
   ```

2. Create a build directory and navigate to it:
   ```
   cd INDOCAL
   mkdir build
   cd build
   ```

3. Run CMake to configure the project:
   ```
   cmake ..
   ```

4. Build the library:
   ```
   make
   ```

5. (Optional) Install the library and headers:
   ```
   sudo make install
   ```

## Usage

Include the header in your source files:

```cpp
#include <indocal>
```

Create vectors and matrices, and perform operations on them:

```cpp
#include <vector> // Not to be confused with indocal::Vector!

using namespace indocal;

Matrix<double> A(2, 2);
A(0, 0) = 1.0;
A(0, 1) = 2.0;
A(1, 0) = 3.0;
A(1, 1) = 4.0;

Vector<double> b(2);
b(0) = 5.0;
b(1) = 6.0;

Vector<double> x = A.solve(b);
std::vector<double> lambdas = A.eigenvalues();
```

## Extension: iterative solvers (CG and Jacobi-PCG)

> **Attribution.** Indocal is derived from
> [cm-jones/cramer](https://github.com/cm-jones/cramer), a GPL-3.0 library by
> Cody Michael Jones. The iterative-solver module described below was written for
> Indocal on top of it. The project was renamed from Cramer to Indocal (names in
> the sources, build files and documentation, `cramer.hpp` to `indocal.hpp`, and
> the Codecov slug in CI). Apart from that renaming, the original sources were not
> modified except for additive wiring (new targets and an
> `-DINDOCAL_COVERAGE_ASAN` option, which defaults to the upstream behaviour, in
> `CMakeLists.txt`; one `#include` line in `include/indocal.hpp`), changes to
> `.github/workflows/test.yml`, replacement of the upstream `document.yml` workflow
> by `pages.yml`, and fixes for the two upstream issues below, in
> `src/matrix.cpp` and `tests/test_vector.cpp`.
>
> New files: `include/iterative.hpp`, `include/sparse_matrix.hpp`,
> `src/iterative.cpp`, `tests/test_iterative.cpp`, `tests/test_eigen.cpp`,
> `tests/support/spd_generators.hpp`, `benchmarks/benchmark_solvers.cpp`,
> `examples/cg_example.cpp`, `examples/convergence_history.cpp`,
> `validation/export_cases.cpp`, `validation/validate_cg.m`,
> `scripts/plot_benchmarks.py`, `scripts/plot_convergence.py`,
> `examples/export_histories.cpp`, `scripts/write_status.py`,
> `scripts/prepare_site.py`, `docs/ARCHITECTURE.md`, the project site in
> `docs/site/` and the data and graphs in `results/`.

### Upstream fixes

Two upstream issues were found and fixed:

1. **Wrong expected value in a test.** `VectorTest.ComplexVectorOperations` expected a dot product of `40i`. `Vector::dot` does not conjugate, so the correct value for the test's inputs is `22i`. Only the test changed.
2. **Wrong eigen-decomposition.** `eigenvalues()` returned the matrix diagonal, and `eigenvectors()` returned vectors that were not eigenvectors (`MatrixTest.Eigenvectors` failed). The fix **covers only real symmetric matrices** (`float` and `double`, exactly symmetric).

**Non-symmetric input can still return wrong eigenvalues** and eigenvectors, as can complex input (including Hermitian). Those cases behave as they did upstream.

### What it provides

- `cg_solve(A, b, options)` - Conjugate Gradient for `A x = b`.
- `JacobiPreconditioner<T>` and `pcg_solve(A, b, M, options)` - CG preconditioned with `M = diag(A)`.
- `SparseMatrix<T>` (`include/sparse_matrix.hpp`) - compressed sparse row (CSR) storage, built from `Triplet`s (duplicates summed) or `SparseMatrix<T>::from_dense(...)`. `cg_solve`, `pcg_solve`, `JacobiPreconditioner` and the residual functions all have `SparseMatrix` overloads that run the same algorithm with `O(nnz)` work per iteration and no dense copy.
- `residual_norm`, `relative_residual_norm` - reusable diagnostics.
- `IterativeResult<T>`: solution `x`, `status` (`Converged`, `MaxIterations`, `Breakdown`), `iterations`, `absolute_residual`, `relative_residual`, and the per-iteration residual `history`.

`float`, `double`, `std::complex<float>` and `std::complex<double>` are supported. For complex types `A` must be Hermitian positive definite; the solvers use their own conjugated inner product (`p^H q`) and real-valued norms, because upstream `Vector::dot` does not conjugate. Residuals, tolerance and history are always real. The Octave validation covers the real cases only; complex support is covered by unit tests.

### Mathematics

CG minimizes the A-norm of the error over growing Krylov subspaces. In exact arithmetic it terminates in at most `n` steps. In floating point, convergence speed depends on the spectrum of `A`; the classical bound is governed by `sqrt(cond(A))`.

- **Stopping rule:** `||b - A x_k||_2 <= tolerance * ||b||_2` (Euclidean norms). The cheap recurrence residual is re-checked against the explicitly recomputed `b - A x_k` before declaring convergence, since the two drift apart in finite precision.
- **Relative residual:** `||b - A x||_2 / ||b||_2`. If `||b||_2` is zero (or below the smallest normal number of `T`) the absolute residual is returned instead; a zero right-hand side yields `x = 0`, `Converged`, 0 iterations.
- **Jacobi preconditioner:** `z = M^-1 r`, `z_i = r_i / A_ii`. Requires strictly positive, finite diagonal entries (otherwise `std::invalid_argument`).

### Assumptions and limitations

- `A` must be **symmetric positive definite**. Symmetry is verified (`O(n^2)`, can be disabled with `check_symmetry = false`). Positive definiteness cannot be verified cheaply; an indefinite matrix is reported as `Breakdown` only when the iteration actually meets `p^T A p <= 0`, which is not guaranteed.
- A small relative residual does **not** imply a small error when `A` is ill conditioned: `||x - x*|| / ||x*|| <~ cond(A) * relative_residual`.
- **Preconditioning does not always help.** Jacobi helps when diagonal entries vary widely in scale (e.g. badly scaled systems); when the diagonal is constant (e.g. the 1-D Laplacian) it is a pure scaling and gives no benefit; on well-conditioned systems the gain is small and may not repay the setup cost.
- Indocal stores matrices as `vector<vector<T>>` and reads them through `operator()`, so the *dense* overloads cost `O(n^2)` per iteration and memory. For large or sparse problems use `SparseMatrix` (below). `SparseMatrix` is a minimal CSR type for these solvers (build, element lookup, mat-vec, diagonal); it has no sparse direct solver, no incomplete-factorization preconditioners (only Jacobi), and no structure-changing operations after construction. The existing `Matrix::solve` is an unpivoted LU: fine for SPD matrices, not for general ones.
- Invalid arguments (non-square, size mismatch, bad tolerance, non-symmetric `A`, unsuitable diagonal) throw `std::invalid_argument`; non-convergence and breakdown are reported through `status`, not exceptions.

### Example

```cpp
#include "indocal.hpp"   // includes iterative.hpp
using namespace indocal;

Matrix<double> A = /* symmetric positive definite */;
Vector<double> b = /* right-hand side */;

IterativeOptions<double> opt;
opt.tolerance = 1e-10;
opt.max_iterations = 5000;

IterativeResult<double> cg = cg_solve(A, b, opt);

JacobiPreconditioner<double> M(A);
IterativeResult<double> pcg = pcg_solve(A, b, M, opt);

// cg.status, cg.iterations, cg.relative_residual, cg.history, cg.x ...
```

Sparse systems use the same calls on a `SparseMatrix`:

```cpp
std::vector<Triplet<double>> t = {{0, 0, 4.0}, {0, 1, -1.0}, {1, 0, -1.0}, {1, 1, 4.0}};
SparseMatrix<double> S(2, 2, t);                 // CSR, duplicates are summed
Vector<double> rhs(std::vector<double>{3.0, 3.0});

IterativeResult<double> r = cg_solve(S, rhs, opt);
JacobiPreconditioner<double> Ms(S);             // needs every diagonal entry stored and > 0
IterativeResult<double> rp = pcg_solve(S, rhs, Ms, opt);
```

The CG iteration is shared between dense and sparse input, so both produce the same iterates for the same matrix (checked by a unit test). The sparse symmetry check is `O(nnz log(row length))`; a stored entry `(i, j)` whose partner `(j, i)` is missing is treated as non-symmetric.

A complete program that builds a badly scaled SPD system with known solution and compares CG with PCG is in `examples/cg_example.cpp` (target `cg_example`).

### Build

Requires a C++17 compiler (GCC >= 7), CMake >= 3.12, GoogleTest; Google Benchmark is fetched automatically. (GCC 6 cannot build upstream indocal.) Only GCC 13.3 has been used to build and test this version; Clang has not been run.

```sh
cmake -S . -B build -G Ninja        # upstream defaults: -O0, coverage, AddressSanitizer
cmake --build build
```

For timing runs use an optimized build in a separate directory:

```sh
cmake -S . -B build-rel -G Ninja -DCMAKE_BUILD_TYPE=Release -DINDOCAL_COVERAGE_ASAN=OFF
cmake --build build-rel
```

### Tests

```sh
cd build && ctest --output-on-failure           # or ./test_all
./test_all --gtest_filter='*Iterative*:SparseMatrix*:Jacobi*:Pcg*:Diagnostics*'
```

The new tests build systems with a known `x_true`, set `b = A x_true`, and compare with tolerances (no exact floating-point equality). They cover small known systems, generated SPD systems (diagonally dominant, 1-D Laplacian, random `B^T B + nI`), several tolerances and iteration limits, zero right-hand sides, invalid dimensions/parameters/preconditioners, non-convergence, breakdown on an indefinite matrix, ill-conditioned (Hilbert) systems, and agreement with `Matrix::solve`.

The unmodified upstream repository fails two tests, `VectorTest.ComplexVectorOperations` and `MatrixTest.Eigenvectors`; both are fixed here (see [upstream fixes](#upstream-fixes)). `tests/test_eigen.cpp` covers the symmetric eigen fix.

### MATLAB / GNU Octave validation

The validation is separate from the library (the library never depends on MATLAB). It rebuilds the same deterministic matrices in MATLAB/Octave, solves with `A\b`, and compares against the C++ solutions and residuals.

Run these from the repository root (the directory that holds `CMakeLists.txt`):

```sh
cmake -S . -B build -G Ninja
cmake --build build --target export_validation_cases
./build/export_validation_cases out_dir
cd validation
octave-cli --eval "validate_cg('../out_dir')"
```

In MATLAB, make `validation/` the current folder and run `validate_cg('../out_dir')`.

`out_dir/summary.csv` must exist before `validate_cg` runs, so run the exporter first. The exporter creates `out_dir` (including missing parent directories) and writes `summary.csv` and one solution file per case and solver. It exits with status 1 and an error message if the directory or any file cannot be created or written.

It covers three dense and three sparse (CSR) matrices, each solved with CG and PCG. The sparse ones are 2-D Poisson systems (n = 900 and 10,000, plus a badly scaled one with n = 900) checked against MATLAB/Octave's sparse `A\b`. It prints residuals and errors per case and ends with `VALIDATION PASSED` or errors out. Complex types are covered only by unit tests, not by this script.

**MATLAB status.** The script uses only MATLAB-compatible functions (`spdiags`, `kron`, `speye`, `condest`, `load`, ...), but it has been run only in GNU Octave 8; it has not been run in MATLAB itself.

### Benchmarks

```sh
./build-rel/benchmark_solvers --benchmark_repetitions=5 --benchmark_out=results.csv --benchmark_out_format=csv
python3 scripts/plot_benchmarks.py results.csv benchmark     # needs matplotlib
```

Compares `Matrix::solve` (LU), CG, and Jacobi-PCG on two SPD families (`family 0`: diagonally dominant; `family 1`: the same matrix badly scaled) for `n` = 100, 500, 1000, 5000 (LU is `O(n^3)` on `vector<vector>`; at 5000 it takes minutes). The CSV has the time, `n`, `family`, `iters`, `rel_residual`, `converged`, and a `label` with the compiler and build flags. CG/PCG stop at a relative residual of `1e-10` while LU solves to roughly machine precision, so the times are *not* an equal-accuracy comparison; read the `rel_residual` column alongside the times. Measured numbers follow.

#### Measured results

16-thread x86-64 CPU under WSL2 (Ubuntu), GCC 13.3.0, `Release -O3 -DNDEBUG`, C++17, no coverage/ASan. Each case was run in 5 repetitions; the table gives the median and standard deviation of wall time. Raw data (every repetition plus mean/median/stddev/cv rows): [results/benchmark_solvers_5reps.csv](results/benchmark_solvers_5reps.csv); graphs (median, with stddev error bars): `results/benchmark_time.png`, `results/benchmark_iters.png`. Family 0 is the diagonally dominant matrix, family 1 the same matrix badly scaled. CG/PCG stop at a relative residual of `1e-10`, while LU solves to roughly machine precision, so the timings are not an equal-accuracy comparison. The benchmark machine was not otherwise idle-controlled: some cases vary noticeably between repetitions (e.g. CG and PCG at n=5000, family 0, have a standard deviation of 20-30% of the median), so treat differences of that size as noise. LU at n=5000 takes ~4 minutes per solve and ~1 GB of memory.

| solver | family | n | median time (ms) | stddev (ms) | iters | rel. residual |
|---|---|---|---|---|---|---|
| LU | 0 | 100 | 0.2661 | 0.0044 | 0 | 7.14e-16 |
| LU | 1 | 100 | 0.2634 | 0.0046 | 0 | 6.60e-16 |
| LU | 0 | 500 | 33.93 | 0.7 | 0 | 1.26e-15 |
| LU | 1 | 500 | 33.83 | 0.45 | 0 | 1.37e-15 |
| LU | 0 | 1000 | 341.1 | 3 | 0 | 1.74e-15 |
| LU | 1 | 1000 | 341.1 | 7.4 | 0 | 2.03e-15 |
| LU | 0 | 5000 | 2.243e+05 | 7.9e+03 | 0 | 3.84e-15 |
| LU | 1 | 5000 | 2.62e+05 | 3.6e+04 | 0 | 4.05e-15 |
| CG | 0 | 100 | 0.3923 | 0.014 | 13 | 9.47e-11 |
| CG | 1 | 100 | 25.1 | 0.55 | 991 | 6.04e-11 |
| CG | 0 | 500 | 12.18 | 0.45 | 15 | 5.64e-11 |
| CG | 1 | 500 | 3195 | 57 | 4570 | 8.66e-11 |
| CG | 0 | 1000 | 49.14 | 1.2 | 15 | 5.56e-11 |
| CG | 1 | 1000 | 1.618e+04 | 1e+02 | 5567 | 8.81e-11 |
| CG | 0 | 5000 | 1347 | 2.8e+02 | 16 | 4.62e-11 |
| CG | 1 | 5000 | 5.272e+05 | 2.4e+03 | 7208 | 9.61e-11 |
| PCG | 0 | 100 | 0.3199 | 0.002 | 11 | 1.77e-11 |
| PCG | 1 | 100 | 0.317 | 0.0024 | 11 | 7.68e-11 |
| PCG | 0 | 500 | 9.75 | 0.18 | 12 | 1.32e-11 |
| PCG | 1 | 500 | 9.787 | 0.053 | 12 | 5.27e-11 |
| PCG | 0 | 1000 | 40.31 | 1.1 | 12 | 1.40e-11 |
| PCG | 1 | 1000 | 39.86 | 0.92 | 12 | 4.30e-11 |
| PCG | 0 | 5000 | 965.8 | 3.1e+02 | 11 | 5.71e-11 |
| PCG | 1 | 5000 | 1023 | 25 | 12 | 7.56e-11 |

What this shows (and does not):

- On the well-conditioned family (0), CG and PCG converge in 11-16 iterations. At n=1000 they are about 6.9x (CG) and 8.5x (PCG) faster than LU, and at n=5000 about 170x and 230x (about 1.3 s and 1.0 s versus 224 s), in each case to a looser residual. PCG saves only 2-5 iterations there; its time saving (roughly 18-28%) is within the run-to-run noise at n=5000.
- On the badly scaled family (1), CG needs 991-7208 iterations (25 ms at n=100 up to about 527 s at n=5000), while PCG needs 11-12 iterations (0.3 ms up to about 1 s), because Jacobi removes the row/column scaling exactly. This is the best case for Jacobi and a constructed example; it says nothing about arbitrary matrices.
- LU time does not depend on the conditioning, as expected for a direct method; at n=5000 the two families differ (224 s vs 262 s) mainly through run-to-run variation (stddev 8 s and 36 s).

#### Sparse results

Same machine and build as above, 5 repetitions, median and standard deviation. Raw data: [results/benchmark_sparse_5reps.csv](results/benchmark_sparse_5reps.csv); graph: `results/benchmark_sparse.png`. Systems are the 2-D Poisson matrix on an `m x m` grid (family 2, `n = m^2`, about 5 nonzeros per row) and the same matrix badly scaled (family 3). `DenseCG2D` is the *dense* CG overload run on a dense copy of the very same matrix, so dense and sparse do identical iterations (see the `iters` column) and differ only in storage and per-iteration cost. CG/PCG stop at a relative residual of `1e-10`. Dense runs exist only for `n <= 900`; family 3 sparse stops at `n = 10,000` (CG needs about 56,000 iterations there).

| solver | family | n | nnz | median time (ms) | stddev (ms) | iters | rel. residual |
|---|---|---|---|---|---|---|---|
| DenseCG2D | 2 | 100 | 460 | 0.8409 | 0.014 | 36 | 6.89e-11 |
| SparseCG | 2 | 100 | 460 | 0.01994 | 0.00061 | 36 | 6.89e-11 |
| SparsePCG | 2 | 100 | 460 | 0.0212 | 0.0007 | 36 | 6.89e-11 |
| DenseCG2D | 2 | 900 | 4380 | 209.3 | 2.9 | 98 | 7.44e-11 |
| SparseCG | 2 | 900 | 4380 | 0.5684 | 0.0089 | 98 | 7.44e-11 |
| SparsePCG | 2 | 900 | 4380 | 0.5732 | 0.015 | 98 | 7.44e-11 |
| SparseCG | 2 | 10000 | 49600 | 18.45 | 0.79 | 279 | 9.99e-11 |
| SparsePCG | 2 | 10000 | 49600 | 18.9 | 0.4 | 279 | 9.99e-11 |
| SparseCG | 2 | 40000 | 199200 | 150 | 3.7 | 513 | 9.66e-11 |
| SparsePCG | 2 | 40000 | 199200 | 153.3 | 12 | 513 | 9.66e-11 |
| SparseCG | 2 | 99856 | 498016 | 750.6 | 34 | 918 | 9.66e-11 |
| SparsePCG | 2 | 99856 | 498016 | 813.4 | 46 | 918 | 9.66e-11 |
| DenseCG2D | 3 | 100 | 460 | 25.15 | 0.3 | 1121 | 6.96e-11 |
| SparseCG | 3 | 100 | 460 | 0.5843 | 0.0048 | 1121 | 6.96e-11 |
| SparsePCG | 3 | 100 | 460 | 0.02116 | 0.00042 | 36 | 5.65e-11 |
| DenseCG2D | 3 | 900 | 4380 | 2.82e+04 | 2.9e+02 | 13420 | 9.95e-11 |
| SparseCG | 3 | 900 | 4380 | 77.99 | 2 | 13420 | 9.95e-11 |
| SparsePCG | 3 | 900 | 4380 | 0.5832 | 0.011 | 101 | 9.35e-11 |
| SparseCG | 3 | 10000 | 49600 | 3669 | 81 | 56059 | 9.80e-11 |
| SparsePCG | 3 | 10000 | 49600 | 20.63 | 0.33 | 309 | 9.44e-11 |

What this shows (and does not):

- Storage format alone: with identical iteration counts, sparse CG is about 42x faster than dense CG at n=100 and about 370x at n=900 (209 ms versus 0.57 ms). The gap grows with `n` because dense costs `O(n^2)` per iteration and sparse `O(nnz)`.
- Sparse CG solves a 99,856-unknown system (about 500,000 nonzeros) in roughly 0.75 s; a dense matrix of that size would need about 80 GB, so this size is only reachable with `SparseMatrix`.
- On the plain Poisson matrix the diagonal is constant, so Jacobi is a pure scaling: PCG takes exactly the same iterations as CG and is not faster (the small timing differences are within the standard deviation).
- On the badly scaled Poisson matrix Jacobi removes the scaling: at n=10,000, 309 PCG iterations versus 56,059 for CG (about 20 ms versus 3.7 s). As before, this is a constructed best case for Jacobi, not a general result.
- Poisson matrices need `O(m) = O(sqrt(n))` CG iterations, so time grows faster than `nnz`; incomplete-Cholesky or multigrid preconditioning would do better and are not implemented.

#### Convergence history

Relative residual per iteration (from `IterativeResult::history`) for the badly scaled sparse system with n = 900 (family 3), stopping at `1e-10`:

![CG versus Jacobi-PCG residual history](results/convergence_badly_scaled_900.png)

To regenerate it (data: [results/convergence_badly_scaled_900.csv](results/convergence_badly_scaled_900.csv)):

```sh
./build-rel/convergence_history results/convergence_badly_scaled_900.csv
python3 scripts/plot_convergence.py results/convergence_badly_scaled_900.csv results/convergence_badly_scaled_900.png
```

## Unit Testing

Indocal uses [Google Test](https://github.com/google/googletest) for unit testing. To run the unit tests, first [build](#build-and-install) the project, and then execute the following command inside the `build` directory:

```sh
ctest
```

## Benchmarking

Indocal uses [Google Benchmark](https://github.com/google/benchmark) for benchmarking. To run the benchmarks, follow these steps:

1. Build the benchmarks (if not already built):
   ```
   cmake --build build --target benchmark_matrix benchmark_vector benchmark_solvers
   ```

2. Run the benchmarks:
   ```
   cd build
   ./benchmark_matrix
   ./benchmark_vector
   ./benchmark_solvers
   ```

`benchmark_solvers` compares LU, CG and PCG; its largest cases take minutes each. For meaningful timings use an optimized build, as described with the measured results in [Benchmarks](#benchmarks) above.

## Documentation

API documentation can be generated with [Doxygen](https://www.doxygen.nl/) using the included `Doxyfile` (`doxygen Doxyfile`). A design overview is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The project site (source and preview instructions in [docs/site](docs/site/README.md)) is published to GitHub Pages with the API documentation under `/api/`.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for details on how to contribute.

## License

Indocal is licensed under the [GNU General Public License v3.0](LICENSE). It is a derivative of [cramer](https://github.com/cm-jones/cramer) (GPL-3.0, by Cody Michael Jones, [cm-jones](https://github.com/cm-jones)), so it must remain under the GPL.
