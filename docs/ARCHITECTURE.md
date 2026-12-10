# Architecture report: Indocal (indocal base + iterative-solver extension)

Project: [budimmanoj/INDOCAL](https://github.com/budimmanoj/INDOCAL).
Everything described under "Extension" is added code. The edits to upstream files,
including the rename from Cramer, are listed at the end.

## 1. Existing capabilities (upstream)

- `indocal::Matrix<T>` and `indocal::Vector<T>`, templates over `float`, `double`,
  `std::complex<float>`, `std::complex<double>` (explicitly instantiated at the end of
  `src/matrix.cpp` / `src/vector.cpp`).
- `Matrix`: arithmetic, `multiply_vector`, structure predicates (`is_symmetric`, ...),
  `det`, `inverse`, `lu`, `qr`, `svd`, `eigenvalues`, `eigenvectors`, `exp`, `pow`,
  `sqrt`, `log`, and the direct solver `solve(b)` (LU, forward/back substitution).
- `Vector`: arithmetic, `dot`, `norm`, `cross`, projections, elementwise operations.
- Storage: `Matrix` is `std::vector<std::vector<T>>` (non-contiguous rows, private).
  Element access is through the out-of-line `operator()`.
- Existing direct solver `Matrix::solve` is not duplicated; the new solvers are
  iterative and independent of it (it is used only as a reference in tests/benchmarks).

## 2. Conventions

- C++17, 4-space indent (`.clang-format`), namespace `indocal`, snake_case methods.
- SPDX header `// SPDX-License-Identifier: GPL-3.0-or-later` on C++ sources.
- Declarations + Doxygen comments in `include/`, definitions in `src/`, explicit
  template instantiation at the bottom of the `.cpp`.
- Errors: `std::invalid_argument` for bad arguments, `std::runtime_error` otherwise.
- Tests: GoogleTest `TEST_F` + `EXPECT_NEAR`. Benchmarks: Google Benchmark.

## 3. Build and test

```sh
cmake -S . -B build -G Ninja && cmake --build build && (cd build && ctest)
```

Needs a C++17 compiler (GCC 6 fails: `if constexpr`, structured bindings), CMake >= 3.12,
GoogleTest; Google Benchmark v1.6.1 is fetched with FetchContent (needs network + git).
Upstream flags are `--coverage -O0 -fsanitize=address` (kept as the default; see the
`INDOCAL_COVERAGE_ASAN` option for optimized builds).

Baseline measured before any change (GCC 13.3, Debug): 86 tests, 84 pass. The two
failures, `VectorTest.ComplexVectorOperations` and `MatrixTest.Eigenvectors`, were
upstream issues and have since been fixed (section 6). Only GCC 13.3 has been run;
Clang has not been tested.

## 4. Integration points used

| Need | Where |
|---|---|
| New public API | `include/iterative.hpp` (+ one include line in `include/indocal.hpp`) |
| Sparse storage | `include/sparse_matrix.hpp` (header-only CSR `SparseMatrix<T>`) |
| Implementation | `src/iterative.cpp`, added to the `indocal` library target |
| Tests | `tests/test_iterative.cpp`, added to `test_all` |
| Test-system generators | `tests/support/spd_generators.hpp` (header-only) |
| Benchmarks | `benchmarks/benchmark_solvers.cpp` |
| Validation (MATLAB/Octave) | `validation/export_cases.cpp`, `validation/validate_cg.m` |

The solvers are free functions taking `const Matrix<T>&` / `const Vector<T>&`, so
`Matrix` itself is untouched (backward compatible). Inside the iteration, working vectors
are plain `std::vector<T>` allocated once; the matrix is read in place (no copies).

## 5. Compatibility and numerical limitations

- `Matrix`/`Vector` storage makes every mat-vec `O(n^2)` with a function call per element;
  upstream has no sparse type. The dense solver overloads are therefore `O(n^2)` per iteration;
  `include/sparse_matrix.hpp` adds a small CSR type (`O(nnz)` per iteration) with solver overloads.
- `Vector::dot` does not conjugate and `Vector::norm` returns a complex value for complex
  `T`, so the solvers do not use them; they use their own conjugated inner product
  `p^H q` and a real-valued 2-norm.
- `Matrix::is_symmetric` uses exact `==`, so the solvers use their own tolerance-based
  symmetric/Hermitian check.
- `Matrix::solve` uses LU **without pivoting** (and allocates `L`, `U`): adequate for SPD
  matrices, unreliable in general. It is `O(n^3)`; at n = 5000 it takes about four minutes (median 224 s here) and
  ~1 GB per call.
- CG assumes symmetric/Hermitian positive definite `A`. Positive definiteness cannot be
  checked cheaply; non-SPD input is detected only when the iteration hits `Re p^H A p <= 0`.
- Small relative residual does not imply small error for ill-conditioned `A`
  (`error <~ cond(A) * residual`).

## 6. Upstream files edited

Upstream is [cm-jones/cramer](https://github.com/cm-jones/cramer). The project was
renamed from Cramer to Indocal: namespace, project and option names, documentation,
`include/cramer.hpp` to `include/indocal.hpp`, and the Codecov slug in CI.

Beyond the rename:

- `src/matrix.cpp`: `eigenvalues()` and `eigenvectors()` use cyclic Jacobi rotations
  for real symmetric input. Non-symmetric and complex input take the unchanged
  upstream code and can still return wrong results.
- `tests/test_vector.cpp`: corrected the expected dot product in
  `ComplexVectorOperations` from `40i` to `22i`.
- `CMakeLists.txt`: new sources/targets, `INDOCAL_COVERAGE_ASAN` option (default ON =
  upstream behaviour), `tests/` include dir.
- `include/indocal.hpp`: `#include "iterative.hpp"`.
- `.github/workflows/test.yml`: extra steps for the iterative tests and new programs;
  Codecov upload only when its token is set.
- `.github/workflows/document.yml`: replaced by `pages.yml`, which publishes the site in
  `docs/site/` with the Doxygen output under `/api/`.
- `.gitignore`: entries for the generated site files.
- `README.md`: new sections; fixed benchmark instructions that named a non-existent
  `benchmark_all` target.
