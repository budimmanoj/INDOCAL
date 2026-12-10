cmake_minimum_required(VERSION 3.12)
project(indocal VERSION 0.1.0 LANGUAGES CXX)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Coverage + AddressSanitizer (upstream default: ON). Configure with
# -DINDOCAL_COVERAGE_ASAN=OFF -DCMAKE_BUILD_TYPE=Release for meaningful
# benchmark timings.
option(INDOCAL_COVERAGE_ASAN "Build with --coverage -O0 and AddressSanitizer" ON)
if(INDOCAL_COVERAGE_ASAN)
    add_compile_options(--coverage -g -O0)
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} --coverage")

    # Enable AddressSanitizer
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsanitize=address")
    set(CMAKE_LINKER_FLAGS "${CMAKE_LINKER_FLAGS} -fsanitize=address")
endif()

# Find dependencies
find_package(Threads REQUIRED)
find_package(GTest REQUIRED)

# Include directories
include_directories(
    ${GTEST_INCLUDE_DIRS}
    include
)

# indocal library
add_library(indocal STATIC
    src/matrix.cpp
    src/vector.cpp
    src/iterative.cpp
)
target_include_directories(indocal PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(indocal PRIVATE
    Threads::Threads
)

# Enable testing
enable_testing()

# Add test executable
add_executable(test_all
    tests/test_vector.cpp
    tests/test_matrix.cpp
    tests/test_iterative.cpp
    tests/test_eigen.cpp
)
target_link_libraries(test_all
    PRIVATE
    indocal
    GTest::GTest
    GTest::Main
)
target_include_directories(test_all PRIVATE tests)
add_test(NAME test_all COMMAND test_all)

# Benchmarking
include(FetchContent)
FetchContent_Declare(
    benchmark
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.6.1
)
set(BENCHMARK_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(benchmark)

# Add matrix benchmark executable
add_executable(benchmark_matrix 
    benchmarks/benchmark_matrix.cpp
)
target_link_libraries(benchmark_matrix PRIVATE 
    indocal
    benchmark::benchmark 
    benchmark::benchmark_main
)

# Add vector benchmark executable
add_executable(benchmark_vector
    benchmarks/benchmark_vector.cpp
)
target_link_libraries(benchmark_vector PRIVATE 
    indocal
    benchmark::benchmark 
    benchmark::benchmark_main
)

# Iterative solver benchmark (LU vs CG vs PCG)
if(INDOCAL_COVERAGE_ASAN)
    set(INDOCAL_BUILD_INFO "${CMAKE_BUILD_TYPE}+coverage+asan -O0")
else()
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _indocal_bt)
    set(INDOCAL_BUILD_INFO "${CMAKE_BUILD_TYPE} ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_indocal_bt}} std=c++17")
endif()
add_executable(benchmark_solvers benchmarks/benchmark_solvers.cpp)
target_include_directories(benchmark_solvers PRIVATE tests)
target_compile_definitions(benchmark_solvers PRIVATE
    INDOCAL_BUILD_INFO="${INDOCAL_BUILD_INFO}")
target_link_libraries(benchmark_solvers PRIVATE
    indocal
    benchmark::benchmark
    benchmark::benchmark_main
)

# MATLAB/Octave validation data exporter (library itself never needs MATLAB)
add_executable(export_validation_cases validation/export_cases.cpp)
target_include_directories(export_validation_cases PRIVATE tests)
target_link_libraries(export_validation_cases PRIVATE indocal)

# CG / PCG example
add_executable(cg_example examples/cg_example.cpp)
target_link_libraries(cg_example PRIVATE indocal)

# Residual-history CSV for scripts/plot_convergence.py
add_executable(convergence_history examples/convergence_history.cpp)
target_include_directories(convergence_history PRIVATE tests)
target_link_libraries(convergence_history PRIVATE indocal)

# Residual histories (JSON) for the project site in docs/site
add_executable(export_histories examples/export_histories.cpp)
target_include_directories(export_histories PRIVATE tests)
target_link_libraries(export_histories PRIVATE indocal)

# Make sure all targets are built by default
add_custom_target(build_all ALL DEPENDS indocal test_all benchmark_matrix benchmark_vector
    benchmark_solvers export_validation_cases cg_example convergence_history
    export_histories)
