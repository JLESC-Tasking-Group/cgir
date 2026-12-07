# CMake Minimum version
cmake_minimum_required(VERSION 3.10)
include(CTest)

# Project name
project(tests)

# list of tests
set(TEST_SOURCES
    pack.cc
    pack-random.cc
    sequence.cc
    critical-path.cc
    h2d-distribute.cc
)

# Tests that compile and run a program, so they need the LLVM-backed passes
# (prog-fuse / jit); without USE_LLVM those abort by design.
if (USE_LLVM)
    list(APPEND TEST_SOURCES
        prog-fuse.cc
        prog-fuse-device-residency.cc
        jit-entry-shape.cc
        noalias-footprint.cc
    )
endif()

# Loop over each test source file
foreach(TEST_FILE ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST_FILE} NAME_WE)
    add_executable(${TEST_NAME} ${TEST_FILE})
    target_link_libraries(${TEST_NAME} PRIVATE ${CGIR})
    add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endforeach()

# pack and pack-random check the coarsest partition: the refinement's, not always the greedy
# packing's (CGIR_PACK_STRATEGY default)
set_tests_properties(pack pack-random PROPERTIES ENVIRONMENT CGIR_PACK_STRATEGY=refinement)
