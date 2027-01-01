# required cmake version
cmake_minimum_required(VERSION 3.24)
set(CMAKE_CXX_STANDARD 17)

if(WIN32)
    set(CMAKE_CXX_COMPILER "icx-cl")
    set(CMAKE_C_COMPILER "icx-cl")
else()
    set(CMAKE_CXX_COMPILER "icpx")
    set(CMAKE_C_COMPILER "icx")
endif()

# Set default build type to Release before project() initializes the toolchain.
if(NOT DEFINED CMAKE_BUILD_TYPE OR CMAKE_BUILD_TYPE STREQUAL "")
    message(STATUS "Default CMAKE_BUILD_TYPE not set using Release")
    set(CMAKE_BUILD_TYPE "Release" CACHE
        STRING "Choose the type of build, options are: None Debug Release RelWithDebInfo MinSizeRel"
        FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
project(Aila C CXX)

# ============================================================
# Build options
# ============================================================
option(AILA_ENABLE_SYCL_PCH
    "Enable bundled SYCL precompiled headers for IntelLLVM Ninja builds" ON)
if(AILA_ENABLE_SYCL_PCH AND WIN32 AND MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    set(CMAKE_DEPFILE_FLAGS_CXX "-QMMD -QMT <OBJECT> -QMF <DEP_FILE>")
endif()

option(AILA_ENABLE_COMPILER_CACHE "Enable sccache/ccache compiler launcher if available" OFF)
if(AILA_ENABLE_COMPILER_CACHE AND NOT CMAKE_CXX_COMPILER_LAUNCHER)
    find_program(AILA_CCACHE_PROGRAM NAMES sccache ccache)
    if(AILA_CCACHE_PROGRAM)
        message(STATUS "Aila: enabling compiler cache via ${AILA_CCACHE_PROGRAM}")
        set(CMAKE_CXX_COMPILER_LAUNCHER "${AILA_CCACHE_PROGRAM}")
        set(CMAKE_C_COMPILER_LAUNCHER "${AILA_CCACHE_PROGRAM}")
    endif()
endif()

option(AILA_ENABLE_ONEDNN_PREFILL
    "Enable optional oneDNN s4_ba prefill" OFF)
option(AILA_SYCL_AOT_DG2
    "Compile Aila + Aurex SYCL/ESIMD kernels AOT for Intel Arc DG2 (A770)" OFF)
option(AILA_SYCL_NO_RDC
    "Disable SYCL relocatable device code (-fno-sycl-rdc) so AOT ocloc runs per-TU in parallel and links in seconds" ON)
set(AILA_SYCL_DEVICE_CODE_SPLIT "per_kernel" CACHE STRING
    "SYCL device code split mode (per_kernel, per_source, auto, off)")
set(AILA_SYCL_MAX_PARALLEL_LINK_JOBS "16" CACHE STRING
    "Max parallel device-code link jobs passed to -fsycl-max-parallel-link-jobs (0 = compiler default)")

# ============================================================
# Version & Build Identity
# ============================================================
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.txt" AILA_VERSION_RAW)
string(STRIP "${AILA_VERSION_RAW}" AILA_PUBLIC_API_VERSION)
if(NOT AILA_PUBLIC_API_VERSION MATCHES "^[0-9]+\\.[0-9]+\\.[0-9]+$")
    message(FATAL_ERROR "Invalid VERSION.txt file contents: '${AILA_PUBLIC_API_VERSION}'")
endif()
set_property(DIRECTORY APPEND PROPERTY
    CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION.txt")
set(AILA_PUBLIC_ABI_VERSION "1")
add_compile_definitions("AILA_VERSION=\"${AILA_PUBLIC_API_VERSION}\"")
find_package(Git QUIET)

function(aila_register_git_configure_dependency git_path_name)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse --git-path "${git_path_name}"
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE path_result
        OUTPUT_VARIABLE metadata_path
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(NOT path_result EQUAL 0 OR metadata_path STREQUAL "")
        return()
    endif()

    cmake_path(SET metadata_path NORMALIZE "${metadata_path}")
    if(NOT IS_ABSOLUTE "${metadata_path}")
        cmake_path(
            ABSOLUTE_PATH metadata_path
            BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            NORMALIZE
        )
    endif()
    if(EXISTS "${metadata_path}")
        set_property(DIRECTORY APPEND PROPERTY
            CMAKE_CONFIGURE_DEPENDS "${metadata_path}")
    endif()
endfunction()

if(Git_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" rev-parse HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE AILA_GIT_REVISION_RESULT
        OUTPUT_VARIABLE AILA_GIT_REVISION
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    aila_register_git_configure_dependency(HEAD)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" symbolic-ref -q HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        RESULT_VARIABLE AILA_GIT_SYMBOLIC_REF_RESULT
        OUTPUT_VARIABLE AILA_GIT_SYMBOLIC_REF
        ERROR_QUIET
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(AILA_GIT_SYMBOLIC_REF_RESULT EQUAL 0)
        aila_register_git_configure_dependency("${AILA_GIT_SYMBOLIC_REF}")
    endif()
    aila_register_git_configure_dependency(packed-refs)
endif()
string(LENGTH "${AILA_GIT_REVISION}" AILA_GIT_REVISION_LENGTH)
if(NOT Git_FOUND OR
   NOT AILA_GIT_REVISION_RESULT EQUAL 0 OR
   NOT AILA_GIT_REVISION MATCHES "^[0-9a-fA-F]+$" OR
   NOT AILA_GIT_REVISION_LENGTH EQUAL 40)
    set(AILA_GIT_REVISION "git-unavailable")
    message(WARNING
        "Git revision is unavailable; using deterministic AILA_BUILD_ID fallback")
endif()
set(AILA_BUILD_ID
    "aila-${AILA_PUBLIC_API_VERSION}-abi${AILA_PUBLIC_ABI_VERSION}-${AILA_GIT_REVISION}")
add_library(AilaBuildIdentity INTERFACE)
target_compile_definitions(AilaBuildIdentity INTERFACE
    "AILA_BUILD_ID=\"${AILA_BUILD_ID}\"")

# ============================================================
# Toolchain validation
# ============================================================
if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    message(FATAL_ERROR "Aila requires the Intel oneAPI DPC++/C++ Compiler")
endif()

if(CMAKE_CXX_COMPILER_VERSION VERSION_LESS "2026.1")
    message(FATAL_ERROR "Aila requires IntelLLVM >= 2026.1")
endif()

# ============================================================
# Modular build configuration
# ============================================================
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaCompilerOptions.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaRuntimeDllSelection.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaSyclPch.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaHostTargets.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaTestHelpers.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaLibraries.cmake")

enable_testing()
add_subdirectory(tests)

if(WIN32)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/AilaRuntimeStaging.cmake")
endif()
