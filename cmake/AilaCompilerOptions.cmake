include_guard(GLOBAL)

# ============================================================
# Target-scoped compiler options (no global CMAKE_CXX_FLAGS
# fast-math mutations and no global include_directories()).
# ============================================================

if(WIN32)
    get_filename_component(AILA_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    get_filename_component(AILA_COMPILER_ROOT "${AILA_COMPILER_BIN_DIR}/.." ABSOLUTE)
endif()

# Precise floating-point semantics for host targets and SYCL host-side
# reference/driver targets (prevents IntelLLVM from folding std::isfinite()
# or assuming finite-math-only).
add_library(AilaPreciseFpOptions INTERFACE)
if(MSVC)
    target_compile_options(AilaPreciseFpOptions INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/fp:precise>
    )
else()
    target_compile_options(AilaPreciseFpOptions INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:-fno-fast-math>
    )
endif()

# Host-only C++17 compilation options with precise floating-point semantics.
# Link PRIVATE on host libraries that SYCL libraries also depend on so
# -fno-sycl and /fp:precise (-fno-fast-math) never leak into SYCL kernel TUs.
add_library(AilaHostOptions INTERFACE)
target_compile_features(AilaHostOptions INTERFACE cxx_std_17)
target_link_libraries(AilaHostOptions INTERFACE AilaPreciseFpOptions)
if(WIN32)
    target_compile_definitions(AilaHostOptions INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
    target_compile_options(AilaHostOptions INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/EHsc>
    )
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "IntelLLVM")
    # Note: Do NOT add -fno-sycl to INTERFACE_LINK_OPTIONS on AilaHostOptions.
    # CMake propagates INTERFACE_LINK_OPTIONS from PRIVATE static-library
    # dependencies to downstream executables, which would append -fno-sycl to
    # SYCL executables and disable sycl-post-link/device-code linking.
    target_compile_options(AilaHostOptions INTERFACE
        -fno-sycl
        -Wno-unused-command-line-argument
    )
    if(WIN32)
        target_link_directories(AilaHostOptions INTERFACE "${AILA_COMPILER_ROOT}/lib")
    endif()
endif()

# SYCL backend & RDC configuration.
set(AILA_SYCL_BACKEND_OPTS
    "-Xfinalizer -SBIDBundle -Xfinalizer -SWSBDepReduction -Xfinalizer -nopresched -Xfinalizer -twoSrcBundleBCR")
if(AILA_SYCL_AOT_DG2)
    set(AILA_SYCL_XS_ARG
        "SHELL:-Xs \"-device dg2 -options \\\"-ze-intel-enable-auto-large-GRF-mode ${AILA_SYCL_BACKEND_OPTS}\\\"\"")
else()
    set(AILA_SYCL_XS_ARG
        "SHELL:-Xs \"${AILA_SYCL_BACKEND_OPTS}\"")
endif()

set(AILA_SYCL_USE_NO_RDC OFF)
if(AILA_SYCL_NO_RDC AND AILA_SYCL_AOT_DG2)
    set(AILA_SYCL_USE_NO_RDC ON)
endif()

set(AILA_SYCL_RDC_COMPILE_OPTS)
set(AILA_SYCL_LINK_OPTS -fsycl)
if(AILA_SYCL_USE_NO_RDC)
    # With -fno-sycl-rdc under DG2 AOT, ocloc runs per-TU during compilation (-c), producing
    # final device binaries inside each .obj. Linking uses plain -fsycl to avoid Windows
    # icx-cl 2026.2 'error: empty table'.
    list(APPEND AILA_SYCL_RDC_COMPILE_OPTS -fno-sycl-rdc "${AILA_SYCL_XS_ARG}")
else()
    # Under JIT (AILA_SYCL_AOT_DG2=OFF) or explicit RDC AOT (AILA_SYCL_NO_RDC=OFF),
    # sycl-post-link and clang-offload-wrapper run at link time, and icx-cl ignores -Xs
    # during -c. Always forward target/backend options on the link line so -Xfinalizer
    # flags are preserved.
    if(AILA_SYCL_AOT_DG2)
        list(APPEND AILA_SYCL_LINK_OPTS -fsycl-targets=spir64_gen)
    endif()
    list(APPEND AILA_SYCL_LINK_OPTS "${AILA_SYCL_XS_ARG}")
    list(APPEND AILA_SYCL_LINK_OPTS "-fsycl-device-code-split=${AILA_SYCL_DEVICE_CODE_SPLIT}")
    if(AILA_SYCL_MAX_PARALLEL_LINK_JOBS GREATER 0)
        list(APPEND AILA_SYCL_LINK_OPTS
            "-fsycl-max-parallel-link-jobs=${AILA_SYCL_MAX_PARALLEL_LINK_JOBS}")
    endif()
endif()

set(AILA_SYCL_SPLIT_OPT "-fsycl-device-code-split=${AILA_SYCL_DEVICE_CODE_SPLIT}")

add_library(AilaSyclOptions INTERFACE)
target_compile_features(AilaSyclOptions INTERFACE cxx_std_17)
if(WIN32)
    target_compile_definitions(AilaSyclOptions INTERFACE NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
target_compile_options(AilaSyclOptions INTERFACE
    -fsycl
    $<$<BOOL:${AILA_SYCL_AOT_DG2}>:-fsycl-targets=spir64_gen>
    ${AILA_SYCL_RDC_COMPILE_OPTS}
    ${AILA_SYCL_SPLIT_OPT}
    $<$<BOOL:${MSVC}>:-fsycl-default-sub-group-size=16>
    $<$<AND:$<BOOL:${MSVC}>,$<COMPILE_LANGUAGE:CXX>>:/EHsc>
)
target_link_options(AilaSyclOptions INTERFACE
    ${AILA_SYCL_LINK_OPTS}
)
if(WIN32 AND MSVC)
    get_filename_component(AILA_SYCL_COMPILER_BIN_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
    file(GLOB AILA_SYCL_CANDIDATE_DLLS LIST_DIRECTORIES FALSE
        "${AILA_SYCL_COMPILER_BIN_DIR}/sycl*.dll")
    list(SORT AILA_SYCL_CANDIDATE_DLLS COMPARE NATURAL ORDER DESCENDING)
    set(AILA_SYCL_RUNTIME_DLL "")
    string(TOUPPER "${CMAKE_BUILD_TYPE}" AILA_SYCL_BUILD_TYPE_UPPER)
    set(AILA_SYCL_DLL_PATTERN "^sycl[0-9]+\\.dll$")
    if(AILA_SYCL_BUILD_TYPE_UPPER STREQUAL "DEBUG")
        set(AILA_SYCL_DLL_PATTERN "^sycl[0-9]+d\\.dll$")
    endif()
    foreach(AILA_SYCL_CANDIDATE IN LISTS AILA_SYCL_CANDIDATE_DLLS)
        get_filename_component(AILA_SYCL_CANDIDATE_NAME "${AILA_SYCL_CANDIDATE}" NAME)
        string(TOLOWER "${AILA_SYCL_CANDIDATE_NAME}" AILA_SYCL_CANDIDATE_LOWER)
        if(AILA_SYCL_CANDIDATE_LOWER MATCHES "${AILA_SYCL_DLL_PATTERN}")
            set(AILA_SYCL_RUNTIME_DLL "${AILA_SYCL_CANDIDATE_NAME}")
            break()
        endif()
    endforeach()

    add_library(AilaSyclEarlyEnv STATIC "${PROJECT_SOURCE_DIR}/src/core/SyclRuntimeEarlyInit.cpp")
    target_include_directories(AilaSyclEarlyEnv PRIVATE "${PROJECT_SOURCE_DIR}/src")
    target_link_libraries(AilaSyclEarlyEnv PRIVATE AilaHostOptions)
    target_link_libraries(AilaSyclOptions INTERFACE AilaSyclEarlyEnv delayimp.lib)
    target_link_options(AilaSyclOptions INTERFACE
        "/Qoption,link,/INCLUDE:aila_early_sycl_env_init_ptr")
    if(AILA_SYCL_RUNTIME_DLL)
        message(STATUS "Delay-loading ${AILA_SYCL_RUNTIME_DLL} for pre-UR Level Zero defaults")
        target_link_options(AilaSyclOptions INTERFACE
            "/Qoption,link,/DELAYLOAD:${AILA_SYCL_RUNTIME_DLL}")
    endif()
endif()

# Kernel optimization flags shared verbatim by AilaSyclKernelOptions and AilaSyclPch.
set(AILA_SYCL_KERNEL_CXX_FLAGS -O3 -ffast-math)
if(MSVC)
    list(APPEND AILA_SYCL_KERNEL_CXX_FLAGS /Qftz)
endif()

add_library(AilaSyclKernelOptions INTERFACE)
target_link_libraries(AilaSyclKernelOptions INTERFACE AilaSyclOptions)
foreach(AILA_KERNEL_FLAG IN LISTS AILA_SYCL_KERNEL_CXX_FLAGS)
    target_compile_options(AilaSyclKernelOptions INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:${AILA_KERNEL_FLAG}>
    )
endforeach()
